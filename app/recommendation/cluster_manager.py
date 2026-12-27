import json
import re
import math
import logging
import asyncio
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import httpx
from sklearn.cluster import KMeans, HDBSCAN
from sklearn.metrics import silhouette_score
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from sqlalchemy.orm.attributes import flag_modified

from app.core.config import settings
from app.users.models import User
from app.tracking.services import get_user_list
from app.recommendation.vector_builder import build_sparse_vector
from app.recommendation.embeddings import get_or_fit_catalog_whitener

logger = logging.getLogger(__name__)

GENRE_EMOJIS = {
    "ação": "🎬",
    "aventura": "🗺️",
    "action & adventure": "🗺️",
    "ficção científica": "🚀",
    "sci-fi & fantasy": "🚀",
    "animação": "🎨",
    "comédia": "😂",
    "drama": "🎭",
    "terror": "👻",
    "mistério": "🔍",
    "crime": "🕵️",
    "fantasia": "🧙‍♂️",
    "romance": "❤️",
    "thriller": "⚡",
    "família": "👨‍👩‍👧",
    "documentário": "📽️",
    "guerra": "⚔️",
    "história": "🏛️",
    "música": "🎵",
    "faroeste": "🤠",
    "política": "🏛️",
    "novela": "📺",
    "infantil": "👶",
    "reality": "📺",
    "talk show": "🎙️"
}

def is_valid_persona_name(name: Optional[str]) -> bool:
    """
    Valida se o nome da persona é conciso, editorial e livre de vazamento de raciocínio (Chain-of-Thought) em inglês.
    """
    if not name or not isinstance(name, str):
        return False
    clean = name.strip()
    if len(clean) < 3 or len(clean) > 42:
        return False
    if "\n" in clean or "\r" in clean:
        return False
    leak_tokens = [
        "since", "differentiate", "distinct", "persona_", "clearly", "terms",
        "need", "both", "because", "think", "let's", "instead", "here is",
        "anime/animation", "action adventure", "family animation", "versus",
        "focusing on", "would be", "should be", "in pt-br", "in english"
    ]
    name_lower = clean.lower()
    if any(tok in name_lower for tok in leak_tokens):
        return False
    return True

PROMPT_SYSTEM = """Você é um curador editorial de cinema e streaming de altíssimo nível (estilo Netflix, MUBI, Criterion e Spotify).
Sua missão é dar um NOME CRIATIVO, INSPIRADOR e ELEGANTE para uma "Persona de Gosto" de um usuário, além de escolher 1 único emoji que melhor resuma essa vibe.

Diretrizes:
- IDIOMA OBRIGATÓRIO: PORTUGUÊS DO BRASIL (pt-BR).
- O nome DEVE ser em Português do Brasil com no máximo 3 a 5 palavras (ex: 'Aventura Cósmica & Heróis', 'Noites Sombrias & Mistério', 'Universo Shonen Épico').
- Jamais inclua raciocínio, explicações ou texto em inglês.
- Responda OBRIGATORIAMENTE em formato JSON válido com as seguintes chaves:
{
  "name": "Título Editorial Criativo",
  "emoji": "🎬",
  "tagline": "Frase curta sobre a vibe"
}
"""

def generate_persona_metadata(cluster_media: List[Any]) -> Dict[str, Any]:
    from app.recommendation.vector_builder import normalize_genre_to_canonical
    genre_counts: Dict[str, int] = {}
    for media in cluster_media:
        if media.genres:
            for g in media.genres:
                for canonical in normalize_genre_to_canonical(g):
                    norm = canonical.title()
                    genre_counts[norm] = genre_counts.get(norm, 0) + 1

    sorted_genres = sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)
    top_genres = [g[0] for g in sorted_genres[:3]]

    dominant_genre = top_genres[0].lower() if top_genres else "ação"
    emoji = GENRE_EMOJIS.get(dominant_genre, "✨")

    if len(top_genres) >= 2:
        g1, g2 = top_genres[0], top_genres[1]
        g3 = top_genres[2] if len(top_genres) > 2 else None

        if "Animação" in [g1, g2] and any(x in ["Ação", "Aventura", "Fantasia", "Ficção Científica"] for x in [g1, g2]):
            name = "Animes & Animação Épica"
            emoji = "🎨"
        elif g1 == "Comédia":
            if g2 in ["Romance", "Drama"]:
                name = f"Comédias & {g2}"
            else:
                name = "Comédias & Sitcoms"
            emoji = "😂"
        elif g2 == "Comédia" and g1 == "Romance":
            name = "Comédias Românticas"
            emoji = "❤️"
        elif "Mistério" in [g1, g2] and "Crime" in [g1, g2]:
            name = "Suspense & Crime"
            emoji = "🕵️"
        elif "Mistério" in [g1, g2] or "Crime" in [g1, g2]:
            other_g = g1 if g1 not in ["Mistério", "Crime"] else g2
            name = f"Suspense & {other_g}"
            emoji = "🔍"
        elif set([g1, g2]) == {"Ação", "Aventura"}:
            if g3 and g3 not in ["Ação", "Aventura"]:
                name = f"Ação & {g3}"
            else:
                name = "Ação & Aventura Épica"
            emoji = "🎬"
        elif "Ficção Científica" in [g1, g2] and "Fantasia" in [g1, g2]:
            if g3:
                name = f"Ficção & {g3}"
            else:
                name = "Ficção Científica & Fantasia"
            emoji = "🚀"
        else:
            name = f"{g1} & {g2}"
            emoji = GENRE_EMOJIS.get(g1.lower(), GENRE_EMOJIS.get(dominant_genre, "✨"))
    elif len(top_genres) == 1:
        name = f"Universo {top_genres[0]}"
    else:
        name = "Mix Personalizado"

    return {
        "name": name,
        "emoji": emoji,
        "top_genres": top_genres
    }

def _get_cluster_item_weight(list_item: Any) -> float:
    """
    Calcula o peso de uma obra na formação da Persona (cluster):
    Obras favoritadas e/ou reassistidas (incluindo episódios reassistidos) têm peso maior
    no centroide semântico e no vetor de features da Persona.
    """
    w = 1.0
    if getattr(list_item, "is_favorite", False):
        w *= 1.8
    rewatch_cnt = getattr(list_item, "rewatch_count", 0) or 0
    if rewatch_cnt > 0:
        w *= (1.5 + min(0.25 * (rewatch_cnt - 1), 0.75))
    else:
        episodes_list = getattr(list_item, "__dict__", {}).get("episodes") or []
        ep_rewatches = sum((getattr(ep, "rewatch_count", 0) or 0) for ep in episodes_list)
        if ep_rewatches > 0:
            w *= (1.0 + min(0.08 * ep_rewatches, 0.40))
    rating = getattr(list_item, "rating", None)
    if rating is not None and rating >= 4.5:
        w *= 1.2
    return w

def build_cluster_feature_vector(cluster_media: List[Any], weights: Optional[List[float]] = None) -> Dict[str, float]:
    cluster_vec: Dict[str, float] = {}
    for idx, media in enumerate(cluster_media):
        w = weights[idx] if (weights and idx < len(weights)) else 1.0
        m_vec = build_sparse_vector(media)
        for k, v in m_vec.items():
            cluster_vec[k] = cluster_vec.get(k, 0.0) + (v * w)

    if cluster_vec:
        # Escala sublinear alinhada com profile_manager.sublinear_scale (evita que gêneros dominantes esmaguem subgêneros/talentos)
        cluster_vec = {
            k: math.copysign(math.log1p(abs(v)), v)
            for k, v in cluster_vec.items()
            if abs(v) > 0.0
        }
        max_val = max((abs(v) for v in cluster_vec.values()), default=0.0)
        if max_val > 0:
            scale = 30.0 / max_val
            cluster_vec = {k: round(v * scale, 2) for k, v in cluster_vec.items()}

    return cluster_vec

def should_refresh_cluster_llm(new_cluster: Dict[str, Any], matched_old_cluster: Optional[Dict[str, Any]]) -> bool:
    """
    Inteligência de Economia de Tokens (Smart Cache):
    Só autoriza chamada à LLM se o cluster for genuinamente novo, se tiver passado
    o TTL de 14 dias, ou se houver 'mudança brusca' no núcleo de obras do cluster.
    """
    if not matched_old_cluster:
        return True
    
    if not matched_old_cluster.get("llm_enhanced"):
        return True
        
    # 1. TTL de Tempo (14 dias)
    generated_at = matched_old_cluster.get("llm_generated_at")
    if generated_at:
        try:
            gen_dt = datetime.fromisoformat(generated_at)
            if gen_dt.tzinfo is None:
                gen_dt = gen_dt.replace(tzinfo=timezone.utc)
            if (datetime.now(timezone.utc) - gen_dt).days >= 14:
                return True
        except Exception:
            return True
    else:
        return True

    # 2. Mudança Brusca na Escala (acréscimo de mais de 35% de obras e ao menos 5 novas)
    old_count = matched_old_cluster.get("item_count", 0)
    new_count = new_cluster.get("item_count", 0)
    diff = abs(new_count - old_count)
    if diff >= 5 and (diff / max(old_count, 1)) >= 0.35:
        return True

    # 3. Mudança Brusca no Núcleo do Cluster (menos de 50% de sobreposição nos top títulos)
    old_samples = set(matched_old_cluster.get("sample_titles", []))
    new_samples = set(new_cluster.get("sample_titles", []))
    if old_samples and new_samples:
        overlap = len(old_samples.intersection(new_samples))
        if overlap / len(new_samples) < 0.5:
            return True

    # Caso contrário, mantém o cache existente com total segurança
    return False

async def fetch_llm_persona_title(persona: Dict[str, Any], client: httpx.AsyncClient) -> Optional[Dict[str, Any]]:
    if not settings.OPENAI_API_KEY:
        return None

PROMPT_BATCH_SYSTEM = """Você é o Diretor Editorial de Recomendação do OmniWatch (estilo Netflix, Criterion e Spotify).
Sua missão é dar NOMES CRIATIVOS, INSPIRADORES e EMOJIS para TODAS as Personas de Gosto de um usuário.

REGRA ABSOLUTA DE IDIOMA E FORMATAÇÃO:
- OBRIGATORIAMENTE EM PORTUGUÊS DO BRASIL (pt-BR).
- TODOS os nomes ('name') e taglines ('tagline') DEVEM ser 100% em Português do Brasil! NUNCA use inglês.
- O campo 'name' DEVE ter no máximo 3 a 5 palavras (até 35 caracteres), como: 'Universo Shonen Épico', 'Aventuras em Família', 'Suspense & Mistério Noir', 'Odisseia Cósmica'.
- NUNCA inclua seu raciocínio, notas de diferenciação, reflexões internas, explicações ou metadados no campo 'name'. O campo 'name' deve conter ESTRITAMENTE o título público para o usuário final em Português do Brasil.

REGRA DE OURO — CONTRASTE RADICAL & ZERO REPETIÇÃO:
- As personas representam facetas DIFERENTES da mesma pessoa. Elas DEVEM ter vocabulários, estilos e focos temáticos COMPLETAMENTE DISTINTOS entre si.
- É TERMINANTEMENTE PROIBIDO repetir palavras-chave (ex: se uma persona usar 'Aventura' ou 'Heróis', NENHUMA outra persona pode usar essas palavras!).
- CLUSTER DE ANIMES / ANIMAÇÃO: Se uma persona contiver animes ou animações (ex: One Piece, Demon Slayer, Dan Da Dan, Jujutsu Kaisen), você DEVE explicitamente destacar esse nicho cultural com termos como 'Universo Anime', 'Shonen Lendário' ou 'Animação Oriental'. Jamais rotule um cluster de anime como apenas ação/aventura hollywoodiana.
- CLUSTER DE FICÇÃO CIENTÍFICA / HERÓIS: Use termos como 'Odisseia Cósmica', 'Ficção Especulativa', 'Heróis & Universos Paralelos'.
- CLUSTER DE TERROR / SLASHER: Use termos como 'Pesadelos Sombrios', 'Horror Visceral', 'Tensão Psicológica'.

Responda OBRIGATORIAMENTE em JSON puro como uma lista de objetos:
[
  {
    "id": "persona_0",
    "name": "Título Editorial Criativo",
    "emoji": "🚀",
    "tagline": "Frase curta sobre a vibe"
  }
]
"""

PERSONAS_BATCH_JSON_SCHEMA = {
    "name": "personas_editorial_batch",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "personas": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "name": {
                            "type": "string",
                            "description": "Título editorial conciso em pt-BR com 3 a 5 palavras (ex: 'Universo Shonen Épico')"
                        },
                        "emoji": {
                            "type": "string",
                            "description": "1 único emoji representativo"
                        },
                        "tagline": {
                            "type": "string",
                            "description": "Frase curta sobre a vibe em pt-BR com até 60 caracteres"
                        }
                    },
                    "required": ["id", "name", "emoji", "tagline"],
                    "additionalProperties": False
                }
            }
        },
        "required": ["personas"],
        "additionalProperties": False
    }
}

async def fetch_batch_llm_persona_titles(personas: List[Dict[str, Any]], client: httpx.AsyncClient) -> Dict[str, Dict[str, Any]]:
    """
    Envia todas as personas do usuário juntas em um único prompt para a LLM,
    utilizando Structured Outputs nativo (json_schema) do OpenRouter sem CoT inline (Sub-etapa 3.4 / Ideia 8).
    """
    if not settings.OPENAI_API_KEY or not personas:
        return {}

    prompt_parts = ["Aqui estão as Personas de gosto do usuário para você nomear em Português do Brasil com contraste máximo:\n"]
    for p in personas:
        # Detecta sinal de Anime/Animação Oriental para avisar a LLM
        sample_str = " ".join(p.get("sample_titles", [])).lower()
        has_anime = any(w in sample_str for w in ["piece", "slayer", "dan da dan", "naruto", "jujutsu", "haikyu", "ghibli", "bleach", "dragon ball"]) or "Animação" in p.get("top_genres", [])
        note = " [DESTAQUE: Universo Anime / Animação Japonesa!]" if has_anime else ""

        prompt_parts.append(
            f"--- PERSONA ID: {p.get('id')} {note} ---\n"
            f"- Gêneros: {', '.join(p.get('top_genres', []))}\n"
            f"- Exemplos assistidos: {', '.join(p.get('sample_titles', [])[:6])}\n"
            f"- Total de obras: {p.get('item_count')}\n"
        )

    prompt_user = "\n".join(prompt_parts) + "\nCrie o título editorial em Português do Brasil (pt-BR), emoji e tagline para cada Persona com contraste máximo em formato JSON conforme o schema estrito."

    payload = {
        "model": settings.OPENAI_MODEL,
        "models": settings.llm_models,
        "provider": {"require_parameters": True},
        "messages": [
            {"role": "system", "content": PROMPT_BATCH_SYSTEM},
            {"role": "user", "content": prompt_user}
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": PERSONAS_BATCH_JSON_SCHEMA
        },
        "temperature": 0.3,
        "max_tokens": 1500
    }

    headers = {
        "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://omniwatch.app",
        "X-Title": "OmniWatch"
    }

    try:
        resp = None
        for attempt in range(3):
            try:
                resp = await client.post(
                    f"{settings.OPENAI_BASE_URL}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=35.0
                )
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    logger.warning(f"[Personas-LLM] HTTP {resp.status_code} (tentativa {attempt + 1}/3); retentando...")
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                break
            except (httpx.TimeoutException, httpx.TransportError, httpx.RequestError) as net_err:
                if attempt < 2:
                    logger.warning(f"[Personas-LLM] {type(net_err).__name__} (tentativa {attempt + 1}/3); retentando...")
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                raise
        if resp is None or resp.status_code != 200:
            logger.warning(f"OpenRouter LLM batch status {resp.status_code if resp else 'None'}: {resp.text if resp else ''}")
            return {}

        data = resp.json()
        choice = data["choices"][0]
        msg = choice.get("message", {})
        raw_content = (msg.get("content") or "").strip()

        # Remove eventuais delimitadores markdown ```json ... ```
        if raw_content.startswith("```"):
            raw_content = re.sub(r"^```[a-zA-Z]*\n?", "", raw_content)
            raw_content = re.sub(r"\n?```$", "", raw_content).strip()

        # Remove blocos de raciocínio <think>...</think> se o modelo retornado usar CoT inline
        raw_content = re.sub(r'<think>.*?</think>', '', raw_content, flags=re.DOTALL).strip()

        parsed_data = json.loads(raw_content)
        items_list = (
            parsed_data.get("personas", [])
            if isinstance(parsed_data, dict)
            else (parsed_data if isinstance(parsed_data, list) else [])
        )

        results_by_id = {}
        for item in items_list:
            if isinstance(item, dict) and "id" in item:
                cand_name = item.get("name")
                if is_valid_persona_name(cand_name):
                    results_by_id[item["id"]] = {
                        "name": cand_name.strip(),
                        "emoji": item.get("emoji", "✨").strip(),
                        "tagline": (item.get("tagline") or "").strip()
                    }

        return results_by_id
    except Exception as e:
        logger.warning(f"Erro ao gerar títulos em lote via LLM Structured Outputs: {e}")
        return {}

async def refine_user_clusters_llm_task(user_id: str):
    """
    Tarefa de background assíncrona: enriquece todas as personas em lote com um único prompt.
    """
    from app.core.database import AsyncSessionLocal
    try:
        async with AsyncSessionLocal() as db:
            user_result = await db.execute(select(User).where(User.id == user_id))
            user = user_result.scalars().first()
            if not user or not user.taste_clusters:
                return

            clusters = list(user.taste_clusters)
            pending_clusters = [c for c in clusters if c.get("needs_llm")]

            if not pending_clusters:
                return

            async with httpx.AsyncClient() as client:
                llm_results = await fetch_batch_llm_persona_titles(clusters, client)

            if llm_results:
                updated_personas = {}
                old_name_map: Dict[str, Tuple[str, str]] = {}
                for c in clusters:
                    p_id = c.get("id")
                    if p_id in llm_results:
                        old_name = (c.get("name") or "").strip()
                        meta = llm_results[p_id]
                        cand_name = meta.get("name")
                        if cand_name and is_valid_persona_name(cand_name):
                            c["name"] = cand_name.strip()
                        if meta.get("emoji"):
                            c["emoji"] = meta["emoji"]
                        if meta.get("tagline"):
                            c["tagline"] = meta["tagline"]
                        c["llm_enhanced"] = True
                        c["llm_generated_at"] = datetime.now(timezone.utc).isoformat()
                        updated_personas[p_id] = (
                            c["name"],
                            c.get("emoji", "✨"),
                            c.get("tagline", ""),
                            old_name,
                            set(str(g).strip().lower() for g in (c.get("top_genres") or [])),
                        )
                        if old_name:
                            old_name_map[old_name.lower()] = (c["name"], c.get("emoji", "✨"))
                    c.pop("needs_llm", None)

                user.taste_clusters = list(clusters)
                flag_modified(user, "taste_clusters")

                # Sincroniza atomicamente no cache de recomendacoes (personas_items e explore_items)
                if updated_personas:
                    try:
                        from app.recommendation.models import UserRecommendation
                        rec_res = await db.execute(select(UserRecommendation).where(UserRecommendation.user_id == user_id))
                        rec_record = rec_res.scalars().first()
                        if rec_record:
                            # 1. Atualizar personas_items somente se ainda corresponder à mesma faceta (evita troca após renumeração HDBSCAN)
                            if rec_record.personas_items:
                                new_personas_items = []
                                mismatched_cluster_sync = False
                                for p_item in rec_record.personas_items:
                                    pid = p_item.get("id")
                                    if pid in updated_personas:
                                        n_name, n_emoji, n_tagline, p_old_name, p_genres = updated_personas[pid]
                                        cur_name = (p_item.get("name") or "").strip().lower()
                                        cur_genres = set(str(g).strip().lower() for g in (p_item.get("top_genres") or []))
                                        name_matches = bool(p_old_name and cur_name == p_old_name.lower())
                                        genres_overlap = bool(p_genres and cur_genres and (p_genres & cur_genres))
                                        if name_matches or genres_overlap:
                                            p_item["name"] = n_name
                                            p_item["emoji"] = n_emoji
                                            p_item["tagline"] = n_tagline
                                        else:
                                            mismatched_cluster_sync = True
                                    new_personas_items.append(p_item)
                                rec_record.personas_items = new_personas_items
                                flag_modified(rec_record, "personas_items")
                                if mismatched_cluster_sync:
                                    rec_record.is_stale = True

                            # 2. Atualizar tags em explore_items (correspondencia exata por nome antigo da persona)
                            if rec_record.explore_items and old_name_map:
                                marker = "Para sua faceta "
                                for exp_item in rec_record.explore_items:
                                    tags = exp_item.get("match_tags") or []
                                    new_tags = []
                                    for t in tags:
                                        if isinstance(t, str) and marker in t:
                                            tag_persona_name = t.split(marker, 1)[1].strip().lower()
                                            matched = old_name_map.get(tag_persona_name)
                                            if matched:
                                                n_name, n_emoji = matched
                                                new_tags.append(f"{n_emoji} {marker}{n_name}")
                                                continue
                                        new_tags.append(t)
                                    exp_item["match_tags"] = new_tags
                                flag_modified(rec_record, "explore_items")
                    except Exception as err:
                        logger.warning(f"[LLM PERSONAS] Erro ao sincronizar cache de recomendacoes: {err}")

                await db.commit()
                logger.info(f"[LLM PERSONAS] Lote de clusters do usuario {user_id} refinado e sincronizado no cache com sucesso.")
            else:
                for c in clusters:
                    c.pop("needs_llm", None)
                user.taste_clusters = list(clusters)
                flag_modified(user, "taste_clusters")
                await db.commit()
    except Exception as e:
        logger.error(f"[LLM PERSONAS] Erro na background task de refinamento em lote: {e}")

def build_hybrid_cluster_vectors(
    items_with_emb: List[Any],
    whitener: Optional[Any] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Constrói o subespaço híbrido para clusterização (Ideia 6 / Sub-etapa 3.2):
    - 70% embedding semântico isotropizado (Whitened + L2-normalized em RAM)
    - 30% vetor TF-IDF de gêneros canônicos e cultura/idioma (L2-normalized)
    Retorna (H, raw_embeddings) onde H tem shape (n_items, 256 + D_g) com norma 1.0.
    """
    from app.recommendation.vector_builder import normalize_genre_to_canonical

    n_items = len(items_with_emb)
    raw_embs = np.array([it.media.embedding for it in items_with_emb], dtype=np.float32)

    # 1. 70% Espaço Semântico Isotropizado
    if whitener is not None and getattr(whitener, "is_fitted", False):
        Z = whitener.transform_batch(raw_embs)
    else:
        # Centering local + L2 normalization
        mean_v = np.mean(raw_embs, axis=0, dtype=np.float64).astype(np.float32)
        Z_c = raw_embs - mean_v
        norms = np.linalg.norm(Z_c, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        Z = Z_c / norms

    # 2. 30% Espaço Esparso TF-IDF de Gêneros Canônicos e Cultura
    doc_freqs: Dict[str, int] = {}
    item_feature_lists: List[List[str]] = []

    for it in items_with_emb:
        feats = set()
        media = it.media
        if media:
            if media.genres:
                for g in media.genres:
                    for cg in normalize_genre_to_canonical(g):
                        feats.add(f"genre_{cg}")
            orig_lang = getattr(media, "original_language", "") or ""
            if orig_lang:
                feats.add(f"lang_{orig_lang.lower().strip()}")
        item_feature_lists.append(list(feats))
        for f in feats:
            doc_freqs[f] = doc_freqs.get(f, 0) + 1

    feature_index = {f: idx for idx, f in enumerate(sorted(doc_freqs.keys()))}
    n_feats = max(1, len(feature_index))
    G = np.zeros((n_items, n_feats), dtype=np.float32)

    for i, feats in enumerate(item_feature_lists):
        for f in feats:
            idx = feature_index[f]
            df = doc_freqs[f]
            idf = math.log(1.0 + (n_items - df + 0.5) / (df + 0.5))
            G[i, idx] = max(0.1, idf)

    g_norms = np.linalg.norm(G, axis=1, keepdims=True)
    g_norms[g_norms == 0] = 1.0
    G_norm = G / g_norms

    # 3. Concatenação Ponderada (70% denso / 30% esparso)
    w_dense = math.sqrt(0.70)
    w_sparse = math.sqrt(0.30)
    H = np.hstack([w_dense * Z, w_sparse * G_norm])

    h_norms = np.linalg.norm(H, axis=1, keepdims=True)
    h_norms[h_norms == 0] = 1.0
    H = (H / h_norms).astype(np.float32)

    return H, raw_embs


def extract_positive_outlier_seeds(
    items_with_emb: List[Any],
    labels: np.ndarray,
    max_seeds: int = 6,
) -> List[Dict[str, Any]]:
    """
    Coleta outliers do HDBSCAN (`label == -1`) que foram bem avaliados pelo usuário
    (favoritos, nota >= 4.0 ou reassistidos) como `expansion_seeds` para o sub-funil
    de Novos Horizontes sem deformar os centroides das Personas principais.
    """
    candidates: List[Tuple[float, Dict[str, Any]]] = []
    for idx, lbl in enumerate(labels):
        if int(lbl) != -1 or idx >= len(items_with_emb):
            continue
        it = items_with_emb[idx]
        media = getattr(it, "media", None)
        if not media:
            continue
        tmdb_id = getattr(media, "tmdb_id", None)
        media_type = getattr(media, "media_type", "movie") or "movie"
        if not tmdb_id or media_type not in ("movie", "tv"):
            continue
        is_fav = bool(getattr(it, "is_favorite", False))
        rating = float(getattr(it, "rating", 0.0) or 0.0)
        rewatch = int(getattr(it, "rewatch_count", 0) or 0)
        if not (is_fav or rating >= 4.0 or rewatch > 0):
            continue
        priority = (3.0 if is_fav else 0.0) + (rating or 3.5) + (2.0 if rewatch > 0 else 0.0)
        candidates.append((
            priority,
            {
                "tmdb_id": int(tmdb_id),
                "media_type": media_type,
                "title": getattr(media, "title", None) or "",
                "rating": round(rating, 1) if rating > 0 else None,
            },
        ))

    candidates.sort(key=lambda x: x[0], reverse=True)
    seen: Set[Tuple[str, int]] = set()
    seeds: List[Dict[str, Any]] = []
    for _, seed in candidates:
        key = (seed["media_type"], seed["tmdb_id"])
        if key in seen:
            continue
        seen.add(key)
        seeds.append(seed)
        if len(seeds) >= max_seeds:
            break
    return seeds


def _cluster_hybrid_representations(
    H: np.ndarray,
    item_weights: List[float],
    n_items: int
) -> Tuple[int, np.ndarray]:
    """
    Executa clusterização em subespaço híbrido utilizando HDBSCAN
    com reatribuição de ruído e fallback para Spherical K-Means ponderado por sample_weight (Sub-etapa 3.2).
    Garante que itens válidos da biblioteca não sejam descartados como ruído (-1)
    e evita o colapso artificial em k=2 para usuários com bibliotecas ricas (>= 40 itens).
    """
    if n_items < 6:
        return 1, np.zeros(n_items, dtype=int)

    # 1. Configuração adaptativa do HDBSCAN
    if n_items < 15:
        min_cluster_size = max(3, n_items // 3)
    elif n_items < 40:
        min_cluster_size = max(4, n_items // 5)
    elif n_items < 100:
        min_cluster_size = max(5, n_items // 8)
    else:
        min_cluster_size = max(8, min(18, n_items // 15))

    min_samples = max(2, min(4, min_cluster_size // 3))

    try:
        hdb = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="euclidean",
            cluster_selection_method="eom"
        )
        labels = hdb.fit_predict(H)
        valid_cids = [c for c in set(labels) if c >= 0]

        min_expected_k = 3 if n_items >= 50 else 2
        if len(valid_cids) >= min_expected_k:
            if len(valid_cids) > 5:
                counts = {cid: int(np.sum(labels == cid)) for cid in valid_cids}
                top_5 = sorted(counts.keys(), key=lambda c: counts[c], reverse=True)[:5]
                labels = np.array([lbl if lbl in top_5 else -1 for lbl in labels])
                valid_cids = top_5

            # Preserva outliers genuínos como -1 para manter as Personas puras
            # e permitir extração de `expansion_seeds` positivos (Novos Horizontes).
            label_map = {old_id: new_id for new_id, old_id in enumerate(sorted(valid_cids))}
            remap_labels = np.array([label_map[lbl] if lbl >= 0 else -1 for lbl in labels])
            return len(valid_cids), remap_labels
    except Exception as e:
        logger.warning(f"[ClusterManager] HDBSCAN falhou ou não convergiu, usando Spherical K-Means: {e}")

    # 2. Fallback: Spherical K-Means Ponderado por sample_weight
    max_k = 2 if n_items < 15 else (3 if n_items < 40 else (4 if n_items < 100 else 5))
    min_cluster_size_km = max(4, n_items // (max_k * 2))

    best_k = 1
    best_score = -1.0
    best_labels = None
    weights_arr = np.array(item_weights, dtype=np.float32)

    for cand_k in range(2, max_k + 1):
        km = KMeans(n_clusters=cand_k, random_state=42, n_init="auto")
        cand_labels = km.fit_predict(H, sample_weight=weights_arr)
        counts = [int(np.sum(cand_labels == c_idx)) for c_idx in range(cand_k)]
        if any(cnt < min_cluster_size_km for cnt in counts):
            continue

        score = float(silhouette_score(H, cand_labels))
        # Para bibliotecas ricas (>= 50 itens), equilibra granularidade sem impor a trava de +0.015 que colapsa tudo em k=2
        penalty = 0.005 if cand_k > 2 else 0.0
        if best_labels is None or (score - penalty > best_score):
            best_score = score - penalty
            best_k = cand_k
            best_labels = cand_labels

    if best_labels is not None:
        return best_k, best_labels

    return 1, np.zeros(n_items, dtype=int)


async def compute_user_taste_clusters(db: AsyncSession, user_id: str) -> List[Dict[str, Any]]:
    user_result = await db.execute(select(User).where(User.id == user_id))
    user = user_result.scalars().first()
    if not user:
        return []

    old_clusters = user.taste_clusters or []

    user_items = await get_user_list(db, user_id)
    valid_items = [
        it for it in user_items
        if it.media and (
            it.status in ["completed", "watching", "plan_to_watch"] or
            (it.rating is not None and it.rating >= 2.5)
        )
    ]

    if not valid_items:
        user.taste_clusters = []
        await db.commit()
        return []

    items_with_emb = [it for it in valid_items if it.media.embedding and len(it.media.embedding) == settings.EMBEDDING_DIM]
    n_items = len(items_with_emb)

    if n_items < 3:
        all_media = [it.media for it in valid_items]
        meta = generate_persona_metadata(all_media)
        centroid = user.embedding or (items_with_emb[0].media.embedding if items_with_emb else None)
        single_cluster = [{
            "id": "persona_0",
            "name": meta["name"],
            "emoji": meta["emoji"],
            "tagline": "O seu universo personalizado em um único lugar.",
            "item_count": len(valid_items),
            "top_genres": meta["top_genres"],
            "sample_titles": [m.title for m in all_media[:5]],
            "centroid_embedding": centroid,
            "feature_vector": user.feature_vector or build_cluster_feature_vector(all_media),
            "theta_k": 0.50,
            "pi_k": 1.0,
            "llm_enhanced": False
        }]
        user.taste_clusters = single_cluster
        await db.commit()
        return single_cluster

    # Obtém o whitener global ajustado sobre o catálogo (Sub-etapa 3.1)
    catalog_whitener = await get_or_fit_catalog_whitener(db, target_dim=256)

    # Constrói o subespaço híbrido: 70% denso isotropizado + 30% esparso TF-IDF (Sub-etapa 3.2)
    H, raw_embs = build_hybrid_cluster_vectors(items_with_emb, whitener=catalog_whitener)
    item_weights = [_get_cluster_item_weight(it) for it in items_with_emb]

    # Clusterização HDBSCAN com fallback para Spherical K-Means
    k, labels = await asyncio.to_thread(
        _cluster_hybrid_representations, H, item_weights, n_items
    )

    clusters_list = []
    has_pending_llm = False
    n_clustered = max(1, int(np.sum(labels >= 0)))
    expansion_seeds = extract_positive_outlier_seeds(items_with_emb, labels, max_seeds=6)

    for cluster_idx in range(k):
        indices = [i for i, lbl in enumerate(labels) if lbl == cluster_idx]
        if not indices:
            continue

        cluster_items = [items_with_emb[i] for i in indices]
        cluster_media = [it.media for it in cluster_items]
        c_weights = [item_weights[i] for i in indices]
        meta = generate_persona_metadata(cluster_media)

        cluster_raw_embs = raw_embs[indices]
        centroid_vec = np.average(cluster_raw_embs, axis=0, weights=c_weights)
        norm = np.linalg.norm(centroid_vec)
        if norm > 0:
            centroid_vec = centroid_vec / norm

        feature_vector = build_cluster_feature_vector(cluster_media, weights=c_weights)
        sorted_for_sample = sorted(cluster_items, key=lambda it: _get_cluster_item_weight(it), reverse=True)
        sample_titles = [it.media.title for it in sorted_for_sample[:5]]

        # Calcula o Limiar Angular Mínimo (theta_k - 25º percentil interno) e Proporção (pi_k) (Sub-etapa 3.3)
        cosines = [float(np.dot(centroid_vec, raw_embs[i])) for i in indices]
        if len(cosines) >= 4:
            theta_k = float(np.percentile(cosines, 25))
        elif cosines:
            theta_k = float(np.min(cosines))
        else:
            theta_k = 0.55
        theta_k = max(0.40, min(0.75, theta_k))
        pi_k = float(len(indices) / n_clustered)

        candidate_cluster = {
            "id": f"persona_{cluster_idx}",
            "name": meta["name"],
            "emoji": meta["emoji"],
            "tagline": "",
            "item_count": len(cluster_media),
            "top_genres": meta["top_genres"],
            "sample_titles": sample_titles,
            "centroid_embedding": centroid_vec.tolist(),
            "feature_vector": feature_vector,
            "theta_k": round(theta_k, 4),
            "pi_k": round(pi_k, 4),
            "llm_enhanced": False
        }

        # Pareamento inteligente com clusters antigos para reaproveitamento de cache
        best_old_match = None
        best_sim = -1.0
        for old_c in old_clusters:
            old_cent = old_c.get("centroid_embedding")
            if old_cent and len(old_cent) == settings.EMBEDDING_DIM:
                sim = float(np.dot(centroid_vec, np.array(old_cent)))
                if sim > best_sim:
                    best_sim = sim
                    best_old_match = old_c

        # Se a similaridade com um cluster antigo for >= 0.80, considera o mesmo polo
        matched_old = best_old_match if best_sim >= 0.80 else None

        if should_refresh_cluster_llm(candidate_cluster, matched_old):
            # Precisa de geracao nova da LLM
            candidate_cluster["needs_llm"] = True
            has_pending_llm = True
        else:
            # Reutiliza o cache existente sem gastar NENHUM token
            candidate_cluster["name"] = matched_old.get("name", meta["name"])
            candidate_cluster["emoji"] = matched_old.get("emoji", meta["emoji"])
            candidate_cluster["tagline"] = matched_old.get("tagline", "")
            candidate_cluster["llm_enhanced"] = True
            candidate_cluster["llm_generated_at"] = matched_old.get("llm_generated_at")

        clusters_list.append(candidate_cluster)

    if clusters_list and expansion_seeds:
        clusters_list[0]["expansion_seeds"] = expansion_seeds

    clusters_list.sort(key=lambda x: x["item_count"], reverse=True)
    for idx, c in enumerate(clusters_list):
        c["id"] = f"persona_{idx}"

    user.taste_clusters = clusters_list
    flag_modified(user, "taste_clusters")
    await db.commit()

    # Dispara a background task somente se algum cluster precisar de fato da LLM
    if has_pending_llm:
        try:
            asyncio.create_task(refine_user_clusters_llm_task(user_id))
        except Exception:
            pass

    return clusters_list
