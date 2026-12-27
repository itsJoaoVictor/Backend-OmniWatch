"""
Segundo estágio de recomendação (Cross-Encoder Neural Reranking) via OpenRouter (/api/v1/rerank).

Opera exclusivamente em fluxos assíncronos/background (geração do feed, Vibe Recente e Assistir Juntos),
avaliando lado a lado o resumo do gosto do usuário e a sinopse/temas dos candidatos finalistas para:
1. Promover 'Pontes Narrativas' (obras fora do gênero dominante, mas com mesma atmosfera/tom).
2. Rebaixar falsos positivos superficiais (mesmo rótulo de gênero, porém proposta narrativa desconexa).
3. Degradar graciosamente (zero impacto no OmniMatch) caso a API esteja indisponível ou sem chave.
"""

import logging
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx
import numpy as np

from app.core.config import settings
from app.recommendation.vector_builder import NOISE_KEYWORDS, normalize_genre_to_canonical

logger = logging.getLogger(__name__)

BRIDGE_TAG = "🎯 Ponte Narrativa"


def _extract_dominant_genres(user_vector: Optional[Dict[str, float]], top_n: int = 2) -> Set[str]:
    if not user_vector:
        return set()
    genres = [
        (k.replace("genre_", "").strip().lower(), float(v))
        for k, v in user_vector.items()
        if k.startswith("genre_") and isinstance(v, (int, float)) and v > 0
    ]
    genres.sort(key=lambda x: x[1], reverse=True)
    return {g for g, _ in genres[:top_n]}


def _extract_top_features(
    user_vector: Optional[Dict[str, float]],
    prefix: str,
    limit: int = 5,
    exclude_noise: bool = False,
) -> List[str]:
    if not user_vector:
        return []
    items: List[Tuple[str, float]] = []
    for k, v in user_vector.items():
        if not k.startswith(prefix) or not isinstance(v, (int, float)) or v <= 0:
            continue
        clean = k[len(prefix):].strip()
        if not clean:
            continue
        if exclude_noise and clean.lower() in NOISE_KEYWORDS:
            continue
        items.append((clean, float(v)))
    items.sort(key=lambda x: x[1], reverse=True)
    return [name.title() for name, _ in items[:limit]]


def _extract_candidate_genres(candidate: Dict[str, Any]) -> Tuple[List[str], Set[str]]:
    display: List[str] = []
    canons: Set[str] = set()
    for raw_g in list(candidate.get("genres") or []) + list(candidate.get("genre_ids") or []):
        for c in normalize_genre_to_canonical(raw_g):
            c_low = c.strip().lower()
            if c_low and c_low not in canons:
                canons.add(c_low)
                display.append(c_low.title())
    return display, canons


def _extract_clean_keywords(raw_keywords: Any, limit: int = 10) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for kw in raw_keywords or []:
        name = (kw.get("name") if isinstance(kw, dict) else str(kw)).strip()
        low = name.lower()
        if not low or low in NOISE_KEYWORDS or low in seen:
            continue
        seen.add(low)
        out.append(name)
        if len(out) >= limit:
            break
    return out


def build_candidate_rerank_document(candidate: Dict[str, Any]) -> Optional[str]:
    """
    Constrói um documento textual enxuto (~80-130 tokens) para avaliação Cross-Encoder.
    Retorna None quando o candidato não possui sinopse nem temas suficientes para julgamento textual.
    """
    title = str(candidate.get("title") or candidate.get("name") or "").strip()
    if not title:
        return None

    overview = str(candidate.get("overview") or "").strip()
    keywords = _extract_clean_keywords(
        candidate.get("keywords_list") or candidate.get("keywords"),
        limit=10,
    )

    # Sem sinopse minimamente informativa e sem temas, o Cross-Encoder não agrega sobre metadados
    if len(overview) < 25 and len(keywords) < 3:
        return None

    mtype = "Série" if candidate.get("media_type") == "tv" else "Filme"
    r_date = str(candidate.get("release_date") or candidate.get("first_air_date") or "").strip()
    year = r_date[:4] if len(r_date) >= 4 and r_date[:4].isdigit() else ""
    lang = str(candidate.get("original_language") or "").strip().lower()

    header_meta = [mtype]
    if year:
        header_meta.append(year)
    if lang:
        header_meta.append(f"idioma:{lang}")

    genres_display, _ = _extract_candidate_genres(candidate)
    crew_raw = candidate.get("crew") or candidate.get("directors") or []
    directors = [
        (d.get("name") if isinstance(d, dict) else str(d)).strip()
        for d in crew_raw[:3]
        if d
    ]

    parts = [f"Obra: {title} ({', '.join(header_meta)})"]
    if genres_display:
        parts.append(f"Gêneros: {', '.join(genres_display[:4])}")
    if directors:
        parts.append(f"Direção/Criação: {', '.join(directors)}")
    if keywords:
        parts.append(f"Temas: {', '.join(keywords)}")
    if overview:
        short_ov = overview[:300].rsplit(" ", 1)[0] + "..." if len(overview) > 300 else overview
        parts.append(f"Sinopse: {short_ov}")

    return " | ".join(parts)


def _select_stratified_user_anchors(user_items: Optional[List[Any]], limit: int = 8) -> List[str]:
    """Seleciona obras de maior afeto do usuário estratificadas por gênero primário."""
    if not user_items:
        return []

    scored: List[Tuple[float, str, str]] = []
    for it in user_items:
        if isinstance(it, dict):
            title = str(it.get("title") or "").strip()
            rating = float(it.get("rating") or 0.0)
            is_fav = bool(it.get("is_favorite", False))
            rewatch = int(it.get("rewatch_count") or 0) + int(it.get("ep_rewatches") or 0)
            status = str(it.get("status") or "")
            m_obj = it.get("media_obj")
            raw_genres = it.get("genres") or (getattr(m_obj, "genres", None) if m_obj else None) or []
        else:
            m_obj = getattr(it, "media", None)
            title = str(getattr(m_obj, "title", "") or "").strip() if m_obj else ""
            rating = float(getattr(it, "rating", 0.0) or 0.0)
            is_fav = bool(getattr(it, "is_favorite", False))
            rewatch = int(getattr(it, "rewatch_count", 0) or 0)
            status = str(getattr(it, "status", "") or "")
            raw_genres = (getattr(m_obj, "genres", None) if m_obj else None) or []

        if not title:
            continue
        if not is_fav and rating < 4.0 and rewatch <= 0 and status != "completed":
            continue

        prio = (3.5 if is_fav else 0.0) + (rating if rating > 0 else 3.6) + min(2.5, rewatch * 1.2)
        canons: List[str] = []
        for g in raw_genres:
            for c in normalize_genre_to_canonical(g):
                if c not in canons:
                    canons.append(c)
        primary_g = canons[0] if canons else "geral"
        g_str = "/".join(c.title() for c in canons[:2]) if canons else "Geral"
        badge = "Favorito" if is_fav else (f"{rating:.1f}★".replace(".0★", "★") if rating >= 4.0 else "Reassistido")
        scored.append((prio, primary_g, f"{title} ({badge}, {g_str})"))

    scored.sort(key=lambda x: x[0], reverse=True)

    picked: List[str] = []
    used_titles: Set[str] = set()
    used_genres: Set[str] = set()

    for _, pg, desc in scored:
        if desc not in used_titles and pg not in used_genres:
            picked.append(desc)
            used_titles.add(desc)
            used_genres.add(pg)
            if len(picked) >= limit:
                return picked

    for _, _, desc in scored:
        if desc not in used_titles:
            picked.append(desc)
            used_titles.add(desc)
            if len(picked) >= limit:
                break

    return picked


def build_explore_rerank_query(
    user_vector: Optional[Dict[str, float]],
    user_items: Optional[List[Any]] = None,
    active_personas: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Constrói a query instruction-aware anti-nicho para a vitrine principal do Explorar."""
    lines = [
        "Instrução: Avalie a afinidade narrativa, atmosfera, densidade temática e tom emocional de cada obra para este espectador. "
        "Valorize pontes narrativas (obras com o mesmo espírito criativo, tensão ou sensibilidade das obras favoritas, "
        "mesmo em gêneros ou países diferentes) e penalize obras genéricas que coincidam apenas superficialmente em rótulo de gênero."
    ]

    anchors = _select_stratified_user_anchors(user_items, limit=8)
    if anchors:
        lines.append(f"Obras-âncora favoritas do usuário: {'; '.join(anchors)}.")

    if active_personas:
        p_summaries = []
        for p in active_personas[:4]:
            p_name = str(p.get("name") or "").strip()
            p_genres = ", ".join(str(g) for g in (p.get("top_genres") or [])[:3])
            p_samples = ", ".join(str(s) for s in (p.get("sample_titles") or [])[:2])
            if p_name:
                detail = f"{p_name} ({p_genres}" + (f" — ex: {p_samples})" if p_samples else ")")
                p_summaries.append(detail)
        if p_summaries:
            lines.append(f"Facetas de gosto: {' | '.join(p_summaries)}.")

    top_genres = _extract_top_features(user_vector, "genre_", limit=5)
    top_themes = _extract_top_features(user_vector, "keyword_", limit=8, exclude_noise=True)
    top_directors = _extract_top_features(user_vector, "director_", limit=4)

    if top_genres:
        lines.append(f"Eixos de gênero habituais: {', '.join(top_genres)}.")
    if top_themes:
        lines.append(f"Temas e atmosferas recorrentes: {', '.join(top_themes)}.")
    if top_directors:
        lines.append(f"Diretores apreciados: {', '.join(top_directors)}.")

    if user_vector:
        avoid = [
            k.replace("genre_", "").title()
            for k, v in user_vector.items()
            if k.startswith("genre_") and isinstance(v, (int, float)) and v < -0.5
        ]
        if avoid:
            lines.append(f"Evitar foco principal em: {', '.join(avoid[:4])}.")

    return "\n".join(lines)


def build_recent_vibe_rerank_query(
    vibe_vector: Optional[Dict[str, float]],
    recent_items: Optional[List[Any]] = None,
) -> str:
    """Constrói a query focada no humor e ritmo de consumo recente (últimos 30 dias)."""
    lines = [
        "Instrução: Identifique obras que capturem o clima, ritmo narrativo, subtema e atmosfera das produções "
        "que o usuário assistiu recentemente, priorizando sintonia de vibe sem exigir repetição literal da mesma franquia."
    ]

    recent_anchors = _select_stratified_user_anchors(recent_items, limit=6)
    if recent_anchors:
        lines.append(f"Consumo recente em destaque: {'; '.join(recent_anchors)}.")

    vibe_genres = _extract_top_features(vibe_vector, "genre_", limit=4)
    vibe_themes = _extract_top_features(vibe_vector, "keyword_", limit=8, exclude_noise=True)
    if vibe_genres:
        lines.append(f"Gêneros do momento: {', '.join(vibe_genres)}.")
    if vibe_themes:
        lines.append(f"Temas em alta na semana: {', '.join(vibe_themes)}.")

    return "\n".join(lines)


def build_together_rerank_query(
    user_a_name: str,
    vector_a: Optional[Dict[str, float]],
    personas_a: Optional[List[Dict[str, Any]]],
    user_b_name: str,
    vector_b: Optional[Dict[str, float]],
    personas_b: Optional[List[Dict[str, Any]]],
) -> str:
    """Constrói query de interseção criativa para o modo 'Assistir Juntos' (dupla de usuários)."""
    name_a = (user_a_name or "Pessoa A").split()[0]
    name_b = (user_b_name or "Pessoa B").split()[0]

    genres_a = _extract_top_features(vector_a, "genre_", limit=4)
    themes_a = _extract_top_features(vector_a, "keyword_", limit=6, exclude_noise=True)
    genres_b = _extract_top_features(vector_b, "genre_", limit=4)
    themes_b = _extract_top_features(vector_b, "keyword_", limit=6, exclude_noise=True)

    p_names_a = [str(p.get("name")) for p in (personas_a or [])[:3] if p.get("name")]
    p_names_b = [str(p.get("name")) for p in (personas_b or [])[:3] if p.get("name")]

    shared_themes = sorted(set(themes_a) & set(themes_b))

    lines = [
        "Instrução: Encontre obras ideais para duas pessoas assistirem juntas, funcionando como ponte criativa "
        "que una ritmo, atmosfera e temas envolventes para ambos os perfis simultaneamente.",
        f"Perfil de {name_a}: gêneros {', '.join(genres_a) or 'variados'}"
        + (f"; temas {', '.join(themes_a)}" if themes_a else "")
        + (f"; facetas {', '.join(p_names_a)}" if p_names_a else "")
        + ".",
        f"Perfil de {name_b}: gêneros {', '.join(genres_b) or 'variados'}"
        + (f"; temas {', '.join(themes_b)}" if themes_b else "")
        + (f"; facetas {', '.join(p_names_b)}" if p_names_b else "")
        + ".",
    ]
    if shared_themes:
        lines.append(f"Interseção direta de temas: {', '.join(shared_themes)}.")

    return "\n".join(lines)


async def fetch_openrouter_rerank_scores(
    query: str,
    documents: List[str],
    timeout: float = 4.0,
) -> Optional[Dict[int, float]]:
    """
    Chama POST {OPENAI_BASE_URL}/rerank percorrendo a cadeia `settings.rerank_models`
    (`mongodb/rerank-3-lite` -> `cohere/rerank-5-fast`) em caso de erro transitório.
    Retorna `{indice_original: relevance_score}` ou `None` se indisponível.
    """
    if not settings.RERANK_ENABLED:
        return None
    api_key = (settings.OPENAI_API_KEY or "").strip()
    if not api_key or not query or not documents:
        return None

    models_chain = settings.rerank_models
    if not models_chain:
        return None

    url = f"{settings.OPENAI_BASE_URL.rstrip('/')}/rerank"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://omniwatch.app",
        "X-Title": "OmniWatch",
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        for idx_m, model_slug in enumerate(models_chain):
            payload = {
                "model": model_slug,
                "query": query,
                "documents": documents,
                "top_n": len(documents),
            }
            try:
                resp = await client.post(url, json=payload, headers=headers, timeout=timeout)
                if resp.status_code == 200:
                    body = resp.json()
                    results = body.get("results") if isinstance(body, dict) else None
                    if not isinstance(results, list) or not results:
                        logger.warning(f"[Reranker] Resposta vazia do modelo {model_slug}.")
                        continue

                    scores_by_idx: Dict[int, float] = {}
                    for entry in results:
                        if not isinstance(entry, dict):
                            continue
                        doc_idx = entry.get("index")
                        rel_score = entry.get("relevance_score")
                        if rel_score is None:
                            rel_score = entry.get("score")
                        if isinstance(doc_idx, int) and 0 <= doc_idx < len(documents) and isinstance(rel_score, (int, float)):
                            val = float(rel_score)
                            if not math.isnan(val) and not math.isinf(val):
                                scores_by_idx[doc_idx] = val

                    if scores_by_idx:
                        return scores_by_idx
                else:
                    logger.warning(
                        f"[Reranker] Modelo {model_slug} retornou HTTP {resp.status_code}"
                        + (f"; tentando fallback {models_chain[idx_m + 1]}..." if idx_m + 1 < len(models_chain) else ".")
                    )
            except Exception as exc:
                logger.warning(
                    f"[Reranker] Falha em {model_slug} ({type(exc).__name__}: {exc})"
                    + (f"; tentando fallback {models_chain[idx_m + 1]}..." if idx_m + 1 < len(models_chain) else ".")
                )

    return None


def _normalize_relevance_scores(raw_scores: Dict[int, float]) -> Dict[int, float]:
    """Garante scores em [0.0, 1.0], aplicando sigmoide caso algum provedor retorne logits brutos."""
    if not raw_scores:
        return {}
    vals = list(raw_scores.values())
    needs_sigmoid = any(v < 0.0 or v > 1.0 for v in vals)
    if needs_sigmoid:
        return {
            idx: float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, v)))))
            for idx, v in raw_scores.items()
        }
    return {idx: max(0.0, min(1.0, float(v))) for idx, v in raw_scores.items()}


def compute_calibrated_rerank_deltas(
    raw_scores: Dict[int, float],
    candidates: List[Dict[str, Any]],
    dominant_genres: Optional[Set[str]] = None,
) -> Dict[int, Tuple[float, bool]]:
    """
    Converte os scores do Cross-Encoder em ajustes calibrados [-6.0, +8.5] sobre o OmniMatch:
    - Combina posição relativa no lote (60% Z-score mediano suave) + âncora absoluta (40% centrada em 0.45).
    - Trava de qualidade: relevância absoluta < 0.38 jamais recebe bônus positivo (evita promover o 'menos pior').
    - Bônus assimétrico Anti-Nicho: candidatos fora do gênero #1/#2 dominante ganham até +8.5 pts e selo
      '🎯 Ponte Narrativa' quando o Cross-Encoder confirma alta sintonia textual; obras do nicho dominante
      têm teto +6.0 pts com amortecimento de headroom perto de 98% (zero falsos 100%).
    """
    norm_scores = _normalize_relevance_scores(raw_scores)
    if len(norm_scores) < 2:
        return {}

    dom = dominant_genres or set()
    arr = np.array(list(norm_scores.values()), dtype=np.float64)
    median_val = float(np.median(arr))
    std_val = max(0.06, float(np.std(arr)))

    deltas: Dict[int, Tuple[float, bool]] = {}
    for idx, s_val in norm_scores.items():
        if idx < 0 or idx >= len(candidates):
            continue
        cand = candidates[idx]
        old_score = float(cand.get("match_score") or 50.0)

        rel_signal = math.tanh((s_val - median_val) / (1.25 * std_val))
        abs_signal = max(-1.0, min(1.0, (s_val - 0.45) / 0.35))
        signal = 0.60 * rel_signal + 0.40 * abs_signal

        # Guard: relevância baixa nunca recebe boost positivo mesmo se o lote inteiro for fraco
        if s_val < 0.38 and signal > 0.0:
            signal = 0.0

        _, cand_canons = _extract_candidate_genres(cand)
        primary_cand_genres = set(list(cand_canons)[:2])
        is_non_dominant = bool(dom and cand_canons and not (primary_cand_genres <= dom))

        if signal >= 0.0:
            max_pos = 8.5 if is_non_dominant else 6.0
            raw_delta = signal * max_pos
            # Amortecimento progressivo de headroom acima de 84% para evitar falsos 100%
            if old_score > 84.0:
                headroom = max(0.0, min(1.0, (98.0 - old_score) / 14.0))
                raw_delta *= headroom
        else:
            raw_delta = signal * 6.0

        delta = round(float(max(-6.0, min(8.5, raw_delta))), 1)
        is_bridge = bool(is_non_dominant and delta >= 3.0 and s_val >= 0.52)
        deltas[idx] = (delta, is_bridge)

    return deltas


def select_rerank_finalists(
    pool: List[Dict[str, Any]],
    top_affinity: int = 22,
    top_challengers: int = 10,
    dominant_genres: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Seleciona até `top_affinity + top_challengers` candidatos elegíveis (com texto rico) para audição no Reranker:
    - `top_affinity`: maiores notas atuais do OmniMatch (refina o pódio e rebaixa falsos positivos).
    - `top_challengers`: obras de alta qualidade (nota amortecida >= 6.8 e match_score >= 52%) fora do gênero
      dominante que hoje ficariam na faixa 52%-68% sem chance de cruzar o piso de 60% sem uma ponte narrativa.
    """
    if not pool:
        return []

    dom = dominant_genres or set()
    eligible = [c for c in pool if build_candidate_rerank_document(c) is not None]
    if len(eligible) <= top_affinity + top_challengers:
        return eligible

    by_score = sorted(eligible, key=lambda c: float(c.get("match_score") or 0.0), reverse=True)
    selected = list(by_score[:top_affinity])
    selected_refs = {id(c) for c in selected}

    def _damped_q(c: Dict[str, Any]) -> float:
        va = float(c.get("vote_average") or 0.0)
        vc = float(c.get("vote_count") or 0.0)
        return (va * vc + 6.5 * 50.0) / (vc + 50.0)

    challengers: List[Tuple[float, Dict[str, Any]]] = []
    for c in by_score[top_affinity:]:
        if id(c) in selected_refs:
            continue
        m_sc = float(c.get("match_score") or 0.0)
        if m_sc < 52.0:
            continue
        dq = _damped_q(c)
        if dq < 6.8:
            continue
        _, canons = _extract_candidate_genres(c)
        novel_bonus = 2.5 if (dom and canons and len(canons - dom) > 0) else 0.0
        challenger_prio = m_sc * 0.55 + dq * 4.0 + novel_bonus
        challengers.append((challenger_prio, c))

    challengers.sort(key=lambda x: x[0], reverse=True)
    for _, c in challengers[:top_challengers]:
        selected.append(c)
        selected_refs.add(id(c))

    if len(selected) < top_affinity + top_challengers:
        for c in by_score[top_affinity:]:
            if id(c) not in selected_refs:
                selected.append(c)
                selected_refs.add(id(c))
                if len(selected) >= top_affinity + top_challengers:
                    break

    return selected


async def apply_neural_rerank(
    candidates: List[Dict[str, Any]],
    query: str,
    user_vector: Optional[Dict[str, float]] = None,
    top_affinity: int = 22,
    top_challengers: int = 10,
    timeout: float = 4.0,
) -> List[Dict[str, Any]]:
    """
    Aplica o 2º estágio de Cross-Encoder Reranking in-place sobre os finalistas do `candidates`.
    Se desabilitado, sem chave ou em caso de falha na rede, retorna `candidates` intacto (fallback zero-risco).
    """
    if not candidates or len(candidates) < 3 or not settings.RERANK_ENABLED or not settings.OPENAI_API_KEY:
        return candidates

    dominant_genres = _extract_dominant_genres(user_vector, top_n=2)
    finalists = select_rerank_finalists(
        candidates,
        top_affinity=top_affinity,
        top_challengers=top_challengers,
        dominant_genres=dominant_genres,
    )
    if len(finalists) < 3:
        return candidates

    indexed_finalists: List[Dict[str, Any]] = []
    documents: List[str] = []
    for cand in finalists:
        doc = build_candidate_rerank_document(cand)
        if doc:
            indexed_finalists.append(cand)
            documents.append(doc)

    if len(documents) < 3:
        return candidates

    raw_scores = await fetch_openrouter_rerank_scores(query=query, documents=documents, timeout=timeout)
    if not raw_scores:
        return candidates

    deltas = compute_calibrated_rerank_deltas(
        raw_scores=raw_scores,
        candidates=indexed_finalists,
        dominant_genres=dominant_genres,
    )
    if not deltas:
        return candidates

    for doc_idx, (delta, is_bridge) in deltas.items():
        cand = indexed_finalists[doc_idx]
        old_score = float(cand.get("match_score") or 0.0)
        new_score = round(max(0.0, min(98.5, old_score + delta)), 1)
        cand["match_score"] = new_score
        cand["_rerank_delta"] = delta
        cand["_rerank_score"] = round(float(raw_scores.get(doc_idx, 0.0)), 4)

        if is_bridge:
            tags = list(cand.get("match_tags") or [])
            if BRIDGE_TAG not in tags:
                if len(tags) >= 3:
                    tags = [tags[0], BRIDGE_TAG, tags[1]]
                else:
                    tags.append(BRIDGE_TAG)
                cand["match_tags"] = tags[:3]

    return candidates
