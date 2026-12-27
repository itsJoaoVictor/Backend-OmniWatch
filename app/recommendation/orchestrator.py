import asyncio
import httpx
import logging
import math
import numpy as np

logger = logging.getLogger(__name__)
from typing import List, Dict, Any, Optional, Set, Tuple
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from app.users.models import User
from app.core.config import settings
from app.recommendation.matcher import calculate_match_score, compute_omnimatch_score
from app.recommendation.embeddings import build_text_for_embedding, generate_embeddings_batch, calculate_cosine_similarity
from app.recommendation.vector_builder import WEIGHTS, normalize_genre_to_canonical

# TMDB genre_id → pt-BR name (matches vector keys like "genre_ação")
GENRE_MAP = {
    28: "ação", 12: "aventura", 16: "animação", 35: "comédia", 80: "crime",
    99: "documentário", 18: "drama", 10751: "família", 14: "fantasia", 36: "história",
    27: "terror", 10402: "música", 9648: "mistério", 10749: "romance", 878: "ficção científica",
    10770: "cinema tv", 53: "thriller", 10752: "guerra", 37: "faroeste",
    10759: "ação", 10762: "infantil", 10763: "notícias", 10764: "reality",
    10765: "ficção científica", 10766: "novela", 10767: "talk", 10768: "guerra"
}

GENRE_MAP_REVERSE = {v: k for k, v in GENRE_MAP.items()}

# Keyword name → TMDB keyword ID (common ones for discover filtering)
KEYWORD_MAP = {
    "superhero": 9715, "super-herói": 9715,
    "based on novel": 818, "time travel": 4379, "space": 1526,
    "dystopia": 4565, "spy": 3691, "heist": 9748, "revenge": 161562,
    "zombie": 12377, "vampire": 12377, "magic": 9882,
    "artificial intelligence": 9882, "robot": 11451,
    "sports": 12655, "war": 10752,
}

TV_GENRE_MAP = {
    "ação": "10759", "aventura": "10759", "action & adventure": "10759",
    "ficção científica": "10765", "fantasia": "10765", "sci-fi & fantasy": "10765",
    "guerra": "10768", "política": "10768", "war & politics": "10768",
    "comédia": "35", "drama": "18", "animação": "16", "mistério": "9648", "crime": "80",
    "documentário": "99", "faroeste": "37", "família": "10751",
    "infantil": "10762", "kids": "10762", "notícias": "10763", "news": "10763",
    "reality": "10764", "novela": "10766", "soap": "10766",
    "talk": "10767", "talk show": "10767",
}

def compute_adaptive_anchor_floor(ratings: List[float]) -> float:
    """
    Calcula o piso adaptativo de nota para âncoras de ouro:
    - < 5 notas: usa padrão 4.0
    - Caso contrário: max(3.5, min(4.0, média_do_usuário + 0.5))
      (alinhado com o rótulo 'legal' em 3.5★ no frontend).
    """
    valid = [float(r) for r in (ratings or []) if r is not None and float(r) > 0]
    if len(valid) < 5:
        return 4.0
    avg_r = sum(valid) / len(valid)
    return round(max(3.5, min(4.0, avg_r + 0.5)), 2)


def _select_rotating_anchors(
    anchors_list: List[Any],
    fixed_count: int = 3,
    rotating_count: int = 5,
    seed_key: str = "",
) -> List[Tuple[float, str, int]]:
    """
    Seleciona `fixed_count` âncoras fixas (1 por gênero primário distinto, maior prioridade)
    + `rotating_count` âncoras rotacionadas deterministicamente por ciclo (`seed_key`),
    priorizando primeiro gêneros ainda não cobertos pelas fixas e depois amostragem ponderada
    pela prioridade sem reposição.
    """
    import random

    selected: List[Tuple[float, str, int]] = []
    seen_ids: Set[int] = set()
    used_genres: Set[str] = set()

    # 1. Fixas: 1 melhor obra de cada gênero primário distinto
    for prio, mt, tid, pg in anchors_list:
        if tid not in seen_ids and pg not in used_genres:
            selected.append((prio, mt, tid))
            seen_ids.add(tid)
            used_genres.add(pg)
            if len(selected) >= fixed_count:
                break

    if len(selected) < fixed_count:
        for prio, mt, tid, _ in anchors_list:
            if tid not in seen_ids:
                selected.append((prio, mt, tid))
                seen_ids.add(tid)
                if len(selected) >= fixed_count:
                    break

    # 2. Rotacionadas: Grupo A (gêneros descobertos) -> Grupo B (demais bem avaliadas)
    remaining = [(prio, mt, tid, pg) for prio, mt, tid, pg in anchors_list if tid not in seen_ids]
    if not remaining or rotating_count <= 0:
        return selected

    group_a = [a for a in remaining if a[3] not in used_genres]
    group_b = [a for a in remaining if a[3] in used_genres]
    rng = random.Random(seed_key)

    def _weighted_sample(pool: List[Any], count: int) -> List[Tuple[float, str, int]]:
        chosen: List[Tuple[float, str, int]] = []
        avail = list(pool)
        while avail and len(chosen) < count:
            weights = [max(0.1, float(a[0])) for a in avail]
            picked = rng.choices(avail, weights=weights, k=1)[0]
            avail.remove(picked)
            if picked[2] not in seen_ids:
                seen_ids.add(picked[2])
                chosen.append((picked[0], picked[1], picked[2]))
        return chosen

    rot_picked = _weighted_sample(group_a, rotating_count)
    if len(rot_picked) < rotating_count:
        rot_picked.extend(_weighted_sample(group_b, rotating_count - len(rot_picked)))

    selected.extend(rot_picked)
    return selected


async def fetch_discover_candidates(
    user_vector: Dict[str, float],
    db=None,
    user_id: str = None,
    persona_id: Optional[str] = None,
    allowed_media_keys: Optional[Set[Tuple[str, int]]] = None,
    expansion_seeds: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Recuperação Multi-Funil de Candidatos TMDB (Sub-etapa 2.1 + Ideia 9):
    4 funis assíncronos paralelos com fusão por postos recíprocos (RRF):
    - Funil 1 (35%): Grafo Comportamental Direto (/recommendations das 3-5 âncoras de ouro)
    - Funil 2 (35%): Discover Paramétrico Booleano Fino (conjunção AND ',' de gêneros, sem dealbreakers, vote_avg >= 6.8)
    - Funil 3 (15%): Franquias & Autoria Cruzada (/collection/{id} + /person/{id}/combined_credits de diretores)
    - Funil 4 (15%): Momentum & Streaming BR (/discover com watch_region=BR e flatrate)
    Reduz chamadas HTTP externas de 112 para 12-16 requisições consolidadas.
    """
    if not settings.TMDB_API_KEY:
        return []

    user_items = []
    golden_anchors = []
    fallback_anchors = []
    user_ratings_all: List[float] = []
    known_collection_ids = set()
    signature_director_ids = set()
    dealbreaker_genre_ids = []
    live_genre_name_to_id: Dict[str, int] = {}

    genre_features = [(k.replace("genre_", ""), v) for k, v in user_vector.items() if k.startswith("genre_") and v > 0]
    genre_features.sort(key=lambda x: x[1], reverse=True)
    top_genres = [g for g, _ in genre_features[:6]]
    persona_focus_genres: Set[str] = set(top_genres[:3]) if persona_id else set()

    if db and user_id:
        try:
            from app.tracking.services import get_user_list
            user_items = await get_user_list(db, user_id)

            # 1ª passada: calcula piso adaptativo de nota por usuário: max(3.5, min(4.0, média + 0.5))
            for li in user_items:
                r_raw = getattr(li, "rating", None)
                if r_raw is not None and float(r_raw) > 0:
                    user_ratings_all.append(float(r_raw))
            anchor_floor = compute_adaptive_anchor_floor(user_ratings_all)

            for list_item in user_items:
                media = list_item.media
                if not media:
                    continue

                if media.genres:
                    for g in media.genres:
                        if isinstance(g, dict):
                            _name = str(g.get("name", "")).lower()
                            _gid = g.get("id")
                            if _name and _gid:
                                live_genre_name_to_id[_name] = _gid

                if allowed_media_keys is not None and (media.media_type, media.tmdb_id) not in allowed_media_keys:
                    continue

                is_fav = getattr(list_item, "is_favorite", False)
                rating = float(getattr(list_item, "rating", 0.0) or 0.0)
                rewatch = getattr(list_item, "rewatch_count", 0) or 0
                status = str(getattr(list_item, "status", "") or "")

                primary_g = "geral"
                media_canons: List[str] = []
                if media.genres and isinstance(media.genres, list):
                    for g_entry in media.genres:
                        canons = normalize_genre_to_canonical(g_entry)
                        if canons:
                            media_canons.extend(canons)
                    if media_canons:
                        primary_g = media_canons[0]
                if persona_focus_genres:
                    if not (set(media_canons) & persona_focus_genres):
                        continue
                    for mc in media_canons:
                        if mc in persona_focus_genres:
                            primary_g = mc
                            break

                # Âncoras de ouro: favoritas, rating >= piso adaptativo (3.5..4.0), reassistidas ou seeds da vibe recente
                if is_fav or rating >= anchor_floor or rewatch > 0 or allowed_media_keys is not None:
                    priority = (3.0 if is_fav else 0.0) + (rating or 3.5) + (2.0 if rewatch > 0 else 0.0)
                    golden_anchors.append((priority, media.media_type, media.tmdb_id, primary_g))
                elif rating >= 3.5 or (status == "completed" and (rating == 0.0 or rating >= 3.5)):
                    fb_prio = rating if rating > 0 else 3.2
                    fallback_anchors.append((fb_prio, media.media_type, media.tmdb_id, primary_g))

                if getattr(media, "collection_tmdb_id", None):
                    known_collection_ids.add(media.collection_tmdb_id)

                if media.crew_ids:
                    for entry in media.crew_ids:
                        pid = entry.get("person_id")
                        name = entry.get("name", "")
                        if pid and name and user_vector.get(f"director_{name.lower()}", 0.0) >= 1.5:
                            signature_director_ids.add(pid)
        except Exception:
            pass

    # Dealbreakers: gêneros com peso explicitamente negativo no perfil
    for k, v in user_vector.items():
        if k.startswith("genre_") and v < 0:
            canon = k.replace("genre_", "")
            gid = GENRE_MAP_REVERSE.get(canon)
            if gid:
                dealbreaker_genre_ids.append(str(gid))

    without_genres_str = ",".join(set(dealbreaker_genre_ids)) if dealbreaker_genre_ids else None

    # Seleção adaptativa com 3 âncoras fixas (núcleo estratificado) + 5 rotacionadas por dia (ponderadas)
    from datetime import datetime, timezone
    day_of_year = datetime.now(timezone.utc).timetuple().tm_yday
    discover_page = (day_of_year % 3) + 1
    br_page = (day_of_year % 2) + 1
    br_sort = "vote_average.desc" if (day_of_year % 2 == 1) else "popularity.desc"

    golden_anchors.sort(key=lambda x: x[0], reverse=True)
    fallback_anchors.sort(key=lambda x: x[0], reverse=True)

    movie_pool = [a for a in golden_anchors if a[1] == "movie"]
    if len(movie_pool) < 8:
        movie_pool = movie_pool + [a for a in fallback_anchors if a[1] == "movie"]
    tv_pool = [a for a in golden_anchors if a[1] == "tv"]
    if len(tv_pool) < 8:
        tv_pool = tv_pool + [a for a in fallback_anchors if a[1] == "tv"]

    top_movie_anchors = _select_rotating_anchors(
        movie_pool, fixed_count=3, rotating_count=5, seed_key=f"{user_id}:{day_of_year}:movie"
    )
    top_tv_anchors = _select_rotating_anchors(
        tv_pool, fixed_count=3, rotating_count=5, seed_key=f"{user_id}:{day_of_year}:tv"
    )
    top_anchors = top_movie_anchors + top_tv_anchors

    # Sub-funil Novos Horizontes: injeta até 2 filmes + 2 séries outliers positivos do HDBSCAN
    if not persona_id and allowed_media_keys is None and expansion_seeds:
        used_anchor_keys = {(mt, tid) for _, mt, tid in top_anchors}
        added_exp = {"movie": 0, "tv": 0}
        for seed in expansion_seeds:
            s_type = seed.get("media_type", "movie")
            s_id = seed.get("tmdb_id")
            if not s_id or s_type not in ("movie", "tv"):
                continue
            if added_exp[s_type] >= 2 or (s_type, int(s_id)) in used_anchor_keys:
                continue
            top_anchors.append((0.0, s_type, int(s_id)))
            used_anchor_keys.add((s_type, int(s_id)))
            added_exp[s_type] += 1

    headers = {
        "accept": "application/json",
        "Authorization": f"Bearer {settings.TMDB_API_KEY}"
    }

    async def fetch_endpoint(_client: Any, endpoint: str, media_type: Optional[str], params: Dict[str, Any]) -> List[Dict[str, Any]]:
        from app.core.tmdb_client import tmdb_get_json
        default_params = {"language": "pt-BR", "page": 1}
        default_params.update(params)
        data = await tmdb_get_json(endpoint, params=default_params, timeout=12.0)
        if not data:
            return []
        if "results" in data:
            raw_list = data.get("results", [])
        elif "parts" in data:
            raw_list = data.get("parts", [])
            for r in raw_list:
                r["media_type"] = "movie"
        elif "crew" in data:
            raw_list = [c for c in data.get("crew", []) if c.get("job") == "Director"]
        else:
            raw_list = []

        for r in raw_list:
            if media_type:
                r["media_type"] = media_type
            elif "media_type" not in r:
                r["media_type"] = "movie" if "title" in r else "tv"
        return raw_list

    async with httpx.AsyncClient() as client:
        # === FUNIL 1: Grafo Comportamental Direto (35%) ===
        funnel_1_tasks = []
        for _, mtype, tid in top_anchors:
            endpoint = f"/{mtype}/{tid}/recommendations"
            funnel_1_tasks.append(fetch_endpoint(client, endpoint, mtype, {"page": 1}))

        # === FUNIL 2: Discover Paramétrico Multi-Eixo (35%) ===
        funnel_2_tasks = []

        top_m_ids = []
        for g in top_genres:
            gid = live_genre_name_to_id.get(g) or GENRE_MAP_REVERSE.get(g)
            if gid and str(gid) not in top_m_ids:
                top_m_ids.append(str(gid))

        top_tv_ids = []
        for g in top_genres:
            tid = TV_GENRE_MAP.get(g, str(GENRE_MAP_REVERSE.get(g, "")))
            if tid and str(tid) not in top_tv_ids:
                top_tv_ids.append(str(tid))

        # Cria múltiplos pares complementares de gêneros para explorar todas as facetas do usuário
        m_genre_queries = []
        if len(top_m_ids) >= 2:
            m_genre_queries.append(",".join(top_m_ids[:2]))
        elif top_m_ids:
            m_genre_queries.append(top_m_ids[0])
        if persona_id:
            if len(top_m_ids) >= 3:
                m_genre_queries.append(f"{top_m_ids[0]},{top_m_ids[2]}")
                m_genre_queries.append(f"{top_m_ids[1]},{top_m_ids[2]}")
            for single_gid in top_m_ids[:2]:
                if single_gid not in m_genre_queries:
                    m_genre_queries.append(single_gid)
        else:
            if len(top_m_ids) >= 4:
                m_genre_queries.append(",".join(top_m_ids[2:4]))
            if len(top_m_ids) >= 5:
                m_genre_queries.append(top_m_ids[4])

        tv_genre_queries = []
        if len(top_tv_ids) >= 2:
            tv_genre_queries.append(",".join(top_tv_ids[:2]))
        elif top_tv_ids:
            tv_genre_queries.append(top_tv_ids[0])
        if persona_id:
            if len(top_tv_ids) >= 3:
                tv_genre_queries.append(f"{top_tv_ids[0]},{top_tv_ids[2]}")
                tv_genre_queries.append(f"{top_tv_ids[1]},{top_tv_ids[2]}")
            for single_tid in top_tv_ids[:2]:
                if single_tid not in tv_genre_queries:
                    tv_genre_queries.append(single_tid)
        else:
            if len(top_tv_ids) >= 4:
                tv_genre_queries.append(",".join(top_tv_ids[2:4]))
            if len(top_tv_ids) >= 5:
                tv_genre_queries.append(top_tv_ids[4])

        lang_pref = None
        lang_features = [(k.replace("lang_", ""), v) for k, v in user_vector.items() if k.startswith("lang_") and v >= 2.5]
        lang_features.sort(key=lambda x: x[1], reverse=True)
        if lang_features and lang_features[0][0] != "en":
            lang_pref = lang_features[0][0]

        for idx_q, wg_m in enumerate(m_genre_queries):
            m_params = {
                "with_genres": wg_m,
                "vote_average.gte": 6.8 if idx_q == 0 else 6.6,
                "vote_count.gte": 150 if idx_q == 0 else 120,
                "sort_by": "popularity.desc",
                "page": discover_page if idx_q == 0 else 1,
            }
            if without_genres_str:
                m_params["without_genres"] = without_genres_str
            if lang_pref and idx_q == 0:
                m_params["with_original_language"] = lang_pref
            funnel_2_tasks.append(fetch_endpoint(client, "/discover/movie", "movie", m_params))

        # Eixo Prestígio + Joias Escondidas (filmes) para fugir do top-20 comercial repetitivo
        if m_genre_queries:
            prestige_m = {
                "with_genres": m_genre_queries[0],
                "vote_count.gte": 400,
                "sort_by": "vote_average.desc",
                "page": discover_page,
            }
            gems_m = {
                "with_genres": m_genre_queries[0],
                "vote_average.gte": 7.3,
                "vote_count.gte": 80,
                "vote_count.lte": 1500,
                "sort_by": "vote_average.desc",
                "page": (day_of_year % 2) + 1,
            }
            if without_genres_str:
                prestige_m["without_genres"] = without_genres_str
                gems_m["without_genres"] = without_genres_str
            funnel_2_tasks.append(fetch_endpoint(client, "/discover/movie", "movie", prestige_m))
            funnel_2_tasks.append(fetch_endpoint(client, "/discover/movie", "movie", gems_m))

        for idx_q, wg_tv in enumerate(tv_genre_queries):
            tv_params = {
                "with_genres": wg_tv,
                "vote_average.gte": 6.8 if idx_q == 0 else 6.6,
                "vote_count.gte": 80 if idx_q == 0 else 60,
                "sort_by": "popularity.desc",
                "page": discover_page if idx_q == 0 else 1,
            }
            if without_genres_str:
                tv_params["without_genres"] = without_genres_str
            if lang_pref and idx_q == 0:
                tv_params["with_original_language"] = lang_pref
            funnel_2_tasks.append(fetch_endpoint(client, "/discover/tv", "tv", tv_params))

        # Eixo Prestígio + Joias Escondidas (séries)
        if tv_genre_queries:
            prestige_tv = {
                "with_genres": tv_genre_queries[0],
                "vote_count.gte": 200,
                "sort_by": "vote_average.desc",
                "page": discover_page,
            }
            gems_tv = {
                "with_genres": tv_genre_queries[0],
                "vote_average.gte": 7.3,
                "vote_count.gte": 80,
                "vote_count.lte": 1500,
                "sort_by": "vote_average.desc",
                "page": (day_of_year % 2) + 1,
            }
            if without_genres_str:
                prestige_tv["without_genres"] = without_genres_str
                gems_tv["without_genres"] = without_genres_str
            funnel_2_tasks.append(fetch_endpoint(client, "/discover/tv", "tv", prestige_tv))
            funnel_2_tasks.append(fetch_endpoint(client, "/discover/tv", "tv", gems_tv))

        # === FUNIL 3: Franquias & Autoria Cruzada (15%) ===
        funnel_3_tasks = []
        for col_id in sorted(known_collection_ids)[:3]:
            funnel_3_tasks.append(fetch_endpoint(client, f"/collection/{col_id}", "movie", {}))
        for p_id in sorted(signature_director_ids)[:3]:
            funnel_3_tasks.append(fetch_endpoint(client, f"/person/{p_id}/combined_credits", None, {}))

        # === FUNIL 4: Momentum & Streaming BR (15%) ===
        funnel_4_tasks = []
        funnel_4_tasks.append(fetch_endpoint(client, "/discover/movie", "movie", {
            "watch_region": "BR",
            "with_watch_monetization_types": "flatrate",
            "vote_average.gte": 6.5,
            "vote_count.gte": 100,
            "sort_by": br_sort,
            "page": br_page,
        }))
        funnel_4_tasks.append(fetch_endpoint(client, "/discover/tv", "tv", {
            "watch_region": "BR",
            "with_watch_monetization_types": "flatrate",
            "vote_average.gte": 6.5,
            "vote_count.gte": 50,
            "sort_by": br_sort,
            "page": br_page,
        }))
        if not persona_id and allowed_media_keys is None:
            funnel_4_tasks.append(fetch_endpoint(client, "/trending/all/week", None, {"page": 1}))

        res_f1, res_f2, res_f3, res_f4 = await asyncio.gather(
            asyncio.gather(*funnel_1_tasks, return_exceptions=True) if funnel_1_tasks else asyncio.sleep(0, result=[]),
            asyncio.gather(*funnel_2_tasks, return_exceptions=True) if funnel_2_tasks else asyncio.sleep(0, result=[]),
            asyncio.gather(*funnel_3_tasks, return_exceptions=True) if funnel_3_tasks else asyncio.sleep(0, result=[]),
            asyncio.gather(*funnel_4_tasks, return_exceptions=True) if funnel_4_tasks else asyncio.sleep(0, result=[]),
        )

    # === FUSÃO POR POSTOS RECÍPROCOS (RRF) ===
    k_rrf = 60.0
    w_f1 = 0.35
    w_f2 = 0.35
    w_f3 = 0.15
    w_f4 = 0.15

    rrf_scores: Dict[Tuple[str, int], float] = {}
    candidate_map: Dict[Tuple[str, int], Dict[str, Any]] = {}

    def ingest_funnel_results(results_batch: Any, weight: float):
        if not isinstance(results_batch, (list, tuple)):
            return
        for b in results_batch:
            if not isinstance(b, list):
                continue
            rank_by_type = {"movie": 0, "tv": 0}
            for c in b:
                cid = c.get("id")
                mtype = c.get("media_type", "movie")
                if not cid or mtype not in ("movie", "tv"):
                    continue

                # Filtro de tração mínima para candidatos gerais já lançados (elimina ruído com 0 ou 1 voto)
                vc = float(c.get("vote_count", 0) or 0)
                r_date = c.get("release_date") or c.get("first_air_date")
                is_past = bool(r_date and len(str(r_date)) >= 4 and str(r_date)[:4].isdigit())
                if is_past and vc < (20.0 if mtype == "movie" else 15.0):
                    continue

                rank_idx = rank_by_type[mtype]
                rank_by_type[mtype] += 1
                key = (mtype, cid)
                if key not in candidate_map:
                    candidate_map[key] = c
                rrf_scores[key] = rrf_scores.get(key, 0.0) + (weight / (k_rrf + rank_idx + 1))

    ingest_funnel_results(res_f1, w_f1)
    ingest_funnel_results(res_f2, w_f2)
    ingest_funnel_results(res_f3, w_f3)
    ingest_funnel_results(res_f4, w_f4)

    sorted_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)
    movie_cands: List[Dict[str, Any]] = []
    tv_cands: List[Dict[str, Any]] = []
    for key in sorted_keys:
        c = candidate_map[key]
        c["_rrf_score"] = rrf_scores[key]
        if key[0] == "movie" and len(movie_cands) < 100:
            movie_cands.append(c)
        elif key[0] == "tv" and len(tv_cands) < 100:
            tv_cands.append(c)
        if len(movie_cands) >= 100 and len(tv_cands) >= 100:
            break

    return movie_cands + tv_cands


def resolve_safe_media_type(item: Dict[str, Any]) -> Optional[str]:
    """
    Resolve e valida o media_type ('movie' ou 'tv') de forma segura sem adivinhação cega.
    Evita colisão cross-mídia (ex.: sobrescrever embedding de Série com Filme de mesmo tmdb_id)
    mesmo quando o campo `media_type` estiver ausente no dicionário.
    Retorna None se for realmente ambíguo/indeterminável.
    """
    if not isinstance(item, dict):
        return None
    raw = str(item.get("media_type") or "").strip().lower()
    if raw in ("movie", "tv"):
        return raw

    has_tv_signals = bool(
        item.get("first_air_date")
        or item.get("episode_run_time")
        or item.get("number_of_seasons")
        or item.get("number_of_episodes")
        or (item.get("name") and not item.get("title"))
    )
    has_movie_signals = bool(
        item.get("release_date")
        and not item.get("first_air_date")
        and not item.get("name")
    ) or bool(item.get("title") and not item.get("name") and not item.get("first_air_date"))

    if has_tv_signals and not has_movie_signals:
        return "tv"
    if has_movie_signals and not has_tv_signals:
        return "movie"
    return None


def _find_first_unseen_prior_in_collection(
    col_resp: Any,
    current_tmdb_id: int,
    user_seen_keys: Set[Tuple[str, int]],
    today_str: Optional[str] = None,
) -> Optional[int]:
    """
    Percorre os filmes já lançados de uma coleção do TMDB em ordem cronológica
    até `current_tmdb_id` e retorna o ID do primeiro capítulo anterior não visto
    em `user_seen_keys` (ex.: Despicable Me 4 -> 2 se só viu o 1; Pets 2 -> 1 se não viu nenhum).
    """
    if not col_resp or not getattr(col_resp, "parts", None):
        return None

    from datetime import datetime, timezone
    cutoff = today_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    released_parts = []
    for p in col_resp.parts:
        pid = getattr(p, "id", None) or (p.get("id") if isinstance(p, dict) else None)
        if not pid:
            continue
        rdate = str(
            getattr(p, "release_date", None)
            or (p.get("release_date") if isinstance(p, dict) else "")
            or ""
        ).strip()
        if not rdate or len(rdate) < 4:
            continue
        if len(rdate) >= 10 and rdate[:10] > cutoff:
            continue
        released_parts.append((rdate, int(pid)))

    if not released_parts:
        return None

    released_parts.sort(key=lambda x: x[0])

    for _, pid in released_parts:
        if pid == int(current_tmdb_id):
            return None
        if ("movie", pid) not in user_seen_keys:
            return pid

    return None


async def enrich_candidates_with_details(
    candidates: List[Dict[str, Any]],
    user_vector: Optional[Dict[str, float]] = None,
    db: Optional[AsyncSession] = None,
    seen_keys: Optional[set] = None,
    allow_collection_redirect: bool = True
) -> List[Dict[str, Any]]:
    """
    Enriquecimento 1-RTT TMDB (append_to_response=credits,keywords,watch/providers,belongs_to_collection)
    + Curadoria Collection Gate (redireciona para Filme 1 se franquia inédita - Sub-etapa 2.4)
    + Batch Embeddings OpenRouter (qwen/qwen3-embedding-8b gravados em Media - Sub-etapa 2.2).
    """
    from app.details.services import fetch_movie_details, fetch_tv_details
    import math

    if not candidates:
        return []

    movies = [c for c in candidates if c.get("media_type") == "movie"]
    tv = [c for c in candidates if c.get("media_type") == "tv"]

    def compute_rrf_ranking(pool: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not pool:
            return []

        def get_fast_affinity(cand: Dict[str, Any]) -> float:
            if not user_vector:
                return 0.0
            g_score = 0.0
            for g_id in cand.get("genre_ids", []):
                for canon in normalize_genre_to_canonical(g_id):
                    g_score += user_vector.get(f"genre_{canon}", 0.0)
            for g in cand.get("genres", []):
                for canon in normalize_genre_to_canonical(g):
                    g_score += user_vector.get(f"genre_{canon}", 0.0)

            lang = cand.get("original_language", "")
            lang_score = user_vector.get(f"lang_{lang}", 0.0) if lang else 0.0
            return g_score + 0.5 * lang_score

        def get_quality_score(cand: Dict[str, Any]) -> float:
            va = float(cand.get("vote_average") or 0.0)
            vc = float(cand.get("vote_count") or 0.0)
            damped_vote = (va * vc + 6.5 * 50.0) / (vc + 50.0)
            pop = float(cand.get("popularity") or 0.0)
            return damped_vote + 0.25 * math.log1p(max(0.0, pop))

        def get_collab_priority(cand: Dict[str, Any]) -> float:
            return 1.0 if cand.get("collaborative") else 0.0

        sorted_by_aff = sorted(pool, key=get_fast_affinity, reverse=True)
        aff_rank = {id(c): i + 1 for i, c in enumerate(sorted_by_aff)}

        sorted_by_qual = sorted(pool, key=get_quality_score, reverse=True)
        qual_rank = {id(c): i + 1 for i, c in enumerate(sorted_by_qual)}

        sorted_by_collab = sorted(pool, key=get_collab_priority, reverse=True)
        collab_rank = {id(c): i + 1 for i, c in enumerate(sorted_by_collab)}

        k_rrf = 60.0
        w_aff = 1.0 if user_vector else 0.0
        w_qual = 0.6
        w_collab = 0.8

        for c in pool:
            cid_ref = id(c)
            rrf = (
                (w_aff / (k_rrf + aff_rank[cid_ref])) +
                (w_qual / (k_rrf + qual_rank[cid_ref])) +
                (w_collab / (k_rrf + collab_rank[cid_ref]))
            )
            aff_val = get_fast_affinity(c)
            c["_rrf_score"] = rrf * (1.0 + max(0.0, aff_val) / 20.0)

        return sorted(pool, key=lambda c: c.get("_rrf_score", 0.0), reverse=True)

    sorted_movies = compute_rrf_ranking(movies)
    sorted_tv = compute_rrf_ranking(tv)

    top_candidates = sorted_movies[:85] + sorted_tv[:85]

    async def enrich_one(candidate: Dict[str, Any]) -> Dict[str, Any]:
        tmdb_id = candidate.get("id")
        media_type = candidate.get("media_type", "movie")
        try:
            if media_type == "movie":
                details = await fetch_movie_details(tmdb_id)
                # Curadoria Collection Gate Progressivo: Redireciona para o primeiro capítulo anterior não visto
                if allow_collection_redirect and hasattr(details, "belongs_to_collection") and details.belongs_to_collection and seen_keys is not None:
                    col = details.belongs_to_collection
                    col_id = col.id if hasattr(col, "id") else (col.get("id") if isinstance(col, dict) else None)
                    if col_id:
                        try:
                            from app.details.services import fetch_collection_details
                            col_resp = await fetch_collection_details(col_id)
                            target_id = _find_first_unseen_prior_in_collection(
                                col_resp,
                                current_tmdb_id=int(tmdb_id),
                                user_seen_keys=seen_keys,
                            )
                            if target_id and target_id != tmdb_id:
                                first_details = await fetch_movie_details(target_id)
                                details = first_details
                                candidate["id"] = first_details.id
                                candidate["_collection_redirect"] = True
                        except Exception:
                            pass

                candidate["title"] = getattr(details, "title", None) or getattr(details, "name", "")
                if getattr(details, "original_title", None):
                    candidate["original_title"] = details.original_title
                elif getattr(details, "original_name", None):
                    candidate["original_title"] = details.original_name
                candidate["overview"] = getattr(details, "overview", "")
                candidate["poster_path"] = getattr(details, "poster_path", None)
                candidate["backdrop_path"] = getattr(details, "backdrop_path", None)
                candidate["vote_average"] = getattr(details, "vote_average", 0.0) or candidate.get("vote_average") or 0.0
                candidate["vote_count"] = getattr(details, "vote_count", 0) or candidate.get("vote_count") or 0
                candidate["release_date"] = getattr(details, "release_date", "") or candidate.get("release_date") or candidate.get("first_air_date") or ""
                candidate["runtime"] = (
                    getattr(details, "runtime", 0)
                    or (getattr(details, "episode_run_time", [0])[0] if getattr(details, "episode_run_time", None) else 0)
                    or candidate.get("runtime")
                    or 0
                )
                candidate["cast"] = [c.name for c in details.credits.cast[:10]] if details.credits and details.credits.cast else []
                candidate["crew"] = [c.name for c in details.credits.crew if getattr(c, "job", "") in ("Director", "Creator")] if details.credits and details.credits.crew else []
                candidate["keywords_list"] = details.keywords if hasattr(details, "keywords") else []
                candidate["original_language"] = getattr(details, "original_language", "") or ""
                if getattr(details, "genres", None):
                    candidate["genre_ids"] = [
                        (getattr(g, "id", 0) if not isinstance(g, dict) else g.get("id", 0))
                        for g in details.genres
                        if (getattr(g, "id", None) if not isinstance(g, dict) else g.get("id"))
                    ]
                    candidate["genres"] = [
                        {
                            "id": (getattr(g, "id", 0) if not isinstance(g, dict) else g.get("id", 0)),
                            "name": (getattr(g, "name", "") if not isinstance(g, dict) else g.get("name", "")),
                        }
                        for g in details.genres
                        if (getattr(g, "name", None) if not isinstance(g, dict) else g.get("name"))
                    ]
                elif candidate.get("genre_ids") and not candidate.get("genres"):
                    candidate["genres"] = [
                        {"id": gid, "name": GENRE_MAP.get(gid, "").title()}
                        for gid in candidate["genre_ids"]
                        if gid in GENRE_MAP
                    ]
                if hasattr(details, "watch_providers") and details.watch_providers:
                    candidate["watch_providers_br"] = [wp.provider_name for wp in details.watch_providers if hasattr(wp, "provider_name")]
                col_obj = getattr(details, "belongs_to_collection", None)
                if col_obj:
                    candidate["belongs_to_collection"] = (
                        {"id": getattr(col_obj, "id", None), "name": getattr(col_obj, "name", "")}
                        if not isinstance(col_obj, dict) else col_obj
                    )
            else:
                details = await fetch_tv_details(tmdb_id)
                candidate["title"] = getattr(details, "title", None) or getattr(details, "name", "")
                if getattr(details, "original_title", None):
                    candidate["original_title"] = details.original_title
                elif getattr(details, "original_name", None):
                    candidate["original_title"] = details.original_name
                candidate["overview"] = getattr(details, "overview", "")
                candidate["poster_path"] = getattr(details, "poster_path", None)
                candidate["backdrop_path"] = getattr(details, "backdrop_path", None)
                candidate["vote_average"] = getattr(details, "vote_average", 0.0) or candidate.get("vote_average") or 0.0
                candidate["vote_count"] = getattr(details, "vote_count", 0) or candidate.get("vote_count") or 0
                air_date = getattr(details, "first_air_date", "") or candidate.get("first_air_date") or candidate.get("release_date") or ""
                candidate["first_air_date"] = air_date
                candidate["release_date"] = air_date
                candidate["runtime"] = (
                    getattr(details, "runtime", 0)
                    or (getattr(details, "episode_run_time", [0])[0] if getattr(details, "episode_run_time", None) else 0)
                    or candidate.get("runtime")
                    or 0
                )
                candidate["cast"] = [c.name for c in details.credits.cast[:10]] if details.credits and details.credits.cast else []
                candidate["crew"] = [c.name for c in details.credits.crew if getattr(c, "job", "") in ("Director", "Creator")] if details.credits and details.credits.crew else []
                candidate["keywords_list"] = details.keywords if hasattr(details, "keywords") else []
                candidate["original_language"] = getattr(details, "original_language", "") or ""
                if getattr(details, "genres", None):
                    candidate["genre_ids"] = [
                        (getattr(g, "id", 0) if not isinstance(g, dict) else g.get("id", 0))
                        for g in details.genres
                        if (getattr(g, "id", None) if not isinstance(g, dict) else g.get("id"))
                    ]
                    candidate["genres"] = [
                        {
                            "id": (getattr(g, "id", 0) if not isinstance(g, dict) else g.get("id", 0)),
                            "name": (getattr(g, "name", "") if not isinstance(g, dict) else g.get("name", "")),
                        }
                        for g in details.genres
                        if (getattr(g, "name", None) if not isinstance(g, dict) else g.get("name"))
                    ]
                elif candidate.get("genre_ids") and not candidate.get("genres"):
                    candidate["genres"] = [
                        {"id": gid, "name": GENRE_MAP.get(gid, "").title()}
                        for gid in candidate["genre_ids"]
                        if gid in GENRE_MAP
                    ]
                if hasattr(details, "watch_providers") and details.watch_providers:
                    candidate["watch_providers_br"] = [wp.provider_name for wp in details.watch_providers if hasattr(wp, "provider_name")]
        except Exception:
            candidate["cast"] = []
            candidate["crew"] = []
            candidate["keywords_list"] = []
            candidate["original_language"] = ""
        return candidate

    enriched = await asyncio.gather(*[enrich_one(c) for c in top_candidates])

    # === BATCH EMBEDDINGS OPENROUTER (Sub-etapa 2.2) ===
    # Usa sessão dedicada (`write_db`) para que um eventual rollback NUNCA expire os objetos ORM da sessão chamadora (MissingGreenlet)
    if db:
        try:
            from app.core.database import AsyncSessionLocal
            async with AsyncSessionLocal() as write_db:
                cand_tmdb_ids = list({c["id"] for c in enriched if c.get("id")})
                from app.media.models import Media as MediaModel
                media_rows = (await write_db.execute(
                    select(MediaModel)
                    .where(MediaModel.tmdb_id.in_(cand_tmdb_ids))
                )).scalars().all() if cand_tmdb_ids else []
                existing_media_map = {
                    (row.media_type, row.tmdb_id): row
                    for row in media_rows
                    if row.media_type in ("movie", "tv")
                }
                existing_embs = {k: row.embedding for k, row in existing_media_map.items() if row.embedding is not None}

                cands_to_embed = []
                texts_to_embed = []
                for c in enriched:
                    safe_mtype = resolve_safe_media_type(c)
                    if not safe_mtype:
                        # Sem media_type determinável, nunca reutiliza nem grava embedding para evitar corrupção cross-mídia
                        continue
                    c["media_type"] = safe_mtype
                    m_key = (safe_mtype, c.get("id"))
                    # Sincroniza vote_average / vote_count / genres no Media local caso estivessem zerados
                    row_m = existing_media_map.get(m_key)
                    if row_m is not None:
                        if c.get("vote_average") and not row_m.vote_average:
                            row_m.vote_average = float(c.get("vote_average") or 0.0)
                        if c.get("vote_count") and not row_m.vote_count:
                            row_m.vote_count = int(c.get("vote_count") or 0)
                        if c.get("genres") and not row_m.genres:
                            row_m.genres = [
                                g if isinstance(g, dict) else {"id": 0, "name": str(g)}
                                for g in c.get("genres", [])
                            ]
                        if getattr(row_m, "decision_metadata", None) and not c.get("decision_metadata"):
                            c["decision_metadata"] = row_m.decision_metadata
                        if getattr(row_m, "runtime", None) and not c.get("runtime"):
                            c["runtime"] = row_m.runtime
                    if m_key in existing_embs:
                        c["embedding"] = existing_embs[m_key]
                    elif not c.get("embedding"):
                        cands_to_embed.append(c)
                        texts_to_embed.append(build_text_for_embedding(c))

                enriched_list = list(enriched)
                decision_results: Dict[int, Dict[str, Any]] = {}
                if settings.DECISIONS_ENABLED:
                    try:
                        from app.recommendation.decision_classifier import (
                            classify_media_batch_with_decisions,
                            resolve_editorial_classification,
                        )
                        decision_results = await classify_media_batch_with_decisions(
                            enriched_list,
                            max_items=20,
                            concurrency=6,
                            prioritize_ambiguous=True,
                        )
                        for idx, dm in decision_results.items():
                            enriched_list[idx]["decision_metadata"] = dm
                    except Exception as dec_err:
                        decision_results = {}
                        pass

                if texts_to_embed:
                    batch_embeddings = await generate_embeddings_batch(texts_to_embed)
                    added_keys = set()
                    for cand_item, emb in zip(cands_to_embed, batch_embeddings):
                        if emb:
                            cand_item["embedding"] = emb
                            cid = cand_item["id"]
                            mtype = resolve_safe_media_type(cand_item)
                            if not mtype:
                                continue
                            key = (mtype, cid)
                            if key in added_keys:
                                continue
                            added_keys.add(key)
                            dm_val = cand_item.get("decision_metadata")
                            editorial_info = resolve_editorial_classification(cand_item) if dm_val else None
                            existing_m = existing_media_map.get(key)
                            if existing_m:
                                existing_m.embedding = emb
                                if cand_item.get("overview") and not getattr(existing_m, "overview", None):
                                    existing_m.overview = cand_item.get("overview")
                                if cand_item.get("popularity"):
                                    existing_m.popularity = float(cand_item.get("popularity") or 0.0)
                                if cand_item.get("vote_average"):
                                    existing_m.vote_average = float(cand_item.get("vote_average") or 0.0)
                                if cand_item.get("vote_count"):
                                    existing_m.vote_count = int(cand_item.get("vote_count") or 0)
                                if cand_item.get("watch_providers_br"):
                                    existing_m.watch_providers_br = cand_item.get("watch_providers_br")
                                if cand_item.get("runtime") and not existing_m.runtime:
                                    existing_m.runtime = int(cand_item.get("runtime") or 0)
                                if dm_val and editorial_info:
                                    existing_m.decision_metadata = dm_val
                                    existing_m.content_format = editorial_info["content_format"]
                                    existing_m.content_tier = editorial_info["content_tier"]
                            else:
                                # Nunca faz fallback por tmdb_id sem media_type (evita sobrescrever Série com Filme e vice-versa)
                                new_m = MediaModel(
                                    tmdb_id=cid,
                                    media_type=mtype,
                                    title=cand_item.get("title") or "Mídia",
                                    overview=cand_item.get("overview"),
                                    poster_path=cand_item.get("poster_path"),
                                    backdrop_path=cand_item.get("backdrop_path"),
                                    original_language=cand_item.get("original_language"),
                                    genres=[
                                        g if isinstance(g, dict) else {"id": 0, "name": str(g)}
                                        for g in cand_item.get("genres", [])
                                    ] if isinstance(cand_item.get("genres"), list) else [],
                                    directors=cand_item.get("crew", []),
                                    main_cast=cand_item.get("cast", []),
                                    keywords=cand_item.get("keywords_list", []),
                                    runtime=int(cand_item.get("runtime") or 0),
                                    popularity=float(cand_item.get("popularity", 0.0) or 0.0),
                                    vote_average=float(cand_item.get("vote_average", 0.0) or 0.0),
                                    vote_count=int(cand_item.get("vote_count", 0) or 0),
                                    belongs_to_collection=cand_item.get("belongs_to_collection"),
                                    watch_providers_br=cand_item.get("flatrate_providers_br") or cand_item.get("watch_providers_br", []),
                                    embedding=emb,
                                    decision_metadata=dm_val,
                                    content_format=editorial_info["content_format"] if editorial_info else None,
                                    content_tier=editorial_info["content_tier"] if editorial_info else None,
                                )
                                write_db.add(new_m)
                                existing_media_map[key] = new_m

                if decision_results:
                    for idx, dm in decision_results.items():
                        cand_item = enriched_list[idx]
                        cid = cand_item.get("id")
                        mtype = cand_item.get("media_type", "movie")
                        if not cid:
                            continue
                        editorial_info = resolve_editorial_classification(cand_item)
                        row_m = existing_media_map.get((mtype, cid))
                        if row_m is not None:
                            row_m.decision_metadata = dm
                            row_m.content_format = editorial_info["content_format"]
                            row_m.content_tier = editorial_info["content_tier"]
                            if cand_item.get("runtime") and not row_m.runtime:
                                row_m.runtime = int(cand_item.get("runtime") or 0)
                if texts_to_embed or decision_results:
                    await write_db.commit()
                    if texts_to_embed:
                        from app.recommendation.vector_search import invalidate_vector_cache
                        invalidate_vector_cache()
        except Exception as e:
            logger.warning(f"[ENRICH-DB] Falha ao persistir embeddings/decisions em lote (sessao chamadora preservada): {e}")

    return list(enriched)


def build_canonical_candidate_from_details(tmdb_data: Any, media_type: str, tmdb_id: Optional[int] = None) -> Dict[str, Any]:
    """
    Constrói um dicionário canônico de candidato a partir dos detalhes do TMDB,
    alinhando campos entre o pipeline de /feed e /score/ (datas, genre_ids,
    runtime, coleção, sinopse e créditos).
    """
    def _val(obj: Any, attr: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            return obj.get(attr, default)
        return getattr(obj, attr, default)

    cid = tmdb_id or _val(tmdb_data, "id")
    raw_genres = _val(tmdb_data, "genres") or []
    genre_names = []
    genre_ids = list(_val(tmdb_data, "genre_ids") or [])
    for g in raw_genres:
        g_name = g.get("name") if isinstance(g, dict) else getattr(g, "name", None)
        g_id = g.get("id") if isinstance(g, dict) else getattr(g, "id", None)
        genre_names.append(g_name if g_name is not None else g)
        if g_id is not None and g_id not in genre_ids:
            genre_ids.append(g_id)

    raw_keywords = _val(tmdb_data, "keywords") or []
    kw_list = []
    for kw in raw_keywords:
        kw_name = kw.get("name") if isinstance(kw, dict) else getattr(kw, "name", None)
        kw_list.append(kw_name if kw_name is not None else str(kw))

    credits_obj = _val(tmdb_data, "credits")
    credits_dict = None
    cast_names: List[str] = []
    crew_names: List[str] = []
    if credits_obj:
        if isinstance(credits_obj, dict):
            credits_dict = credits_obj
            raw_cast = credits_obj.get("cast") or []
            raw_crew = credits_obj.get("crew") or []
        else:
            credits_dict = credits_obj.dict() if hasattr(credits_obj, "dict") else None
            raw_cast = getattr(credits_obj, "cast", None) or []
            raw_crew = getattr(credits_obj, "crew", None) or []
        for c in raw_cast[:10]:
            cname = c.get("name") if isinstance(c, dict) else getattr(c, "name", None)
            if cname:
                cast_names.append(cname)
        for c in raw_crew:
            job = c.get("job") if isinstance(c, dict) else getattr(c, "job", "")
            cname = c.get("name") if isinstance(c, dict) else getattr(c, "name", None)
            if job in ("Director", "Creator") and cname:
                crew_names.append(cname)

    ep_runtimes = _val(tmdb_data, "episode_run_time") or []
    runtime_val = _val(tmdb_data, "runtime")
    if not runtime_val and isinstance(ep_runtimes, list) and ep_runtimes:
        runtime_val = ep_runtimes[0]

    collection_obj = _val(tmdb_data, "belongs_to_collection")
    if collection_obj is not None and not isinstance(collection_obj, dict) and hasattr(collection_obj, "dict"):
        collection_obj = collection_obj.dict()

    return {
        "id": cid,
        "title": _val(tmdb_data, "title") or _val(tmdb_data, "name") or "Mídia",
        "name": _val(tmdb_data, "name"),
        "media_type": media_type,
        "overview": _val(tmdb_data, "overview") or "",
        "release_date": _val(tmdb_data, "release_date"),
        "first_air_date": _val(tmdb_data, "first_air_date"),
        "genre_ids": genre_ids,
        "genres": genre_names,
        "keywords": raw_keywords,
        "keywords_list": kw_list,
        "credits": credits_dict,
        "cast": cast_names,
        "crew": crew_names,
        "original_language": _val(tmdb_data, "original_language") or "",
        "runtime": int(runtime_val or 0),
        "vote_average": float(_val(tmdb_data, "vote_average", 0.0) or 0.0),
        "vote_count": int(_val(tmdb_data, "vote_count", 0) or 0),
        "popularity": float(_val(tmdb_data, "popularity", 0.0) or 0.0),
        "poster_path": _val(tmdb_data, "poster_path"),
        "backdrop_path": _val(tmdb_data, "backdrop_path"),
        "belongs_to_collection": collection_obj,
    }


def build_candidate_vector(candidate: Dict[str, Any]) -> Dict[str, float]:
    """
    Builds a feature vector from a candidate dict.
    Supports shallow (genre_ids only), enriched, and collaborative candidates.
    """
    vector = {}

    m_type = candidate.get("media_type")
    if m_type:
        vector[f"type_{m_type}"] = WEIGHTS["media_type"]

    # Genres from genre_ids (shallow)
    for g_id in candidate.get("genre_ids", []):
        for canonical_name in normalize_genre_to_canonical(g_id):
            vector[f"genre_{canonical_name}"] = WEIGHTS["genre"]

    # Genres from enriched/collaborative list
    for g in candidate.get("genres", []):
        for canonical_name in normalize_genre_to_canonical(g):
            vector[f"genre_{canonical_name}"] = WEIGHTS["genre"]

    # Fase 2: language feature
    lang = candidate.get("original_language", "")
    if lang and lang != "en":
        vector[f"lang_{lang}"] = WEIGHTS["language"]

    # Fase 1: enriched cast
    for actor in candidate.get("cast", []):
        if actor:
            vector[f"cast_{actor.lower()}"] = WEIGHTS["cast"]

    # Fase 1: enriched crew (directors)
    for crew_member in candidate.get("crew", []):
        if crew_member:
            vector[f"director_{crew_member.lower()}"] = WEIGHTS["director"]

    # Fase 1: keywords
    for kw in candidate.get("keywords_list", []):
        if kw:
            vector[f"keyword_{kw.lower()}"] = WEIGHTS["keyword"]

    return vector


def calculate_item_similarity(cand_a: Dict[str, Any], cand_b: Dict[str, Any]) -> float:
    """
    Calcula a similaridade entre duas obras candidatas para o algoritmo MMR.
    1. Se ambas possuem embedding neural denso (Fase 6), usa similaridade cosseno direta.
    2. Caso contrário, calcula similaridade cosseno sobre os vetores de features esparsas.
    3. Fallback: sobreposição Jaccard de IDs de gêneros.
    """
    emb_a = cand_a.get("embedding")
    emb_b = cand_b.get("embedding")
    if emb_a and emb_b:
        from app.recommendation.embeddings import calculate_cosine_similarity
        return calculate_cosine_similarity(emb_a, emb_b)

    vec_a = cand_a.get("_candidate_vector")
    vec_b = cand_b.get("_candidate_vector")
    if vec_a and vec_b:
        common_keys = set(vec_a.keys()) & set(vec_b.keys())
        if not common_keys:
            return 0.0
        dot = sum(vec_a[k] * vec_b[k] for k in common_keys)
        norm_a = sum(v * v for v in vec_a.values()) ** 0.5
        norm_b = sum(v * v for v in vec_b.values()) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot / (norm_a * norm_b))

    canonical_a = set()
    for gid in cand_a.get("genre_ids", []):
        canonical_a.update(normalize_genre_to_canonical(gid))
    for g in cand_a.get("genres", []):
        canonical_a.update(normalize_genre_to_canonical(g))

    canonical_b = set()
    for gid in cand_b.get("genre_ids", []):
        canonical_b.update(normalize_genre_to_canonical(gid))
    for g in cand_b.get("genres", []):
        canonical_b.update(normalize_genre_to_canonical(g))

    if canonical_a and canonical_b:
        intersection = len(canonical_a & canonical_b)
        union = len(canonical_a | canonical_b)
        return float(intersection / union) if union > 0 else 0.0

    return 0.0


def apply_fast_dpp_reranking(
    candidates: List[Dict[str, Any]],
    top_k: int = 15,
    lambda_param: float = 0.65
) -> List[Dict[str, Any]]:
    """
    Aplica Fast Greedy DPP (Determinantal Point Processes) com decomposição incremental de Cholesky
    (Chen et al. 2018) para selecionar o subconjunto que maximiza simultaneamente a relevância
    e a diversidade volumétrica de subgêneros e estilos (Ideia 12) em tempo de execução < 2ms.

    Kernel L = diag(q) S diag(q), onde:
      q_i = exp(alpha * rel_i) com alpha = 0.5 * lambda / (1 - lambda)
      S_ij = similaridade semântico-estrutural entre obras
      Ganho marginal incremental = d_i^2 = L_ii - ||c_i||^2
    """
    if not candidates:
        return []
    if len(candidates) <= 1 or top_k <= 1:
        return candidates[:top_k]

    n = len(candidates)
    target_k = min(top_k, n)

    eff_lambda = max(0.01, min(0.99, lambda_param))
    alpha = 0.5 * (eff_lambda / (1.0 - eff_lambda))

    q = np.zeros(n, dtype=np.float64)
    for i, c in enumerate(candidates):
        rel = float(c.get("match_score", 50.0)) / 100.0
        q[i] = math.exp(alpha * rel)

    c_matrix = np.zeros((target_k, n), dtype=np.float64)
    d_sq = q ** 2

    sim_cache: Dict[Tuple[int, int], float] = {}
    def get_cand_sim(idx_a: int, idx_b: int) -> float:
        if idx_a == idx_b:
            return 1.0
        pair = (min(idx_a, idx_b), max(idx_a, idx_b))
        if pair not in sim_cache:
            sim = calculate_item_similarity(candidates[pair[0]], candidates[pair[1]])
            sim_cache[pair] = max(0.0, min(1.0, float(sim)))
        return sim_cache[pair]

    selected_indices: List[int] = []
    selected_mask = np.zeros(n, dtype=bool)

    for step in range(target_k):
        masked_d_sq = np.where(selected_mask, -np.inf, d_sq)
        best_idx = int(np.argmax(masked_d_sq))

        if masked_d_sq[best_idx] <= 1e-12:
            rem = [idx for idx in range(n) if not selected_mask[idx]]
            rem.sort(key=lambda idx: candidates[idx].get("match_score", 0), reverse=True)
            for r_idx in rem[:(target_k - step)]:
                selected_indices.append(r_idx)
                selected_mask[r_idx] = True
            break

        selected_indices.append(best_idx)
        selected_mask[best_idx] = True

        if len(selected_indices) >= target_k:
            break

        d_best = math.sqrt(masked_d_sq[best_idx])
        c_matrix[step, best_idx] = d_best

        for i in range(n):
            if not selected_mask[i]:
                s_ij = get_cand_sim(best_idx, i)
                l_ij = q[best_idx] * s_ij * q[i]

                if step > 0:
                    inner_prod = float(np.dot(c_matrix[:step, best_idx], c_matrix[:step, i]))
                else:
                    inner_prod = 0.0

                e_i = (l_ij - inner_prod) / d_best
                c_matrix[step, i] = e_i
                d_sq[i] = max(0.0, d_sq[i] - (e_i ** 2))

    return [candidates[i] for i in selected_indices]


# Alias para retrocompatibilidade com chamadas existentes
apply_mmr_reranking = apply_fast_dpp_reranking


def reciprocal_rank_fusion(
    channel_lists: List[Tuple[str, List[Dict[str, Any]], float]],
    k_constant: int = 60,
    top_n: int = 150
) -> List[Dict[str, Any]]:
    """
    Combina múltiplos canais heterogêneos de recuperação (Canal 1 Semântico ANN,
    Canal 2 TMDB Discover e Canal 3 Colaborativo ALS - Sub-etapa 5.2 + Ideia 9)
    através da fórmula canônica de Reciprocal Rank Fusion:
      RRF(d) = sum_{c in Canais} [ weight_c / (k + rank_c(d)) ]
    """
    scores: Dict[Tuple[str, int], float] = {}
    candidates_by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    channel_tags: Dict[Tuple[str, int], List[str]] = {}

    for channel_name, cand_list, weight in channel_lists:
        for rank, cand in enumerate(cand_list, start=1):
            cid = cand.get("id")
            mtype = cand.get("media_type") or "movie"
            if not cid:
                continue
            key = (mtype, cid)

            rrf_gain = weight / (k_constant + rank)
            scores[key] = scores.get(key, 0.0) + rrf_gain

            if key not in candidates_by_key:
                candidates_by_key[key] = cand
                channel_tags[key] = []
            else:
                existing = candidates_by_key[key]
                if cand.get("collaborative"):
                    existing["collaborative"] = True
                    existing["collaborative_score"] = cand.get("collaborative_score", 0.0)
                if cand.get("semantic"):
                    existing["semantic"] = True
                    existing["semantic_score"] = cand.get("semantic_score", 0.0)
                if cand.get("embedding") and not existing.get("embedding"):
                    existing["embedding"] = cand.get("embedding")

            channel_tags[key].append(channel_name)

    sorted_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    merged: List[Dict[str, Any]] = []

    for k in sorted_keys[:top_n]:
        cand = candidates_by_key[k]
        cand["_rrf_score"] = round(scores[k], 5)
        cand["_channels"] = channel_tags.get(k, [])
        merged.append(cand)

    return merged


def _damped_quality(c: Dict[str, Any]) -> float:
    va = float(c.get("vote_average") or 0.0)
    vc = float(c.get("vote_count") or 0.0)
    return (va * vc + 6.5 * 50.0) / (vc + 50.0)


from app.recommendation.content_tier import (
    _extract_base_franchise_title,
    is_tv_recap_compilation,
    classify_content,
)
from app.recommendation.decision_classifier import (
    evaluate_user_candidate_eligibility,
    compute_mood_alignment_bonus,
)


def _franchise_key(c: Dict[str, Any]) -> Optional[str]:
    col = c.get("belongs_to_collection")
    if isinstance(col, dict) and col.get("id"):
        key = f"col:{col['id']}"
    elif c.get("collection_tmdb_id"):
        key = f"col:{c['collection_tmdb_id']}"
    else:
        key = None
    kws = " ".join(
        (str(k.get("name", "")) if isinstance(k, dict) else str(k)).lower()
        for k in (c.get("keywords_list") or c.get("keywords") or [])
    )
    if "marvel cinematic universe" in kws or "mcu" in kws.split():
        return "universe:mcu"
    if key:
        return key
    title = str(c.get("title") or c.get("name") or "").strip()
    if not title:
        return None
    base = _extract_base_franchise_title(title)
    return f"title:{base}" if base else None


def _cap_per_franchise(items: List[Dict[str, Any]], limit: int, max_per: int = 2) -> List[Dict[str, Any]]:
    """Maximo `max_per` (2) obras por franquia/universo ou mesmo diretor principal, preservando a ordem."""
    counts: Dict[str, int] = {}
    dir_counts: Dict[str, int] = {}
    out: List[Dict[str, Any]] = []
    for c in items:
        fk = _franchise_key(c)
        if fk and counts.get(fk, 0) >= max_per:
            continue
        crew_list = c.get("crew") or []
        first_dir = ""
        if crew_list:
            d0 = crew_list[0]
            first_dir = (d0.get("name", "") if isinstance(d0, dict) else str(d0)).strip().lower()
        if first_dir and dir_counts.get(first_dir, 0) >= max_per:
            continue
        if fk:
            counts[fk] = counts.get(fk, 0) + 1
        if first_dir:
            dir_counts[first_dir] = dir_counts.get(first_dir, 0) + 1
        out.append(c)
        if len(out) >= limit:
            break
    return out


def _apply_quality_floor(pool: List[Dict[str, Any]], min_needed: int, mtype: str) -> List[Dict[str, Any]]:
    """Piso: nota >= 6.5 e >=100 votos (>=50 series). Relaxa se sobrar pouco."""
    min_votes = 100 if mtype == "movie" else 50
    ok = [c for c in pool if float(c.get("vote_average") or 0) >= 6.5 and int(c.get("vote_count") or 0) >= min_votes]
    if len(ok) >= min_needed:
        return ok
    relaxed = [c for c in pool if float(c.get("vote_average") or 0) >= 6.0 and int(c.get("vote_count") or 0) >= 30]
    return relaxed if len(relaxed) >= min_needed else (relaxed or pool)


# Pisos mínimos do range de compatibilidade [MIN% - 100%]
MIN_COMPATIBILITY_SCORE = 60.0
MIN_UPCOMING_COMPATIBILITY_SCORE = 55.0


def _pick_discovery(
    rest: List[Dict[str, Any]],
    user_vector: Dict[str, float],
    n: int,
    min_score: float = MIN_COMPATIBILITY_SCORE,
) -> List[Dict[str, Any]]:
    """Descoberta adjacente dentro do range de compatibilidade [min_score, 100%]."""
    if n <= 0 or not rest:
        return []
    top_genres = {k for k, _ in sorted(((k, v) for k, v in user_vector.items() if k.startswith("genre_")), key=lambda x: -x[1])[:4]}
    top_langs = {k for k, _ in sorted(((k, v) for k, v in user_vector.items() if k.startswith("lang_")), key=lambda x: -x[1])[:2]}

    def novelty(c: Dict[str, Any]) -> float:
        genres = set()
        for g in list(c.get("genre_ids", [])) + list(c.get("genres", [])):
            for canon in normalize_genre_to_canonical(g):
                genres.add(f"genre_{canon}")
        n_new = len(genres - top_genres)
        lang_new = 1 if f"lang_{c.get('original_language', '')}" not in top_langs else 0
        return n_new + 1.5 * lang_new

    in_range = [
        c for c in rest
        if float(c.get("match_score") or 0.0) >= min_score and novelty(c) > 0
    ]
    ranked = sorted(
        in_range,
        key=lambda c: float(c.get("match_score") or 0.0) * 0.65 + _damped_quality(c) * 3.5,
        reverse=True,
    )
    return ranked[:n]



async def get_personalized_recommendations(
    db: AsyncSession,
    user_id: str,
    top_k: int = 50,
    persona_id: Optional[str] = None,
    impressions_map: Optional[Dict[str, int]] = None,
    shared_context: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    ctx = shared_context if shared_context is not None else {}

    # Get user profile (reaproveita entre Explore e Personas no mesmo recálculo)
    if "user" in ctx and str(getattr(ctx["user"], "id", "")) == str(user_id):
        user = ctx["user"]
    else:
        user_result = await db.execute(select(User).where(User.id == user_id))
        user = user_result.scalars().first()
        ctx["user"] = user

    if not user or not user.feature_vector:
        return []  # Cold start

    user_vector = user.feature_vector
    user_embedding = user.embedding
    user_taste_clusters = user.taste_clusters or []

    discover_by_persona = ctx.setdefault("discover_by_persona", {})

    # Extrai `expansion_seeds` de outliers positivos do HDBSCAN para o carrossel Explorar
    user_expansion_seeds: List[Dict[str, Any]] = []
    for p_c in user_taste_clusters:
        if isinstance(p_c, dict) and p_c.get("expansion_seeds"):
            user_expansion_seeds.extend(p_c["expansion_seeds"])

    # V2: Se uma Persona específica foi selecionada, direciona os vetores para o polo do cluster
    if persona_id and user_taste_clusters:
        target_persona = next((p for p in user_taste_clusters if str(p.get("id")) == str(persona_id)), None)
        if target_persona:
            user_vector = target_persona.get("feature_vector") or user_vector
            user_embedding = target_persona.get("centroid_embedding") or user_embedding
        pid_key = str(persona_id)
        if pid_key in discover_by_persona:
            discover_candidates = list(discover_by_persona[pid_key])
        else:
            discover_candidates = await fetch_discover_candidates(user_vector, db=db, user_id=user_id, persona_id=pid_key)
            discover_by_persona[pid_key] = discover_candidates
    elif user_taste_clusters and len(user_taste_clusters) > 1:
        # Pescaria Multi-Persona para o Carrossel Geral: busca candidatos para o perfil geral + cada faceta
        gen_kwargs = {"db": db, "user_id": user_id}
        if user_expansion_seeds:
            gen_kwargs["expansion_seeds"] = user_expansion_seeds
        tasks = [fetch_discover_candidates(user_vector, **gen_kwargs)]
        persona_ids_order = []
        for p in user_taste_clusters:
            pid_key = str(p.get("id"))
            persona_ids_order.append(pid_key)
            tasks.append(
                fetch_discover_candidates(p.get("feature_vector") or user_vector, db=db, user_id=user_id, persona_id=p.get("id"))
            )
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Armazena resultados por persona para reuso em get_persona_recommendations (evita repetir discover)
        for pid_key, batch in zip(persona_ids_order, results[1:]):
            if isinstance(batch, list):
                discover_by_persona[pid_key] = batch

        # Intercala em round-robin separadamente por formato (movie e tv) para nenhuma faceta dominar o topo
        def _round_robin_by_type(batches: List[Any], mtype: str) -> List[Dict[str, Any]]:
            lists = [
                [c for c in res if c.get("media_type", "movie") == mtype]
                for res in batches if isinstance(res, list)
            ]
            merged: List[Dict[str, Any]] = []
            seen_ids: Set[int] = set()
            max_len = max((len(lst) for lst in lists), default=0)
            for idx in range(max_len):
                for lst in lists:
                    if idx < len(lst):
                        c = lst[idx]
                        cid = c.get("id")
                        if cid and cid not in seen_ids:
                            seen_ids.add(cid)
                            merged.append(c)
            return merged

        discover_candidates = _round_robin_by_type(results, "movie") + _round_robin_by_type(results, "tv")
    else:
        gen_kwargs = {"db": db, "user_id": user_id}
        if user_expansion_seeds:
            gen_kwargs["expansion_seeds"] = user_expansion_seeds
        discover_candidates = await fetch_discover_candidates(user_vector, **gen_kwargs)

    # 2. Filter out already watched/watchlisted items and dismissed items usando chave canônica (media_type, tmdb_id)
    from app.tracking.services import get_user_list
    from app.recommendation.service import (
        get_hidden_media_keys,
        get_user_dismissed_records,
        build_enriched_dismissed_snapshots,
        DismissPenaltyContext,
    )
    if "user_list_data" in ctx:
        (
            base_seen_media_keys,
            seen_series_titles,
            dismissed_snapshots,
            user_item_snapshots,
            penalty_ctx,
        ) = ctx["user_list_data"]
        seen_media_keys = set(base_seen_media_keys)
    else:
        user_list = await get_user_list(db, user_id)
        seen_media_keys = {(item.media.media_type, item.media.tmdb_id) for item in user_list if item.media}
        seen_series_titles = {
            _extract_base_franchise_title(getattr(item.media, "title", None))
            for item in user_list
            if item.media and getattr(item.media, "media_type", "") == "tv" and getattr(item.media, "title", None)
        }
        seen_series_titles.discard("")
        dismissed_keys = await get_hidden_media_keys(db, user_id)
        dismissed_records = await get_user_dismissed_records(db, user_id)
        dismissed_snapshots = await build_enriched_dismissed_snapshots(db, dismissed_records, user_id=user_id)
        seen_media_keys = seen_media_keys.union(dismissed_keys)

        # Cria snapshots imutáveis em memória para isolar do ciclo de vida da sessão SQLAlchemy
        user_item_snapshots = []
        for it in user_list:
            try:
                m = getattr(it, "media", None)
                ep_list = getattr(it, "episodes", []) or []
                ep_rewatches = sum((getattr(ep, "rewatch_count", 0) or 0) for ep in ep_list)
                user_item_snapshots.append({
                    "title": getattr(m, "title", None) if m else None,
                    "media_type": getattr(m, "media_type", "movie") if m else "movie",
                    "embedding": getattr(m, "embedding", None) if m else None,
                    "content_format": getattr(m, "content_format", None) if m else None,
                    "content_tier": getattr(m, "content_tier", None) if m else None,
                    "decision_metadata": getattr(m, "decision_metadata", None) if m else None,
                    "runtime": getattr(m, "runtime", 0) if m else 0,
                    "genres": getattr(m, "genres", []) if m else [],
                    "media_obj": m,
                    "rating": getattr(it, "rating", None),
                    "status": getattr(it, "status", None),
                    "is_favorite": getattr(it, "is_favorite", False),
                    "rewatch_count": getattr(it, "rewatch_count", 0) or 0,
                    "ep_rewatches": ep_rewatches,
                })
            except Exception:
                pass

        penalty_ctx = DismissPenaltyContext(dismissed_snapshots, user_items=user_item_snapshots) if dismissed_snapshots else None
        ctx["user_list_data"] = (
            set(seen_media_keys),
            seen_series_titles,
            dismissed_snapshots,
            user_item_snapshots,
            penalty_ctx,
        )

    filtered_discover_movies = [
        c for c in discover_candidates
        if c.get("media_type", "movie") == "movie" and ("movie", c.get("id")) not in seen_media_keys
    ]
    filtered_discover_tv = [
        c for c in discover_candidates
        if c.get("media_type") == "tv" and ("tv", c.get("id")) not in seen_media_keys
    ]

    # === CANAIS INDEPENDENTES POR SESSÃO: FILMES (movie) vs SÉRIES (tv) ===
    from app.recommendation.vector_search import search_semantic_candidates
    from app.recommendation.collaborative import fetch_collaborative_candidates, get_collaborative_rrf_weight

    async def _safe_semantic(mtype: str) -> List[Dict[str, Any]]:
        try:
            if not persona_id and user_taste_clusters and len(user_taste_clusters) > 1:
                sem_tasks = [
                    search_semantic_candidates(
                        db=db,
                        query_embedding=user_embedding,
                        excluded_keys=seen_media_keys,
                        limit=45,
                        media_type_filter=mtype,
                    )
                ]
                for p in user_taste_clusters:
                    p_emb = p.get("centroid_embedding")
                    if p_emb:
                        sem_tasks.append(
                            search_semantic_candidates(
                                db=db,
                                query_embedding=p_emb,
                                excluded_keys=seen_media_keys,
                                limit=35,
                                media_type_filter=mtype,
                            )
                        )
                sem_batches = await asyncio.gather(*sem_tasks, return_exceptions=True)
                merged_sem: List[Dict[str, Any]] = []
                seen_sem_ids: Set[int] = set()
                valid_lists = [b for b in sem_batches if isinstance(b, list)]
                max_len = max((len(lst) for lst in valid_lists), default=0)
                for idx in range(max_len):
                    for lst in valid_lists:
                        if idx < len(lst):
                            cand = lst[idx]
                            cid = cand.get("id")
                            if cid and cid not in seen_sem_ids:
                                seen_sem_ids.add(cid)
                                merged_sem.append(cand)
                return merged_sem[:120]

            return await search_semantic_candidates(
                db=db,
                query_embedding=user_embedding,
                excluded_keys=seen_media_keys,
                limit=60,
                media_type_filter=mtype,
            )
        except Exception as e:
            logger.warning(f"Erro no Canal Semântico ANN ({mtype}): {e}")
            return []

    async def _safe_collab(mtype: str) -> List[Dict[str, Any]]:
        try:
            return await fetch_collaborative_candidates(
                db=db,
                target_user_id=user_id,
                seen_media_keys=seen_media_keys,
                limit=45,
                media_type_filter=mtype,
            )
        except Exception as e:
            logger.warning(f"Erro no Canal Colaborativo ALS ({mtype}): {e}")
            return []

    semantic_movies, semantic_tv, collab_movies, collab_tv = await asyncio.gather(
        _safe_semantic("movie"),
        _safe_semantic("tv"),
        _safe_collab("movie"),
        _safe_collab("tv"),
    )

    collab_weight = get_collaborative_rrf_weight()

    # Fusão RRF independente para Filmes e para Séries (zero competição entre formatos)
    movie_channels = []
    if semantic_movies:
        movie_channels.append(("semantic", semantic_movies, 1.0))
    if filtered_discover_movies:
        movie_channels.append(("discover", filtered_discover_movies, 1.0))
    if collab_movies:
        movie_channels.append(("collaborative", collab_movies, collab_weight))

    tv_channels = []
    if semantic_tv:
        tv_channels.append(("semantic", semantic_tv, 1.0))
    if filtered_discover_tv:
        tv_channels.append(("discover", filtered_discover_tv, 1.0))
    if collab_tv:
        tv_channels.append(("collaborative", collab_tv, collab_weight))

    movie_candidates = reciprocal_rank_fusion(movie_channels, k_constant=60, top_n=110) if movie_channels else []
    tv_candidates = reciprocal_rank_fusion(tv_channels, k_constant=60, top_n=110) if tv_channels else []
    all_candidates = movie_candidates + tv_candidates

    if not all_candidates:
        return []

    # 3. Enriquece apenas candidatos rasos que não possuem metadados completos (incluindo gêneros)
    # IMPORTANTE: passa APENAS seen_media_keys (o que o usuário realmente viu/dispensou),
    # NUNCA seen_candidate_keys, para não enganar o Collection Gate com filmes no pool!
    to_enrich = [
        c for c in all_candidates
        if not (c.get("cast") and c.get("keywords_list") and (c.get("genres") or c.get("genre_ids")))
        or not c.get("vote_count")
    ]
    already_enriched = [
        c for c in all_candidates
        if (c.get("cast") and c.get("keywords_list") and (c.get("genres") or c.get("genre_ids")))
        and c.get("vote_count")
    ]

    enriched_discover = await enrich_candidates_with_details(
        to_enrich,
        user_vector=user_vector,
        db=db,
        seen_keys=seen_media_keys
    ) if to_enrich else []

    # Garante que nenhum redirecionamento de franquia traga uma obra já vista e desduplica por (media_type, id)
    total_candidates = []
    seen_after_enrich = set()
    for c in (already_enriched + list(enriched_discover)):
        ck = (c.get("media_type", "movie"), c.get("id"))
        if ck[1] and ck not in seen_media_keys and ck not in seen_after_enrich:
            seen_after_enrich.add(ck)
            total_candidates.append(c)

    # Filtro pós-pool de coleção para candidatos já enriquecidos (evita Pets 2 sem Pets 1 ou Despicable Me 4 sem 2)
    already_enriched_keys = {(c.get("media_type", "movie"), c.get("id")) for c in already_enriched if c.get("id")}
    if already_enriched_keys:
        from app.details.services import fetch_collection_details
        _col_cache: Dict[int, Any] = {}
        gated_candidates = []
        for c in total_candidates:
            ck = (c.get("media_type", "movie"), c.get("id"))
            if (
                ck[0] == "movie"
                and ck in already_enriched_keys
                and not c.get("_collection_redirect")
            ):
                col = c.get("belongs_to_collection")
                col_id = (
                    (col.get("id") if isinstance(col, dict) else getattr(col, "id", None))
                    if col
                    else c.get("collection_tmdb_id")
                )
                # Fallback: se veio do índice vetorial sem coleção, mas tem keyword "sequel", consulta TMDB
                if not col_id:
                    kws_lower = {
                        (k.get("name") if isinstance(k, dict) else str(k)).strip().lower()
                        for k in (c.get("keywords_list") or [])
                    }
                    if "sequel" in kws_lower:
                        try:
                            seq_details = await fetch_movie_details(int(c["id"]))
                            seq_col = getattr(seq_details, "belongs_to_collection", None)
                            if seq_col:
                                col_id = seq_col.get("id") if isinstance(seq_col, dict) else getattr(seq_col, "id", None)
                                c["belongs_to_collection"] = (
                                    seq_col if isinstance(seq_col, dict) else {"id": col_id, "name": getattr(seq_col, "name", "")}
                                )
                        except Exception:
                            pass
                if col_id:
                    try:
                        col_id_int = int(col_id)
                        if col_id_int not in _col_cache:
                            _col_cache[col_id_int] = await fetch_collection_details(col_id_int)
                        prior_id = _find_first_unseen_prior_in_collection(
                            _col_cache[col_id_int],
                            current_tmdb_id=int(c["id"]),
                            user_seen_keys=seen_media_keys,
                        )
                        if prior_id is not None:
                            continue  # Descarta sequência fora de ordem
                    except Exception:
                        pass
            gated_candidates.append(c)
        total_candidates = gated_candidates

    # Fase 6: Busca embeddings locais pré-calculados para os candidatos usando chave composta
    candidate_tmdb_ids = [c["id"] for c in total_candidates if "id" in c]
    if candidate_tmdb_ids:
        try:
            from app.media.models import Media as MediaModel
            media_records = await db.execute(
                select(MediaModel.media_type, MediaModel.tmdb_id, MediaModel.embedding,
                       MediaModel.vote_average, MediaModel.vote_count, MediaModel.release_date,
                       MediaModel.keywords, MediaModel.decision_metadata, MediaModel.runtime).where(
                    MediaModel.tmdb_id.in_(candidate_tmdb_ids)
                )
            )
            _rows = media_records.all()
            emb_map = {(row[0], row[1]): row[2] for row in _rows if row[2]}
            _meta = {(row[0], row[1]): row for row in _rows}
            for c in total_candidates:
                _r = _meta.get((c.get("media_type", "movie"), c.get("id")))
                if _r is not None:
                    if not c.get("vote_average") and _r[3]:
                        c["vote_average"] = float(_r[3])
                    if not c.get("vote_count") and _r[4]:
                        c["vote_count"] = int(_r[4])
                    if not c.get("release_date") and not c.get("first_air_date") and _r[5]:
                        c["release_date"] = str(_r[5])
                    if not c.get("keywords_list") and _r[6]:
                        c["keywords_list"] = _r[6]
                    if not c.get("decision_metadata") and _r[7]:
                        c["decision_metadata"] = _r[7]
                    if not c.get("runtime") and _r[8]:
                        c["runtime"] = int(_r[8])
            for c in total_candidates:
                m_key = (c.get("media_type", "movie"), c.get("id"))
                if m_key in emb_map and not c.get("embedding"):
                    c["embedding"] = emb_map[m_key]
        except Exception:
            pass

    # Filtra obras ainda não lançadas (que pertencem apenas à vitrine de Lançamentos Futuros)
    # e aplica Camada 1: Filtro Preventivo de Filmes de Recap/Compilação de Séries de TV
    from datetime import datetime, timezone
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    released_candidates = []
    for c in total_candidates:
        r_date = str(c.get("release_date") or c.get("first_air_date") or "").strip()
        vc = int(c.get("vote_count") or 0)
        if r_date and len(r_date) >= 10 and r_date[:10] > today_str:
            continue
        if vc <= 0 and (not r_date or r_date[:4] >= today_str[:4]):
            continue
        should_allow, decision_delta, decision_badge = evaluate_user_candidate_eligibility(
            c,
            user_items=user_item_snapshots,
            seen_series_titles=seen_series_titles,
            dismissed_records=dismissed_snapshots,
        )
        if not should_allow:
            continue
        c["_decision_delta"] = decision_delta
        c["_decision_badge"] = decision_badge
        released_candidates.append(c)
    total_candidates = released_candidates

    # 4. Score & Re-rank usando a Equação Canônica Única (OmniMatch v3 - Ideia 5)
    if user_embedding is None:
        user_embedding = user.embedding

    active_personas = user_taste_clusters if (not persona_id and user_taste_clusters and len(user_taste_clusters) > 1) else None
    target_persona = next((p for p in user_taste_clusters if str(p.get("id")) == str(persona_id)), None) if persona_id else None

    from app.recommendation.ranker import LightGBMRanker
    lgbm_ranker = LightGBMRanker()

    scored_candidates = []
    for c in total_candidates:
        candidate_vector = build_candidate_vector(c)
        c["_candidate_vector"] = candidate_vector
        cand_emb = c.get("embedding")

        omni = compute_omnimatch_score(
            user_vector=user_vector,
            candidate_vector=candidate_vector,
            user_embedding=user_embedding,
            candidate_embedding=cand_emb,
            target_persona=target_persona,
            active_personas=active_personas,
            vote_average=float(c.get("vote_average") or 0.0),
            vote_count=int(c.get("vote_count") or 0),
            user_item_count=len(user_item_snapshots),
            candidate=c,
            user_items=user_item_snapshots,
        )

        final_score = omni["match_score"]
        top_tags = omni["match_tags"]

        # LGBMRanker Leak-Free re-ranking e calibração para o feed geral de explore (Sub-etapa 6.2 + Ideia 10)
        if not persona_id and lgbm_ranker.is_ready():
            try:
                final_score = lgbm_ranker.predict_score(
                    user=user,
                    candidate=c,
                    cand_emb=cand_emb,
                    base_omnimatch=final_score,
                    user_items=user_item_snapshots,
                    active_personas=active_personas,
                )
            except Exception:
                pass

        if c.get("collaborative") and "✨ Descoberta Colaborativa" not in top_tags:
            top_tags.append("✨ Descoberta Colaborativa")
        elif c.get("semantic") and c.get("semantic_score", 0) >= 70.0 and "✨ Afinidade Semântica" not in top_tags:
            top_tags.append("✨ Afinidade Semântica")

        # Aplica penalidade contextual inteligente (Camada 2: Tier-Aware + Escudo de Recap/Favoritos + Franquia vs Gênero)
        if penalty_ctx is not None:
            penalty = penalty_ctx.score_penalty(cand_emb, candidate=c)
            if penalty > 0:
                final_score = max(0.0, round(final_score - penalty, 1))

        # Aplica delta editorial (Curtas/Recaps) e bônus de assinatura de Mood via OpenRouter Decisions
        decision_delta = float(c.get("_decision_delta") or 0.0)
        mood_bonus = compute_mood_alignment_bonus(c, user_items=user_item_snapshots)
        if decision_delta or mood_bonus:
            final_score = max(0.0, min(98.5, round(final_score + decision_delta + mood_bonus, 1)))
        decision_badge = c.get("_decision_badge")
        if decision_badge and decision_badge not in top_tags:
            if len(top_tags) >= 3:
                top_tags = [top_tags[0], decision_badge, top_tags[1]]
            else:
                top_tags.append(decision_badge)

        # Exposição de provedores de streaming BR (Sub-etapa 4.3 + Ideia 11)
        br_providers = c.get("flatrate_providers_br") or c.get("watch_providers_br", [])
        c["flatrate_providers_br"] = br_providers
        c["watch_providers_br"] = br_providers

        c["match_score"] = final_score
        c["match_tags"] = top_tags
        c["_best_persona_id"] = omni.get("best_persona_id")
        c["is_preliminary"] = omni.get("is_preliminary", False)

        scored_candidates.append(c)

    # 5. Aplica Reranking Garantindo Divisão 50/50 Exata
    target_each = top_k // 2
    
    def select_diverse(pool: List[Dict[str, Any]], target: int) -> List[Dict[str, Any]]:
        if not active_personas:
            return apply_mmr_reranking(pool, lambda_param=0.72, top_k=target)

        # Prioridade #1 (First-Pick): garante os maiores % de compatibilidade absolutos no topo do Explore
        sorted_by_score = sorted(pool, key=lambda x: x.get("match_score", 0), reverse=True)
        top_champions = _cap_per_franchise(sorted_by_score, min(6, max(2, target // 3)), max_per=2)
        selected = list(top_champions)
        selected_ids = {c["id"] for c in selected}

        num_personas = len(active_personas)
        quota = max(3, (target - len(selected)) // num_personas + 1)
        by_persona = {p.get("id", "general"): [] for p in active_personas}
        by_persona["general"] = []
        for c in pool:
            if c["id"] not in selected_ids:
                by_persona[c.get("_best_persona_id", "general")].append(c)

        for p in active_personas:
            p_pool = by_persona.get(p.get("id"), [])
            if p_pool:
                for item in apply_mmr_reranking(p_pool, lambda_param=0.72, top_k=quota):
                    if item["id"] not in selected_ids:
                        selected.append(item)
                        selected_ids.add(item["id"])

        if len(selected) < target:
            rem = [c for c in pool if c["id"] not in selected_ids]
            rem.sort(key=lambda x: x.get("match_score", 0), reverse=True)
            for item in rem[:(target - len(selected))]:
                selected.append(item)
                selected_ids.add(item["id"])
        return selected

    raw_movies = [c for c in scored_candidates if c.get("media_type") == "movie"]
    raw_tv = [c for c in scored_candidates if c.get("media_type") == "tv"]

    # 4.5. Segundo Estágio: Cross-Encoder Neural Reranking em paralelo (Filmes e Séries)
    # Promove pontes narrativas fora do gênero dominante e rebaixa falsos positivos superficiais
    if not persona_id and settings.RERANK_ENABLED:
        from app.recommendation.reranker import apply_neural_rerank, build_explore_rerank_query
        explore_rerank_query = build_explore_rerank_query(
            user_vector=user_vector,
            user_items=user_item_snapshots,
            active_personas=active_personas,
        )
        await asyncio.gather(
            apply_neural_rerank(raw_movies, query=explore_rerank_query, user_vector=user_vector),
            apply_neural_rerank(raw_tv, query=explore_rerank_query, user_vector=user_vector),
        )

    def _interleave_editorial_slots(
        affinity: List[Dict[str, Any]],
        discovery: List[Dict[str, Any]],
        surprise: List[Dict[str, Any]],
        target: int,
    ) -> List[Dict[str, Any]]:
        """
        Preserva o pódio (#1-#3) de afinidade e intercala descobertas/pontes narrativas e
        surpresas logo na 1ª dobra (#4, #8, #12, ...) sem reordenar tudo por match_score.
        """
        if target <= 0:
            return []
        aff_q = list(affinity)
        disc_q = list(discovery)
        surp_q = list(surprise)

        out: List[Dict[str, Any]] = []
        # Slots #1-#3 (Hero + Pódio): maiores campeões de afinidade (ordem DPP / Persona)
        for _ in range(3):
            if aff_q and len(out) < target:
                out.append(aff_q.pop(0))

        # A partir do slot #4: intercala 1 Descoberta/Surpresa a cada 3 itens de Afinidade
        disc_turn = True
        while len(out) < target and (aff_q or disc_q or surp_q):
            picked_special = False
            if disc_turn and disc_q:
                out.append(disc_q.pop(0))
                picked_special = True
            elif not disc_turn and surp_q:
                out.append(surp_q.pop(0))
                picked_special = True
            elif disc_q:
                out.append(disc_q.pop(0))
                picked_special = True
            elif surp_q:
                out.append(surp_q.pop(0))
                picked_special = True
            disc_turn = not disc_turn

            for _ in range(3):
                if aff_q and len(out) < target:
                    out.append(aff_q.pop(0))
            if not picked_special and not aff_q:
                break

        return out[:target]

    def select_mixed(
        pool: List[Dict[str, Any]],
        target: int,
        min_score: float = MIN_COMPATIBILITY_SCORE,
    ) -> List[Dict[str, Any]]:
        """Mix ~70% afinidade / ~20% descoberta adjacente / ~10% surpresa com slots intercalados."""
        if not pool:
            return []
        in_range_pool = [c for c in pool if float(c.get("match_score") or 0.0) >= min_score]
        working_pool = in_range_pool if len(in_range_pool) >= target else pool

        # Contextual Bandit Beta-Binomial por funil (mantém ~70/20/10 no prior e adapta conforme cliques/dismisses)
        from app.recommendation.bandit import sample_explore_quotas
        from datetime import datetime, timezone
        _bandit_raw = impressions_map.get("_bandit_arms") if isinstance(impressions_map, dict) else None
        _day_seed = f"{user_id}:{datetime.now(timezone.utc).timetuple().tm_yday}"
        w_aff, w_disc, _w_surp = sample_explore_quotas(_bandit_raw, seed=_day_seed)

        n_aff = max(1, int(round(target * w_aff)))
        n_disc = max(0, int(round(target * w_disc)))
        aff = _cap_per_franchise(select_diverse(working_pool, n_aff * 2), n_aff)
        chosen_ids = {c["id"] for c in aff}
        rest = [c for c in working_pool if c["id"] not in chosen_ids]

        # Prioriza pontes narrativas promovidas pelo Rerank dentro dos slots de descoberta
        rerank_bridges = [
            c for c in rest
            if float(c.get("match_score") or 0.0) >= min_score
            and "🎯 Ponte Narrativa" in (c.get("match_tags") or [])
        ]
        rerank_bridges.sort(key=lambda c: float(c.get("match_score") or 0.0), reverse=True)
        disc_picked = list(rerank_bridges[:n_disc])
        disc_ids = {c["id"] for c in disc_picked}
        if len(disc_picked) < n_disc:
            rem_for_disc = [c for c in rest if c["id"] not in disc_ids]
            disc_picked.extend(_pick_discovery(rem_for_disc, user_vector, n_disc - len(disc_picked), min_score=min_score))

        chosen_ids |= {c["id"] for c in disc_picked}
        # surpresa: alta qualidade combinada com compatibilidade dentro do range [min_score, 100%]
        rest_in_range = [
            c for c in working_pool
            if c["id"] not in chosen_ids and float(c.get("match_score") or 0.0) >= min_score
        ]
        surprise = sorted(
            rest_in_range,
            key=lambda c: float(c.get("match_score") or 0.0) * 0.55 + _damped_quality(c) * 4.5,
            reverse=True,
        )[: max(0, target - len(aff) - len(disc_picked))]

        interleaved = _interleave_editorial_slots(aff, disc_picked, surprise, target)
        return _cap_per_franchise(interleaved, target)

    resting_map = (impressions_map or {}).get("_resting") if isinstance(impressions_map, dict) else None
    resting_keys: Set[str] = (
        {str(k) for k, v in resting_map.items() if isinstance(v, (int, float)) and v > 0}
        if (not persona_id and isinstance(resting_map, dict))
        else set()
    )

    def _finalize_media_section(
        raw_pool: List[Dict[str, Any]],
        target: int,
        mtype: str,
        min_score: float = MIN_COMPATIBILITY_SCORE,
    ) -> List[Dict[str, Any]]:
        """
        Seleciona, limita franquias e garante que toda sugestão fique no range [min_score, 100%],
        preservando a ordem dos slots intercalados / DPP (pódio de afinidade em #1-#3 e
        descobertas/pontes narrativas intercaladas a partir de #4).
        Obras em descanso temporário (`_resting`) são omitidas neste ciclo quando há substitutas
        suficientes no pool ativo, retornando naturalmente ao topo após o cooldown.
        """
        if target <= 0 or not raw_pool:
            return []

        if resting_keys:
            active_pool = [c for c in raw_pool if f"{c.get('media_type', mtype)}:{c.get('id')}" not in resting_keys]
            resting_pool = [c for c in raw_pool if f"{c.get('media_type', mtype)}:{c.get('id')}" in resting_keys]
        else:
            active_pool = raw_pool
            resting_pool = []

        selection_pool = active_pool if active_pool else raw_pool

        in_range_raw = [c for c in selection_pool if float(c.get("match_score") or 0.0) >= min_score]
        base_pool = in_range_raw if len(in_range_raw) >= target else selection_pool

        filtered_pool = _apply_quality_floor(base_pool, target, mtype)
        if persona_id:
            picked = _cap_per_franchise(select_diverse(filtered_pool, target * 2), target)
        else:
            picked = select_mixed(filtered_pool, target, min_score=min_score)

        # Remove qualquer candidato abaixo de min_score se houver substitutos dentro do range [min_score, 100%]
        # Preserva a ordem dos slots intercalados / DPP (não reordena tudo por match_score!)
        picked_in_range = [c for c in picked if float(c.get("match_score") or 0.0) >= min_score]
        if len(in_range_raw) >= target:
            picked = picked_in_range

        picked = _cap_per_franchise(picked, target)

        # Backfill 1: substitui/completa prioritariamente com candidatos ativos dentro do range [min_score, 100%]
        if len(picked) < target:
            have_ids = {c.get("id") for c in picked}
            left_in_range = [
                c for c in selection_pool
                if c.get("id") not in have_ids
                and float(c.get("match_score") or 0.0) >= min_score
                and float(c.get("vote_average") or 0) >= 6.0
                and int(c.get("vote_count") or 0) >= 30
            ]
            left_in_range.sort(key=lambda x: x.get("match_score", 0), reverse=True)
            picked = _cap_per_franchise(picked + left_in_range, target)

        # Backfill 2: qualquer candidato ativo restante dentro do range [min_score, 100%]
        if len(picked) < target:
            have_ids = {c.get("id") for c in picked}
            left_range_any = [
                c for c in selection_pool
                if c.get("id") not in have_ids
                and float(c.get("match_score") or 0.0) >= min_score
            ]
            left_range_any.sort(key=lambda x: x.get("match_score", 0), reverse=True)
            picked = _cap_per_franchise(picked + left_range_any, target, max_per=3)

        # Backfill 3: se ainda faltarem vagas após descansar itens, traz de volta do pool em descanso
        if len(picked) < target and resting_pool:
            have_ids = {c.get("id") for c in picked}
            left_resting = [c for c in resting_pool if c.get("id") not in have_ids]
            left_resting.sort(key=lambda x: x.get("match_score", 0), reverse=True)
            picked = _cap_per_franchise(picked + left_resting, target, max_per=3)

        # Fallback final graduado apenas se todo o pool do TMDB tiver menos de `target` obras >= min_score
        if len(picked) < target:
            have_ids = {c.get("id") for c in picked}
            left_any = [c for c in raw_pool if c.get("id") not in have_ids]
            left_any.sort(key=lambda x: x.get("match_score", 0), reverse=True)
            picked.extend(left_any[: target - len(picked)])

        return picked[:target]

    target_movies = top_k // 2
    target_tv = top_k - target_movies

    selected_movies = _finalize_media_section(raw_movies, target_movies, "movie")
    selected_tv = _finalize_media_section(raw_tv, target_tv, "tv")

    # Intercala Filmes e Séries em round-robin preservando a ordem de slots/DPP de cada formato
    first_list, second_list = (selected_movies, selected_tv)
    if selected_tv and (
        not selected_movies
        or float(selected_tv[0].get("match_score") or 0.0) > float(selected_movies[0].get("match_score") or 0.0)
    ):
        first_list, second_list = (selected_tv, selected_movies)

    diverse_recommendations: List[Dict[str, Any]] = []
    max_len = max(len(first_list), len(second_list))
    for i in range(max_len):
        if i < len(first_list):
            diverse_recommendations.append(first_list[i])
        if i < len(second_list):
            diverse_recommendations.append(second_list[i])

    # Limpa dados internos temporários antes de retornar (O(1) por chave, eliminando embeddings vazados)
    for item in diverse_recommendations:
        item.pop("embedding", None)
        item.pop("_candidate_vector", None)
        item.pop("candidate_vector", None)
        item.pop("_best_persona_id", None)
        item.pop("_ml_score", None)
        item.pop("_rrf_score", None)
        item.pop("_rerank_score", None)
        item.pop("_rerank_delta", None)
        item.pop("decision_metadata", None)
        item.pop("_decision_delta", None)
        item.pop("_decision_badge", None)
        item.pop("_channels", None)
        item.pop("cast", None)
        item.pop("crew", None)
        item.pop("softcore", None)
        item.pop("adult", None)

    return diverse_recommendations


async def get_persona_recommendations(
    db: AsyncSession,
    user_id: str,
    top_k_per_persona: int = 25,
    exclude_keys: Optional[Set[Tuple[str, int]]] = None,
    shared_context: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    V2 — Perfis Multi-Cluster:
    Retorna as múltiplas Personas de interesse do usuário, cada uma com seus
    metadados (nome, emoji, top gêneros) e seu carrossel de recomendações exclusivo.
    """
    ctx = shared_context if shared_context is not None else {}
    if "user" in ctx and str(getattr(ctx["user"], "id", "")) == str(user_id):
        user = ctx["user"]
    else:
        user_result = await db.execute(select(User).where(User.id == user_id))
        user = user_result.scalars().first()
        ctx["user"] = user
    if not user or not user.feature_vector:
        return []

    clusters = user.taste_clusters
    if not clusters:
        from app.recommendation.cluster_manager import compute_user_taste_clusters
        clusters = await compute_user_taste_clusters(db, user_id)

    if not clusters:
        return []

    persona_carousels = []
    excluded: Set[Tuple[str, int]] = set(exclude_keys or set())

    def _norm_title(c: Dict[str, Any]) -> str:
        return str(c.get("title") or c.get("name") or "").strip().lower()

    def _genre_set(genres_like) -> Set[str]:
        out: Set[str] = set()
        for g in genres_like or []:
            for canon in normalize_genre_to_canonical(g):
                out.add(canon)
        return out

    # 1) Busca candidatos de cada faceta reaproveitando contexto compartilhado (user, lista, dismissed e discover)
    pool_size = max(70, top_k_per_persona * 3)
    raw_by_persona: Dict[Any, List[Dict[str, Any]]] = {}
    for p in clusters:
        raw_by_persona[p.get("id")] = await get_personalized_recommendations(
            db=db,
            user_id=user_id,
            top_k=pool_size,
            persona_id=p.get("id"),
            shared_context=ctx,
        )

    # 2) Atribuicao exclusiva com garantia de piso mínimo (top_k_per_persona):
    # Primeiro cada obra vai para a faceta com melhor coerencia tematica;
    # obras excedentes (> top_k_per_persona) não bloqueiam facetas menores, e o Passo 2
    # faz backfill a partir do pool coerente de cada faceta para garantir 25 sugestões por aba.
    persona_genres = {p.get("id"): _genre_set(p.get("top_genres", [])) for p in clusters}

    def _adjusted(c: Dict[str, Any], pid, min_score: float = MIN_COMPATIBILITY_SCORE) -> float:
        m_score = float(c.get("match_score", 0.0) or 0.0)
        if m_score < min_score:
            return -1.0  # fora do range [min_score, 100%]
        pg = persona_genres.get(pid) or set()
        cg = _genre_set(list(c.get("genre_ids", [])) + list(c.get("genres", [])))
        overlap = len(pg & cg) / max(1, len(pg))
        if pg and not (pg & cg):
            return -1.0  # incoerente com o tema da faceta
        return m_score * (0.6 + 0.4 * overlap) + 10.0 * overlap

    best: Dict[Tuple[str, str], Tuple[float, Any, Dict[str, Any]]] = {}
    all_unique_candidates: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for pid, recs_p in raw_by_persona.items():
        for c in recs_p:
            key = (c.get("media_type", "movie"), c.get("id"))
            if key in excluded:
                continue
            tkey = (c.get("media_type", "movie"), _norm_title(c))
            if tkey not in all_unique_candidates:
                all_unique_candidates[tkey] = dict(c)
            sc = _adjusted(c, pid)
            if sc < 0:
                continue
            if tkey not in best or sc > best[tkey][0]:
                best[tkey] = (sc, pid, dict(c))

    assigned: Dict[Any, List[Tuple[float, Dict[str, Any]]]] = {p.get("id"): [] for p in clusters}
    for sc, pid, c in best.values():
        assigned[pid].append((sc, c))

    final_by_persona: Dict[Any, List[Dict[str, Any]]] = {}
    used_keys: Set[Tuple[str, Any]] = set(excluded)
    used_titles: Set[Tuple[str, str]] = set()

    # Passo 1: Seleção inicial exclusiva (facetas com pool mais restrito escolhem primeiro para evitar canibalização)
    clusters_by_pool = sorted(clusters, key=lambda p: len(assigned.get(p.get("id"), [])))
    for p in clusters_by_pool:
        pid = p.get("id")
        ordered = [c for _, c in sorted(assigned[pid], key=lambda x: x[0], reverse=True)]
        capped = _cap_per_franchise(ordered, top_k_per_persona, max_per=2)
        final_by_persona[pid] = capped
        for item in capped:
            used_keys.add((item.get("media_type", "movie"), item.get("id")))
            used_titles.add((item.get("media_type", "movie"), _norm_title(item)))

    # Passo 2: Backfill garantido para facetas que ficaram abaixo de top_k_per_persona
    for p in clusters_by_pool:
        pid = p.get("id")
        current_list = final_by_persona[pid]
        if len(current_list) < top_k_per_persona:
            backfill_scored: List[Tuple[float, Dict[str, Any]]] = []
            seen_local_tkeys: Set[Tuple[str, str]] = set()

            # Prioriza o pool nativo da faceta + obras excedentes coerentes de outras facetas
            candidate_sources = list(raw_by_persona.get(pid, [])) + list(all_unique_candidates.values())
            for cand in candidate_sources:
                ckey = (cand.get("media_type", "movie"), cand.get("id"))
                tkey = (cand.get("media_type", "movie"), _norm_title(cand))
                if ckey in used_keys or tkey in used_titles or tkey in seen_local_tkeys:
                    continue
                sc = _adjusted(cand, pid)
                if sc < 0:
                    continue
                seen_local_tkeys.add(tkey)
                backfill_scored.append((sc, dict(cand)))

            backfill_scored.sort(key=lambda x: x[0], reverse=True)
            backfill_ordered = [c for _, c in backfill_scored]

            combined = _cap_per_franchise(current_list + backfill_ordered, top_k_per_persona, max_per=2)
            if len(combined) < top_k_per_persona:
                combined = _cap_per_franchise(current_list + backfill_ordered, top_k_per_persona, max_per=3)

            for item in combined:
                used_keys.add((item.get("media_type", "movie"), item.get("id")))
                used_titles.add((item.get("media_type", "movie"), _norm_title(item)))
            final_by_persona[pid] = combined

        final_by_persona[pid].sort(key=lambda x: float(x.get("match_score", 0.0)), reverse=True)

    for p in clusters:
        p_id = p.get("id")
        recs = final_by_persona.get(p_id, [])
        persona_carousels.append({
            "id": p_id,
            "name": p.get("name"),
            "emoji": p.get("emoji"),
            "tagline": p.get("tagline", ""),
            "item_count": p.get("item_count", 0),
            "top_genres": p.get("top_genres", []),
            "sample_titles": p.get("sample_titles", []),
            "recommendations": recs
        })

    return persona_carousels


async def fetch_upcoming_candidates(user_vector: Dict[str, float], db=None, user_id: str = None) -> List[Dict[str, Any]]:
    if not settings.TMDB_API_KEY:
        return []

    from datetime import datetime, timezone, timedelta
    today_dt = datetime.now(timezone.utc)
    today = today_dt.strftime("%Y-%m-%d")
    max_date = (today_dt + timedelta(days=365)).strftime("%Y-%m-%d")

    genre_features = [(k.replace("genre_", ""), v) for k, v in user_vector.items() if k.startswith("genre_")]
    genre_features.sort(key=lambda x: x[1], reverse=True)

    live_genre_name_to_id: Dict[str, int] = {}
    favorite_crew_ids: List[str] = []
    favorite_cast_ids: List[str] = []

    if db and user_id:
        try:
            from app.tracking.services import get_user_list
            user_items = await get_user_list(db, user_id)
            crew_counter: Dict[str, int] = {}
            cast_counter: Dict[str, int] = {}

            for list_item in user_items:
                media = list_item.media
                if not media:
                    continue

                if media.genres:
                    for g in media.genres:
                        if isinstance(g, dict):
                            _name = str(g.get("name", "")).lower()
                            _gid = g.get("id")
                            if _name and _gid:
                                live_genre_name_to_id[_name] = _gid

                weight = 2 if list_item.is_favorite or (list_item.rating and list_item.rating >= 4.0) else 1
                def _pid(entry):
                    if isinstance(entry, dict):
                        v = entry.get("person_id") or entry.get("id")
                        return str(v) if v else None
                    return str(entry) if entry else None

                if media.crew_ids and isinstance(media.crew_ids, list):
                    for entry in media.crew_ids[:5]:
                        cid = _pid(entry)
                        if cid:
                            crew_counter[cid] = crew_counter.get(cid, 0) + weight
                if media.cast_ids and isinstance(media.cast_ids, list):
                    for entry in media.cast_ids[:5]:
                        cid = _pid(entry)
                        if cid:
                            cast_counter[cid] = cast_counter.get(cid, 0) + weight

            favorite_crew_ids = [k for k, _ in sorted(crew_counter.items(), key=lambda x: x[1], reverse=True)[:5]]
            favorite_cast_ids = [k for k, _ in sorted(cast_counter.items(), key=lambda x: x[1], reverse=True)[:5]]
        except Exception:
            pass

    primary_genres = [g for g, v in genre_features[:5] if v > 0]
    secondary_genres = [g for g, v in genre_features[5:10] if v > 0]

    prim_movie_ids = [str(live_genre_name_to_id.get(g) or GENRE_MAP_REVERSE.get(g)) for g in primary_genres if (live_genre_name_to_id.get(g) or GENRE_MAP_REVERSE.get(g))]
    with_primary_movie_genres = "|".join(prim_movie_ids) if prim_movie_ids else None
    sec_movie_ids = [str(live_genre_name_to_id.get(g) or GENRE_MAP_REVERSE.get(g)) for g in secondary_genres if (live_genre_name_to_id.get(g) or GENRE_MAP_REVERSE.get(g))]
    with_sec_movie_genres = "|".join(sec_movie_ids) if sec_movie_ids else None

    prim_tv_ids = [TV_GENRE_MAP.get(g, str(GENRE_MAP_REVERSE.get(g, ""))) for g in primary_genres]
    prim_tv_ids = [x for x in prim_tv_ids if x]
    with_primary_tv_genres = "|".join(prim_tv_ids) if prim_tv_ids else None
    sec_tv_ids = [TV_GENRE_MAP.get(g, str(GENRE_MAP_REVERSE.get(g, ""))) for g in secondary_genres]
    sec_tv_ids = [x for x in sec_tv_ids if x]
    with_sec_tv_genres = "|".join(sec_tv_ids) if sec_tv_ids else None

    headers = {
        "accept": "application/json",
        "Authorization": f"Bearer {settings.TMDB_API_KEY}"
    }

    async def fetch_endpoint(_client: Any, endpoint: str, media_type: Optional[str], params: Dict[str, Any]) -> List[Dict[str, Any]]:
        from app.core.tmdb_client import tmdb_get_json
        default_params = {"language": "pt-BR", "page": 1}
        default_params.update(params)
        data = await tmdb_get_json(endpoint, params=default_params, timeout=12.0)
        if not data:
            return []
        results = data.get("results", [])
        for r in results:
            if media_type:
                r["media_type"] = media_type
            elif "media_type" not in r:
                r["media_type"] = "movie" if "title" in r else "tv"
        return results

    tasks = []
    async with httpx.AsyncClient() as client:
        # === 1. OBRAS ORIGINAIS INÉDITAS (Anti-Franquias / Sem Sequências) ===
        # Exclui tags de sequel (9663), franchise (209714), prequel (179431), spin-off (236407), cinematic universe (180547)
        if with_primary_movie_genres:
            for p in [1, 2]:
                tasks.append(fetch_endpoint(client, "/discover/movie", "movie", {
                    "primary_release_date.gte": today,
                    "primary_release_date.lte": max_date,
                    "without_keywords": "9663,209714,179431,236407,180547",
                    "with_genres": with_primary_movie_genres,
                    "sort_by": "popularity.desc",
                    "page": p
                }))

        # === 2. PRODUTORAS DE CINEMA AUTORAL / HISTÓRIAS ORIGINAIS DE PRESTÍGIO ===
        # A24 (41077), Neon (90886), Searchlight (43), Focus Features (10163)
        tasks.append(fetch_endpoint(client, "/discover/movie", "movie", {
            "primary_release_date.gte": today,
            "primary_release_date.lte": max_date,
            "with_companies": "41077|90886|43|10163",
            "sort_by": "popularity.desc",
            "page": 1
        }))

        # === 3. RADAR DE TALENTOS FAVORITOS (Diretores e Atores que o usuário mais consome) ===
        if favorite_crew_ids:
            tasks.append(fetch_endpoint(client, "/discover/movie", "movie", {
                "primary_release_date.gte": today,
                "primary_release_date.lte": max_date,
                "with_crew": "|".join(favorite_crew_ids),
                "sort_by": "popularity.desc",
                "page": 1
            }))
        if favorite_cast_ids:
            tasks.append(fetch_endpoint(client, "/discover/movie", "movie", {
                "primary_release_date.gte": today,
                "primary_release_date.lte": max_date,
                "with_cast": "|".join(favorite_cast_ids),
                "sort_by": "popularity.desc",
                "page": 1
            }))

        # === 4. ESTREIAS NO BRASIL (Cinema comercial/limitado e Streaming Digital) ===
        tasks.append(fetch_endpoint(client, "/discover/movie", "movie", {
            "region": "BR",
            "release_date.gte": today,
            "release_date.lte": max_date,
            "with_release_type": "2|3|4",
            "sort_by": "popularity.desc",
            "page": 1
        }))
        tasks.append(fetch_endpoint(client, "/movie/upcoming", "movie", {
            "region": "BR",
            "page": 1
        }))

        # === 5. DESCOBERTA GLOBAL POR GÊNEROS E POPULARIDADE ===
        if with_sec_movie_genres:
            tasks.append(fetch_endpoint(client, "/discover/movie", "movie", {
                "primary_release_date.gte": today,
                "primary_release_date.lte": max_date,
                "with_genres": with_sec_movie_genres,
                "sort_by": "popularity.desc",
                "page": 1
            }))
        for p in [1, 2]:
            tasks.append(fetch_endpoint(client, "/discover/movie", "movie", {
                "primary_release_date.gte": today,
                "primary_release_date.lte": max_date,
                "sort_by": "popularity.desc",
                "page": p
            }))

        # === 6. SÉRIES INÉDITAS DE FICÇÃO E MINISSÉRIES (com with_type=2|4) ===
        if with_primary_tv_genres:
            for p in [1, 2, 3]:
                tasks.append(fetch_endpoint(client, "/discover/tv", "tv", {
                    "first_air_date.gte": today,
                    "first_air_date.lte": max_date,
                    "include_null_first_air_dates": "false",
                    "with_type": "2|4",
                    "with_genres": with_primary_tv_genres,
                    "sort_by": "popularity.desc",
                    "page": p
                }))
        for single_tv_gid in prim_tv_ids[:3]:
            tasks.append(fetch_endpoint(client, "/discover/tv", "tv", {
                "first_air_date.gte": today,
                "first_air_date.lte": max_date,
                "include_null_first_air_dates": "false",
                "with_type": "2|4",
                "with_genres": single_tv_gid,
                "sort_by": "popularity.desc",
                "page": 1
            }))
        if with_sec_tv_genres:
            tasks.append(fetch_endpoint(client, "/discover/tv", "tv", {
                "first_air_date.gte": today,
                "first_air_date.lte": max_date,
                "include_null_first_air_dates": "false",
                "with_type": "2|4",
                "with_genres": with_sec_tv_genres,
                "sort_by": "popularity.desc",
                "page": 1
            }))
        for p in [1, 2, 3]:
            tasks.append(fetch_endpoint(client, "/discover/tv", "tv", {
                "first_air_date.gte": today,
                "first_air_date.lte": max_date,
                "include_null_first_air_dates": "false",
                "with_type": "2|4",
                "sort_by": "popularity.desc",
                "page": p
            }))

        batch_results = await asyncio.gather(*tasks, return_exceptions=True)

    candidates = []
    seen_cand_keys = set()
    for batch in batch_results:
        if isinstance(batch, list):
            for c in batch:
                cid = c.get("id")
                mtype = c.get("media_type") or "movie"
                ckey = (mtype, cid)
                if not cid or ckey in seen_cand_keys:
                    continue

                r_date = c.get("release_date") if mtype == "movie" else c.get("first_air_date")
                if r_date and r_date >= today:
                    seen_cand_keys.add(ckey)
                    candidates.append(c)

    return candidates


async def get_upcoming_recommendations(
    db: AsyncSession,
    user_id: str,
    top_k_per_type: int = 25
) -> Dict[str, List[Dict[str, Any]]]:
    user_result = await db.execute(select(User).where(User.id == user_id))
    user = user_result.scalars().first()

    user_vector = user.feature_vector if user else {}
    user_embedding = user.embedding if user else None
    user_taste_clusters = user.taste_clusters if (user and user.taste_clusters) else []

    # Candidatos futuros
    upcoming_candidates = await fetch_upcoming_candidates(user_vector, db=db, user_id=user_id)

    # Filtrar itens que o usuário já adicionou na lista ou dispensou usando chave canônica (media_type, tmdb_id)
    from app.tracking.services import get_user_list
    from app.recommendation.service import (
        get_hidden_media_keys,
        get_user_dismissed_records,
        build_enriched_dismissed_snapshots,
        DismissPenaltyContext,
    )
    user_list = await get_user_list(db, user_id)
    seen_media_keys = {(item.media.media_type, item.media.tmdb_id) for item in user_list if item.media}
    dismissed_keys = await get_hidden_media_keys(db, user_id)
    dismissed_records = await get_user_dismissed_records(db, user_id)
    dismissed_snapshots = await build_enriched_dismissed_snapshots(db, dismissed_records, user_id=user_id)
    seen_media_keys = seen_media_keys.union(dismissed_keys)

    user_item_snapshots = []
    for it in user_list:
        try:
            m = getattr(it, "media", None)
            user_item_snapshots.append({
                "title": getattr(m, "title", None) if m else None,
                "media_type": getattr(m, "media_type", "movie") if m else "movie",
                "embedding": getattr(m, "embedding", None) if m else None,
                "content_format": getattr(m, "content_format", None) if m else None,
                "content_tier": getattr(m, "content_tier", None) if m else None,
                "decision_metadata": getattr(m, "decision_metadata", None) if m else None,
                "runtime": getattr(m, "runtime", 0) if m else 0,
                "genres": getattr(m, "genres", []) if m else [],
                "media_obj": m,
                "rating": getattr(it, "rating", None),
                "status": getattr(it, "status", None),
                "is_favorite": getattr(it, "is_favorite", False),
                "rewatch_count": getattr(it, "rewatch_count", 0) or 0,
                "ep_rewatches": 0,
            })
        except Exception:
            pass

    upcoming_penalty_ctx = (
        DismissPenaltyContext(dismissed_snapshots, user_items=user_item_snapshots)
        if dismissed_snapshots
        else None
    )

    filtered_candidates = [
        c for c in upcoming_candidates
        if (c.get("media_type", "movie"), c.get("id")) not in seen_media_keys
    ]

    if not filtered_candidates:
        return {"movies": [], "series": []}

    # Enriquecimento com detalhes (sem redirecionar para Filme 1 do passado em Próximos Lançamentos)
    enriched = await enrich_candidates_with_details(
        filtered_candidates,
        user_vector=user_vector,
        db=db,
        seen_keys=seen_media_keys,
        allow_collection_redirect=False
    )

    from datetime import datetime, timezone
    today_dt = datetime.now(timezone.utc)
    today_str = today_dt.strftime("%Y-%m-%d")

    def _is_future_release(date_val: Any) -> bool:
        if not date_val:
            return False
        d = str(date_val).strip()
        if len(d) == 4 and d.isdigit():
            return int(d) >= int(today_str[:4])
        if len(d) >= 10:
            return d[:10] >= today_str[:10]
        return d >= today_str

    # Filtro estrito: garante que somente obras com data de estreia futura permaneçam
    strictly_upcoming = [
        c for c in enriched
        if _is_future_release(c.get("release_date") if c.get("media_type") == "movie" else c.get("first_air_date"))
    ]

    active_personas = user_taste_clusters if len(user_taste_clusters) > 1 else None

    scored_movies = []
    scored_tv = []

    import re
    sequel_title_re = re.compile(r"(\b[2-9]\b|\b(?:ii|iii|iv|v|vi)\b|parte\s+(?:dois|três|2|3)|season\s+[2-9]|temporada\s+[2-9])", re.IGNORECASE)
    sequel_kw_set = {"sequel", "prequel", "spin off", "remake", "reboot"}

    for c in strictly_upcoming:
        candidate_vector = build_candidate_vector(c)
        c["_candidate_vector"] = candidate_vector
        cand_emb = c.get("embedding")

        omni = compute_omnimatch_score(
            user_vector=user_vector or {},
            candidate_vector=candidate_vector,
            user_embedding=user_embedding,
            candidate_embedding=cand_emb,
            active_personas=active_personas,
            vote_average=float(c.get("vote_average") or 0.0),
            vote_count=int(c.get("vote_count") or 0),
            user_item_count=len(user_item_snapshots),
            candidate=c,
            user_items=user_item_snapshots,
        )

        top_tags = list(omni["match_tags"])
        kws_lower = {str(k.get("name") if isinstance(k, dict) else k).lower().strip() for k in (c.get("keywords_list") or [])}
        title_str = str(c.get("title") or c.get("name") or "")
        is_sequel_or_franchise = bool(
            c.get("belongs_to_collection")
            or (kws_lower & sequel_kw_set)
            or sequel_title_re.search(title_str)
        )
        if is_sequel_or_franchise:
            if "🎬 Franquia / Continuação" not in top_tags and len(top_tags) < 3:
                top_tags.append("🎬 Franquia / Continuação")
        elif "✨ História Original" not in top_tags:
            top_tags.append("✨ História Original")

        up_score = omni["match_score"]
        if upcoming_penalty_ctx is not None:
            up_pen = upcoming_penalty_ctx.score_penalty(cand_emb, candidate=c)
            if up_pen > 0:
                up_score = max(0.0, round(up_score - up_pen, 1))

        c["match_score"] = up_score
        c["match_tags"] = top_tags[:3]
        c["is_preliminary"] = omni.get("is_preliminary", False)

        if c.get("media_type") == "movie":
            scored_movies.append(c)
        elif c.get("media_type") == "tv":
            scored_tv.append(c)

    # Ordenação decrescente pelo Match Score e priorização do range [MIN_UPCOMING_COMPATIBILITY_SCORE, 100%]
    scored_movies.sort(key=lambda x: x.get("match_score", 0), reverse=True)
    scored_tv.sort(key=lambda x: x.get("match_score", 0), reverse=True)

    def _select_upcoming_in_range(pool: List[Dict[str, Any]], target: int, min_score: float = MIN_UPCOMING_COMPATIBILITY_SCORE) -> List[Dict[str, Any]]:
        in_range = [c for c in pool if float(c.get("match_score") or 0.0) >= min_score]
        selected = _cap_per_franchise(in_range, target, max_per=2)
        if len(selected) < target and len(in_range) > len(selected):
            selected = _cap_per_franchise(in_range, target, max_per=3)
        if len(selected) < target:
            have_ids = {c.get("id") for c in selected}
            rem = [c for c in pool if c.get("id") not in have_ids]
            rem.sort(key=lambda x: x.get("match_score", 0), reverse=True)
            selected.extend(rem[: target - len(selected)])
        selected.sort(key=lambda x: x.get("match_score", 0), reverse=True)
        return selected[:target]

    final_up_movies = _select_upcoming_in_range(scored_movies, top_k_per_type)
    final_up_tv = _select_upcoming_in_range(scored_tv, top_k_per_type)

    # Limpeza de campos internos e embeddings
    for item in final_up_movies + final_up_tv:
        item.pop("embedding", None)
        item.pop("_candidate_vector", None)
        item.pop("candidate_vector", None)
        item.pop("_best_persona_id", None)
        item.pop("_ml_score", None)
        item.pop("_rrf_score", None)
        item.pop("decision_metadata", None)
        item.pop("_decision_delta", None)
        item.pop("_decision_badge", None)
        item.pop("cast", None)
        item.pop("crew", None)
        item.pop("softcore", None)
        item.pop("adult", None)

    return {
        "movies": final_up_movies,
        "series": final_up_tv,
        "tv": final_up_tv,
    }


async def get_recent_vibe_recommendations(
    db: AsyncSession,
    user_id: str,
    top_k: int = 25,
    exclude_keys: Optional[Set[Tuple[str, int]]] = None,
) -> List[Dict[str, Any]]:
    """
    Gera o carrossel 'Na Sua Vibe Recente' com janela móvel de 21 dias (Sub-etapa 4.1 + Ideia 5).
    Captura o humor pontual recente do usuário (ex: maratona de terror, ficção anos 80, animações)
    usando Rocchio de curto prazo e Fast Greedy DPP para diversificação volumétrica.
    """
    import uuid
    from app.tracking.models import UserListItem
    from app.recommendation.profile_manager import compute_recent_vibe_profile
    from sqlalchemy.orm import selectinload

    target_uuid = user_id if isinstance(user_id, uuid.UUID) else uuid.UUID(str(user_id))

    # 1. Carrega itens da lista do usuário
    stmt = (
        select(UserListItem)
        .options(selectinload(UserListItem.media), selectinload(UserListItem.episodes))
        .where(UserListItem.user_id == target_uuid)
    )
    res = await db.execute(stmt)
    list_items = res.scalars().all()

    if not list_items:
        return []

    # 2. Constrói perfil de memória curta Rocchio restrito a 'completed'/'watching' <= 30 dias
    vibe_vector, vibe_embedding, seed_keys = compute_recent_vibe_profile(
        list_items, half_life_days=14.0, max_age_days=30.0
    )

    if not vibe_vector or not seed_keys:
        return []

    # 3. Conjunto de obras já assistidas / dispensadas para filtragem
    seen_keys: Set[Tuple[str, int]] = set()
    seen_series_titles_vibe: Set[str] = set()
    for it in list_items:
        if it.media and getattr(it.media, "tmdb_id", None):
            m_type = getattr(it.media, "media_type", "movie") or "movie"
            seen_keys.add((m_type, it.media.tmdb_id))
            if m_type == "tv" and getattr(it.media, "title", None):
                bt = _extract_base_franchise_title(it.media.title)
                if bt:
                    seen_series_titles_vibe.add(bt)

    from app.recommendation.service import (
        get_hidden_media_keys,
        get_user_dismissed_records,
        build_enriched_dismissed_snapshots,
        DismissPenaltyContext,
    )
    from app.recommendation.models import UserRecommendation
    dismissed_keys = await get_hidden_media_keys(db, str(user_id))
    dismissed_records_vibe = await get_user_dismissed_records(db, str(user_id))
    dismissed_snapshots_vibe = await build_enriched_dismissed_snapshots(
        db, dismissed_records_vibe, user_id=str(user_id)
    )
    excluded_keys = seen_keys.union(dismissed_keys)
    if exclude_keys:
        excluded_keys = excluded_keys.union(exclude_keys)

    # Evita duplicar itens que já estão na vitrine principal (explore_items)
    try:
        rec_row = (await db.execute(select(UserRecommendation.explore_items).where(UserRecommendation.user_id == target_uuid))).scalar_one_or_none()
        if rec_row and isinstance(rec_row, list):
            for exp_it in rec_row:
                if isinstance(exp_it, dict) and exp_it.get("id"):
                    excluded_keys.add((exp_it.get("media_type", "movie"), exp_it.get("id")))
    except Exception:
        pass

    seed_key_set = set(seed_keys)
    recent_item_snapshots = []
    for it in list_items:
        try:
            m = getattr(it, "media", None)
            if not m or (getattr(m, "media_type", "movie") or "movie", getattr(m, "tmdb_id", None)) not in seed_key_set:
                continue
            ep_list = getattr(it, "episodes", []) or []
            ep_rewatches = sum((getattr(ep, "rewatch_count", 0) or 0) for ep in ep_list)
            recent_item_snapshots.append({
                "title": getattr(m, "title", None),
                "media_type": getattr(m, "media_type", "movie") or "movie",
                "embedding": getattr(m, "embedding", None),
                "decision_metadata": getattr(m, "decision_metadata", None),
                "runtime": getattr(m, "runtime", 0),
                "genres": getattr(m, "genres", []),
                "media_obj": m,
                "rating": getattr(it, "rating", None),
                "status": getattr(it, "status", None),
                "is_favorite": getattr(it, "is_favorite", False),
                "rewatch_count": getattr(it, "rewatch_count", 0) or 0,
                "ep_rewatches": ep_rewatches,
            })
        except Exception:
            pass

    # 4. Recuperação de Candidatos para a Vibe (âncoras restritas APENAS aos top 15 seeds <= 30 dias)
    # Funil A: Discover baseado exclusivamente no vetor e nas obras elegíveis da vibe (<= 30 dias)
    discover_candidates = await fetch_discover_candidates(
        vibe_vector,
        db=db,
        user_id=str(user_id),
        allowed_media_keys=seed_key_set,
    )

    # Funil B: Recomendações TMDB a partir dos top seeds recentes (com Bearer Auth + Retry contra 429/timeout)
    recommended_candidates: List[Dict[str, Any]] = []
    top_seeds = seed_keys[:6]
    if top_seeds:
        from app.core.tmdb_client import tmdb_get_json

        async def _fetch_seed_recs(m_type: str, s_id: int) -> List[Dict[str, Any]]:
            endpoint = "movie" if m_type == "movie" else "tv"
            data = await tmdb_get_json(
                f"/{endpoint}/{s_id}/recommendations",
                params={"language": "pt-BR", "page": 1},
                timeout=12.0,
            )
            if not data:
                return []
            out: List[Dict[str, Any]] = []
            for item in data.get("results", [])[:15]:
                item["media_type"] = m_type
                out.append(item)
            return out

        seed_batches = await asyncio.gather(*[_fetch_seed_recs(mt, sid) for mt, sid in top_seeds], return_exceptions=True)
        for batch in seed_batches:
            if isinstance(batch, list):
                recommended_candidates.extend(batch)

    # Junta e desduplica (prioriza seeds diretos da vibe recente + discover da vibe)
    combined_raw: List[Dict[str, Any]] = []
    fallback_raw: List[Dict[str, Any]] = []
    seen_in_vibe: Set[Tuple[str, int]] = set()

    for c in (recommended_candidates + discover_candidates):
        cid = c.get("id")
        ctype = c.get("media_type") or "movie"
        ckey = (ctype, cid)
        if not cid or ckey in excluded_keys or ckey in seen_in_vibe:
            continue

        v_count = c.get("vote_count", 0) or 0
        v_avg = c.get("vote_average", 0.0) or 0.0
        if v_count >= 60 and v_avg >= 5.8:
            seen_in_vibe.add(ckey)
            combined_raw.append(c)
        elif v_count >= 20 and v_avg >= 5.5:
            seen_in_vibe.add(ckey)
            fallback_raw.append(c)

    if len(combined_raw) < top_k * 2 and fallback_raw:
        combined_raw.extend(fallback_raw[: max(0, top_k * 2 - len(combined_raw))])

    if not combined_raw:
        return []

    # 5. Enriquecimento dos candidatos (1 RTT) + batch embeddings
    enriched = await enrich_candidates_with_details(
        combined_raw,
        user_vector=vibe_vector,
        db=db,
        seen_keys=excluded_keys
    )

    # 6. Pontuação de Afinidade com a Vibe
    scored_vibe: List[Dict[str, Any]] = []
    all_vibe_user_snapshots = []
    for it in list_items:
        m = getattr(it, "media", None)
        if not m:
            continue
        ep_list = getattr(it, "episodes", []) or []
        ep_rewatches = sum((getattr(ep, "rewatch_count", 0) or 0) for ep in ep_list)
        all_vibe_user_snapshots.append({
            "title": getattr(m, "title", None),
            "media_type": getattr(m, "media_type", "movie"),
            "embedding": getattr(m, "embedding", None),
            "content_format": getattr(m, "content_format", None),
            "content_tier": getattr(m, "content_tier", None),
            "decision_metadata": getattr(m, "decision_metadata", None),
            "runtime": getattr(m, "runtime", 0),
            "genres": getattr(m, "genres", []),
            "media_obj": m,
            "rating": getattr(it, "rating", None),
            "status": getattr(it, "status", None),
            "is_favorite": getattr(it, "is_favorite", False),
            "rewatch_count": getattr(it, "rewatch_count", 0) or 0,
            "ep_rewatches": ep_rewatches,
        })
    vibe_penalty_ctx = (
        DismissPenaltyContext(dismissed_snapshots_vibe, user_items=all_vibe_user_snapshots)
        if dismissed_snapshots_vibe
        else None
    )

    seen_after_enrich_vibe: Set[Tuple[str, int]] = set()
    for c in enriched:
        ckey = (c.get("media_type", "movie"), c.get("id"))
        if not ckey[1] or ckey in excluded_keys or ckey in seen_after_enrich_vibe:
            continue
        should_allow, decision_delta, decision_badge = evaluate_user_candidate_eligibility(
            c,
            user_items=all_vibe_user_snapshots,
            seen_series_titles=seen_series_titles_vibe,
            dismissed_records=dismissed_snapshots_vibe,
        )
        if not should_allow:
            continue
        c["_decision_delta"] = decision_delta
        c["_decision_badge"] = decision_badge
        seen_after_enrich_vibe.add(ckey)

        cand_vec = build_candidate_vector(c)
        c["_candidate_vector"] = cand_vec
        cand_emb = c.get("embedding")

        omni = compute_omnimatch_score(
            user_vector=vibe_vector or {},
            candidate_vector=cand_vec,
            user_embedding=vibe_embedding,
            candidate_embedding=cand_emb,
            vote_average=float(c.get("vote_average") or 0.0),
            vote_count=int(c.get("vote_count") or 0),
            user_item_count=len(list_items),
            candidate=c,
            user_items=recent_item_snapshots,
        )

        score = omni["match_score"]
        if vibe_penalty_ctx is not None:
            v_pen = vibe_penalty_ctx.score_penalty(cand_emb, candidate=c)
            if v_pen > 0:
                score = max(0.0, round(score - v_pen, 1))
        decision_delta = float(c.get("_decision_delta") or 0.0)
        mood_bonus = compute_mood_alignment_bonus(c, user_items=all_vibe_user_snapshots)
        if decision_delta or mood_bonus:
            score = max(0.0, min(98.5, round(score + decision_delta + mood_bonus, 1)))
        tags = omni["match_tags"]
        if "✨ Na Sua Vibe" not in tags:
            tags.insert(0, "✨ Na Sua Vibe")
        decision_badge = c.get("_decision_badge")
        if decision_badge and decision_badge not in tags:
            if len(tags) >= 3:
                tags = [tags[0], decision_badge, tags[1]]
            else:
                tags.append(decision_badge)

        br_providers = c.get("flatrate_providers_br") or c.get("watch_providers_br", [])
        c["flatrate_providers_br"] = br_providers
        c["watch_providers_br"] = br_providers
        c["match_score"] = score
        c["match_tags"] = tags[:3]
        scored_vibe.append(c)

    # 6.5. Segundo Estágio: Cross-Encoder Reranking focado no humor recente (últimos 30 dias)
    if scored_vibe and settings.RERANK_ENABLED:
        from app.recommendation.reranker import apply_neural_rerank, build_recent_vibe_rerank_query
        vibe_rerank_query = build_recent_vibe_rerank_query(
            vibe_vector=vibe_vector,
            recent_items=recent_item_snapshots,
        )
        await apply_neural_rerank(
            scored_vibe,
            query=vibe_rerank_query,
            user_vector=vibe_vector,
            top_affinity=20,
            top_challengers=10,
        )

    # 7. Filtra prioritariamente pelo range [MIN_COMPATIBILITY_SCORE, 100%] e aplica Fast Greedy DPP
    in_range_vibe = [c for c in scored_vibe if float(c.get("match_score") or 0.0) >= MIN_COMPATIBILITY_SCORE]
    vibe_pool = in_range_vibe if len(in_range_vibe) >= top_k else scored_vibe
    diverse_vibe = apply_fast_dpp_reranking(vibe_pool, top_k=top_k, lambda_param=0.65)
    if len(diverse_vibe) < top_k:
        have_vibe_ids = {(c.get("media_type", "movie"), c.get("id")) for c in diverse_vibe}
        rem_vibe = [c for c in scored_vibe if (c.get("media_type", "movie"), c.get("id")) not in have_vibe_ids]
        rem_vibe.sort(key=lambda x: x.get("match_score", 0), reverse=True)
        diverse_vibe.extend(rem_vibe[: top_k - len(diverse_vibe)])
    # Preserva diretamente a ordem volumétrica do Fast Greedy DPP (não reordena por match_score)

    for it in diverse_vibe:
        it.pop("embedding", None)
        it.pop("_candidate_vector", None)
        it.pop("candidate_vector", None)
        it.pop("_best_persona_id", None)
        it.pop("_ml_score", None)
        it.pop("_rrf_score", None)
        it.pop("_rerank_score", None)
        it.pop("_rerank_delta", None)
        it.pop("decision_metadata", None)
        it.pop("_decision_delta", None)
        it.pop("_decision_badge", None)
        it.pop("cast", None)
        it.pop("crew", None)
        it.pop("softcore", None)
        it.pop("adult", None)

    return diverse_vibe


