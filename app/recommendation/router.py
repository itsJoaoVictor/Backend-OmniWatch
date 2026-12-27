import asyncio
import hashlib
import json
import logging
import time
logger = logging.getLogger(__name__)
from fastapi import APIRouter, Depends, HTTPException, Path, Query, BackgroundTasks, Response, Request
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List, Any, Dict, Optional
from app.core.database import get_db
from app.core.cache import (
    SimpleTTLCache,
    recommendations_seen_cache,
    match_breakdown_cache,
    match_score_cache,
)
from app.core.rate_limit import limiter
from app.auth.dependencies import get_current_user_id
from app.users.models import User
from app.recommendation.orchestrator import (
    get_personalized_recommendations,
    get_upcoming_recommendations,
    build_candidate_vector,
    resolve_safe_media_type,
)
from app.recommendation.matcher import calculate_match_score, compute_omnimatch_score
from app.recommendation.insight_service import generate_match_editorial_insight
from app.recommendation.vector_builder import WEIGHTS, normalize_genre_to_canonical
from app.details.services import fetch_movie_details, fetch_tv_details

router = APIRouter()

from datetime import datetime, timezone
from pydantic import BaseModel
from app.recommendation.service import (
    get_user_recommendations_record,
    compute_and_save_user_recommendations,
    schedule_recommendation_computation,
    refresh_explore_media_batch,
    ensure_explore_minimum_items,
    ensure_auxiliary_sections_minimum,
    dismiss_recommendation,
    undismiss_recommendation_detailed,
    get_user_dismissed_records,
    get_hidden_media_keys,
    MAX_STALE_SECONDS,
    EXPLORE_TARGET_PER_TYPE,
    EXPLORE_MIN_PER_TYPE,
    sanitize_recommendation_item,
    sanitize_recommendation_list,
    check_is_bloated,
    cleanup_bloated_user_record,
    generate_recommendations_etag,
    check_etag_match,
)

RECS_CACHE_HEADER = "private, no-cache, must-revalidate, max-age=0"

class DismissRecommendationRequest(BaseModel):
    tmdb_id: int
    media_type: str
    title: Optional[str] = ""
    poster_path: Optional[str] = None
    days_snooze: Optional[int] = 180

class UndismissRecommendationRequest(BaseModel):
    tmdb_id: int
    media_type: Optional[str] = None

class TelemetryEventItem(BaseModel):
    tmdb_id: int
    media_type: str = "movie"
    event_type: str  # 'impression', 'click', 'add_to_list', 'completed_high', 'dismiss'
    carousel_type: Optional[str] = "explore"
    position: Optional[int] = 0
    score_presented: Optional[float] = None

class TelemetryBatchRequest(BaseModel):
    events: List[TelemetryEventItem]

class RefreshExploreBatchRequest(BaseModel):
    media_type: str = "movie"
    exclude_ids: List[int] = []
    limit: int = 25

class BatchScoreItemRequest(BaseModel):
    tmdb_id: int
    media_type: str = "movie"

class BatchScoreRequest(BaseModel):
    items: List[BatchScoreItemRequest]

MAX_BATCH_SCORE_ITEMS = 50
BATCH_TMDB_CONCURRENCY = 6

_seen_ids_locks: Dict[str, asyncio.Lock] = {}
_incomplete_heal_timestamps: Dict[str, float] = {}


def _is_record_expired(record: Any, now: datetime) -> bool:
    """Verifica expiração de 24h protegendo também contra clock skew (last_generated_at no futuro)."""
    if not record or record.last_generated_at is None:
        return True
    elapsed = (now - record.last_generated_at).total_seconds()
    return elapsed > MAX_STALE_SECONDS or elapsed < -60

def _is_item_seen(
    item: Any,
    seen_keys: set,
    fallback_type: Optional[str] = None,
) -> bool:
    """Verifica se um item já foi visto/dispensado usando chave composta (media_type, tmdb_id)."""
    if not seen_keys or not isinstance(item, dict):
        return False
    raw_id = item.get("id") or item.get("tmdb_id")
    if raw_id is None:
        return False
    try:
        tid = int(raw_id)
    except (TypeError, ValueError):
        return False
    mtype = resolve_safe_media_type(item) or fallback_type
    if mtype in ("movie", "tv"):
        return (mtype, tid) in seen_keys
    return ("movie", tid) in seen_keys or ("tv", tid) in seen_keys


async def _get_user_seen_media_keys(db: AsyncSession, user_id: str) -> set:
    user_key = str(user_id)
    cache_key = f"{user_key}:seen_keys"
    cached_val, is_stale = recommendations_seen_cache.get_with_status(cache_key)
    if not is_stale and cached_val is not None:
        return cached_val

    lock = _seen_ids_locks.setdefault(user_key, asyncio.Lock())
    async with lock:
        cached_val, is_stale = recommendations_seen_cache.get_with_status(cache_key)
        if not is_stale and cached_val is not None:
            return cached_val

        try:
            import uuid
            target_uuid = user_id if isinstance(user_id, uuid.UUID) else uuid.UUID(user_key)
            from app.media.models import Media
            from app.tracking.models import UserListItem
            from sqlalchemy.future import select

            stmt = (
                select(Media.media_type, Media.tmdb_id)
                .join(UserListItem, UserListItem.media_id == Media.id)
                .where(UserListItem.user_id == target_uuid)
            )
            result = await db.execute(stmt)
            seen = {
                (str(mt).strip().lower(), int(tid))
                for mt, tid in result.all()
                if mt in ("movie", "tv") and tid is not None
            }
            dismissed = await get_hidden_media_keys(db, user_id)
            all_seen = seen.union(dismissed)
            recommendations_seen_cache.set(cache_key, all_seen)
            return all_seen
        except Exception as e:
            logger.warning(f"Erro ao obter seen_media_keys para {user_id}: {e}")
            return set()

@router.get("/explore", response_model=List[Any])
async def get_explore_recommendations(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    limit: int = Query(50, ge=1, le=100),
    persona_id: Optional[str] = Query(None, description="Filtra recomendações para uma Persona/Cluster específico"),
    current_user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    try:
        record = await get_user_recommendations_record(db, current_user_id)
        seen_ids = await _get_user_seen_media_keys(db, current_user_id)

        # Cold start: se o registro não existe ou ainda não tem itens
        if not record or not record.explore_items:
            res = await compute_and_save_user_recommendations(current_user_id, force=True)
            items = (res.get("explore_items") if res else [])
            record = await get_user_recommendations_record(db, current_user_id)
        else:
            items = record.explore_items
            if check_is_bloated(items):
                background_tasks.add_task(cleanup_bloated_user_record, current_user_id)

            now = datetime.now(timezone.utc)
            is_expired = _is_record_expired(record, now)
            if record.is_stale or is_expired:
                schedule_recommendation_computation(current_user_id)

        etag = generate_recommendations_etag(
            current_user_id, record, seen_ids, section="explore", extra=str(persona_id or "")
        )
        response.headers["ETag"] = etag
        response.headers["Cache-Control"] = RECS_CACHE_HEADER

        if check_etag_match(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers={"ETag": etag, "Cache-Control": RECS_CACHE_HEADER})

        # Filtragem dinâmica defensiva por chave composta (media_type, tmdb_id)
        if seen_ids and items:
            items = [it for it in items if not _is_item_seen(it, seen_ids)]

        if not persona_id and record is not None:
            items, still_below_min = await ensure_explore_minimum_items(
                db=db,
                user_id=current_user_id,
                record=record,
                explore_items=items,
                seen_ids=seen_ids,
                target_per_type=EXPLORE_TARGET_PER_TYPE,
                min_per_type=EXPLORE_MIN_PER_TYPE,
            )
            if still_below_min:
                schedule_recommendation_computation(current_user_id, force=True)

        if persona_id:
            personas = record.personas_items if record else []
            target = next((p for p in personas if p.get("id") == persona_id), None)
            if target and target.get("recommendations"):
                p_recs = target["recommendations"]
                if seen_ids:
                    p_recs = [it for it in p_recs if not _is_item_seen(it, seen_ids)]
                return sanitize_recommendation_list(p_recs[:limit])
            raw = await get_personalized_recommendations(db, current_user_id, top_k=limit, persona_id=persona_id)
            if seen_ids:
                raw = [it for it in raw if not _is_item_seen(it, seen_ids)]
            return sanitize_recommendation_list(raw[:limit])

        return sanitize_recommendation_list(items[:limit])
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail='Ocorreu um erro interno ao processar a solicitação.')

@router.get("/explore/recent-vibe", response_model=List[Any])
async def get_recent_vibe_endpoint(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    limit: int = Query(25, ge=1, le=50),
    current_user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    """
    Retorna o carrossel 'Na Sua Vibe Recente' gerado pelo perfil Rocchio de memória curta (21 dias).
    """
    try:
        record = await get_user_recommendations_record(db, current_user_id)
        seen_ids = await _get_user_seen_media_keys(db, current_user_id)

        from app.recommendation.profile_manager import user_has_recent_vibe_activity
        has_vibe_cached = bool(record and getattr(record, "recent_vibe_items", None))
        needs_vibe_compute = not record or (not has_vibe_cached and await user_has_recent_vibe_activity(db, current_user_id, max_age_days=30.0))

        if needs_vibe_compute:
            res = await compute_and_save_user_recommendations(current_user_id, force=True)
            items = (res.get("recent_vibe_items") if res else [])
            record = await get_user_recommendations_record(db, current_user_id)
        else:
            items = record.recent_vibe_items or []
            now = datetime.now(timezone.utc)
            is_expired = _is_record_expired(record, now)
            if record.is_stale or is_expired:
                schedule_recommendation_computation(current_user_id)

        etag = generate_recommendations_etag(
            current_user_id, record, seen_ids, section="recent-vibe", extra=str(limit)
        )
        response.headers["ETag"] = etag
        response.headers["Cache-Control"] = RECS_CACHE_HEADER

        if check_etag_match(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers={"ETag": etag, "Cache-Control": RECS_CACHE_HEADER})

        if seen_ids and items:
            items = [it for it in items if it.get("id") not in seen_ids and it.get("tmdb_id") not in seen_ids]

        return sanitize_recommendation_list(items[:limit])
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail='Ocorreu um erro interno ao processar a solicitação.')

@router.get("/personas", response_model=List[Any])
async def get_user_personas(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    top_k: int = Query(25, ge=1, le=50),
    current_user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    try:
        record = await get_user_recommendations_record(db, current_user_id)
        seen_ids = await _get_user_seen_media_keys(db, current_user_id)

        if not record or not record.personas_items:
            res = await compute_and_save_user_recommendations(current_user_id, force=True)
            personas = (res.get("personas_items", []) if res else [])
            record = await get_user_recommendations_record(db, current_user_id)
        else:
            personas = record.personas_items
            if personas and any(check_is_bloated(p.get("recommendations")) for p in personas if isinstance(p, dict)):
                background_tasks.add_task(cleanup_bloated_user_record, current_user_id)

            now = datetime.now(timezone.utc)
            is_expired = _is_record_expired(record, now)
            if record.is_stale or is_expired:
                schedule_recommendation_computation(current_user_id)

        etag = generate_recommendations_etag(
            current_user_id, record, seen_ids, section="personas", extra=str(top_k)
        )
        response.headers["ETag"] = etag
        response.headers["Cache-Control"] = RECS_CACHE_HEADER

        if check_etag_match(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers={"ETag": etag, "Cache-Control": RECS_CACHE_HEADER})

        result = []
        for p in personas:
            p_copy = dict(p)
            recs = p_copy.get("recommendations", [])
            if isinstance(recs, list):
                if seen_ids:
                    recs = [it for it in recs if not _is_item_seen(it, seen_ids)]
                p_copy["recommendations"] = sanitize_recommendation_list(recs[:top_k])
            result.append(p_copy)

        return result
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail='Ocorreu um erro interno ao processar a solicitação.')

@router.get("/upcoming", response_model=Dict[str, Any])
async def get_upcoming_recommendations_endpoint(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    limit: int = Query(25, ge=1, le=50),
    current_user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    """
    Retorna os próximos lançamentos (Filmes e Séries Inéditas) ranqueados
    pelo perfil de afinidade (Match Score) do usuário.
    """
    try:
        record = await get_user_recommendations_record(db, current_user_id)
        seen_ids = await _get_user_seen_media_keys(db, current_user_id)

        up_raw = record.upcoming_items if (record and isinstance(record.upcoming_items, dict)) else {}
        has_upcoming_items = bool(up_raw.get("movies") or up_raw.get("tv") or up_raw.get("series"))

        if not record or not has_upcoming_items:
            res = await compute_and_save_user_recommendations(current_user_id, force=True)
            upcoming = (res.get("upcoming_items", {}) if res else {"movies": [], "tv": []})
            record = await get_user_recommendations_record(db, current_user_id)
        else:
            upcoming = record.upcoming_items
            now = datetime.now(timezone.utc)
            is_expired = _is_record_expired(record, now)
            if record.is_stale or is_expired:
                schedule_recommendation_computation(current_user_id)

        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        etag = generate_recommendations_etag(
            current_user_id, record, seen_ids, section="upcoming", extra=f"{limit}:{today_str}"
        )
        response.headers["ETag"] = etag
        response.headers["Cache-Control"] = RECS_CACHE_HEADER

        if check_etag_match(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers={"ETag": etag, "Cache-Control": RECS_CACHE_HEADER})

        movies = upcoming.get("movies") or []
        tv = upcoming.get("tv") or upcoming.get("series") or []
        if seen_ids:
            movies = [it for it in movies if not _is_item_seen(it, seen_ids, fallback_type="movie")]
            tv = [it for it in tv if not _is_item_seen(it, seen_ids, fallback_type="tv")]

        movies = [it for it in movies if str(it.get("release_date") or "").strip() >= today_str]
        tv = [it for it in tv if str(it.get("first_air_date") or it.get("release_date") or "").strip() >= today_str]

        clean_movies = sanitize_recommendation_list(movies[:limit])
        clean_tv = sanitize_recommendation_list(tv[:limit])

        return {
            "movies": clean_movies,
            "tv": clean_tv,
            "series": clean_tv
        }
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail='Ocorreu um erro interno ao processar a solicitação.')

@router.get("/feed", response_model=Dict[str, Any])
async def get_explore_feed(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    current_user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    """
    Retorna todo o payload de Explore (explore, upcoming e personas)
    em uma única requisição ultrarrápida direta do banco de dados (< 20ms).
    """
    try:
        record = await get_user_recommendations_record(db, current_user_id)
        seen_ids = await _get_user_seen_media_keys(db, current_user_id)

        if not record or (not record.explore_items and not record.personas_items):
            res = await compute_and_save_user_recommendations(current_user_id, force=True)
            explore = res.get("explore_items", []) if res else []
            recent_vibe = res.get("recent_vibe_items", []) if res else []
            upcoming = res.get("upcoming_items", {}) if res else {"movies": [], "tv": []}
            personas = res.get("personas_items", []) if res else []
            is_stale = False
            last_gen = datetime.now(timezone.utc).isoformat()
            record = await get_user_recommendations_record(db, current_user_id)
        else:
            explore = record.explore_items
            recent_vibe = getattr(record, "recent_vibe_items", []) or []
            upcoming = record.upcoming_items
            personas = record.personas_items
            is_stale = record.is_stale
            last_gen = record.last_generated_at.isoformat() if record.last_generated_at else None

            if check_is_bloated(explore):
                background_tasks.add_task(cleanup_bloated_user_record, current_user_id)

            now = datetime.now(timezone.utc)
            is_expired = _is_record_expired(record, now)
            up_dict = upcoming if isinstance(upcoming, dict) else {}
            has_upcoming = bool(up_dict.get("movies") or up_dict.get("tv") or up_dict.get("series"))
            vibe_unexpectedly_empty = False
            if bool(seen_ids) and not recent_vibe:
                from app.recommendation.profile_manager import user_has_recent_vibe_activity
                vibe_unexpectedly_empty = await user_has_recent_vibe_activity(db, current_user_id, max_age_days=30.0)
            is_incomplete = bool(seen_ids) and (not explore or vibe_unexpectedly_empty or not has_upcoming)

            if is_incomplete:
                uid_str = str(current_user_id)
                now_mono = time.monotonic()
                if now_mono - _incomplete_heal_timestamps.get(uid_str, 0.0) > 180.0:
                    _incomplete_heal_timestamps[uid_str] = now_mono
                    logger.info(f"[FEED-HEAL] Seção incompleta detectada para {uid_str}; agendando recálculo forçado.")
                    schedule_recommendation_computation(current_user_id, force=True)
                is_stale = True
            elif is_stale or is_expired:
                schedule_recommendation_computation(current_user_id)

        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        etag = generate_recommendations_etag(
            current_user_id, record, seen_ids, section="feed", extra=today_str
        )
        response.headers["ETag"] = etag
        response.headers["Cache-Control"] = RECS_CACHE_HEADER

        if not is_stale and check_etag_match(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers={"ETag": etag, "Cache-Control": RECS_CACHE_HEADER})

        if seen_ids:
            explore = [it for it in explore if not _is_item_seen(it, seen_ids)]
            recent_vibe = [it for it in recent_vibe if not _is_item_seen(it, seen_ids)]
            new_personas = []
            for p in personas:
                p_c = dict(p)
                recs = p_c.get("recommendations", [])
                p_c["recommendations"] = [it for it in recs if not _is_item_seen(it, seen_ids)]
                new_personas.append(p_c)
            personas = new_personas

        up_movies = [it for it in (upcoming.get("movies") or []) if not _is_item_seen(it, seen_ids, fallback_type="movie") and str(it.get("release_date") or "").strip() >= today_str]
        up_tv = [it for it in (upcoming.get("tv") or upcoming.get("series") or []) if not _is_item_seen(it, seen_ids, fallback_type="tv") and str(it.get("first_air_date") or it.get("release_date") or "").strip() >= today_str]

        # Reposição síncrona rápida (< 25ms) se qualquer seção caiu abaixo do mínimo após filtragem de vistos
        explore_below_min = False
        aux_below_min = False
        if record is not None and bool(seen_ids):
            explore, explore_below_min = await ensure_explore_minimum_items(
                db=db,
                user_id=current_user_id,
                record=record,
                explore_items=explore,
                seen_ids=seen_ids,
                target_per_type=EXPLORE_TARGET_PER_TYPE,
                min_per_type=EXPLORE_MIN_PER_TYPE,
            )
            recent_vibe, personas, up_movies, up_tv, aux_below_min = await ensure_auxiliary_sections_minimum(
                db=db,
                user_id=current_user_id,
                record=record,
                explore_items=explore,
                recent_vibe_items=recent_vibe,
                personas_items=personas,
                upcoming_movies=up_movies,
                upcoming_tv=up_tv,
                seen_ids=seen_ids,
            )

        clean_explore = sanitize_recommendation_list(explore)
        clean_recent_vibe = sanitize_recommendation_list(recent_vibe)
        for p in personas:
            if isinstance(p, dict) and p.get("recommendations"):
                sanitize_recommendation_list(p["recommendations"])
        clean_up_movies = sanitize_recommendation_list(up_movies)
        clean_up_tv = sanitize_recommendation_list(up_tv)

        upcoming = {"movies": clean_up_movies, "tv": clean_up_tv, "series": clean_up_tv}

        post_vibe_missing = False
        if bool(seen_ids) and not clean_recent_vibe:
            from app.recommendation.profile_manager import user_has_recent_vibe_activity
            post_vibe_missing = await user_has_recent_vibe_activity(db, current_user_id, max_age_days=30.0)

        if bool(seen_ids) and (not clean_explore or explore_below_min or aux_below_min or post_vibe_missing or not (clean_up_movies or clean_up_tv)):
            uid_str = str(current_user_id)
            now_mono = time.monotonic()
            if now_mono - _incomplete_heal_timestamps.get(uid_str, 0.0) > 180.0:
                _incomplete_heal_timestamps[uid_str] = now_mono
                logger.info(f"[FEED-HEAL] Pós-filtro com seção vazia ou abaixo do mínimo para {uid_str}; agendando recálculo forçado.")
                schedule_recommendation_computation(current_user_id, force=True)
            is_stale = True

        return {
            "explore": clean_explore,
            "recent_vibe": clean_recent_vibe,
            "upcoming": upcoming,
            "personas": personas,
            "is_stale": is_stale,
            "last_generated_at": last_gen
        }
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail='Ocorreu um erro interno ao processar a solicitação.')

@router.post("/recompute")
async def force_recompute_recommendations(
    background_tasks: BackgroundTasks,
    current_user_id: str = Depends(get_current_user_id),
):
    """Dispara um recálculo forçado de recomendações em segundo plano."""
    background_tasks.add_task(compute_and_save_user_recommendations, current_user_id, force=True)
    return {"message": "Recálculo forçado de recomendações iniciado em segundo plano."}


@router.post("/explore/refresh-batch", response_model=Dict[str, Any])
async def refresh_explore_batch_endpoint(
    payload: RefreshExploreBatchRequest,
    current_user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db),
):
    """
    Renova em O(M + K log K) (sem chamadas externas síncronas ao TMDB) o pool de sugestões
    para um tipo de mídia ('movie' ou 'tv') quando o usuário fecha o ciclo de lotes no Explorar.
    """
    mtype = "tv" if payload.media_type == "tv" else "movie"
    safe_limit = max(8, min(40, payload.limit))
    safe_exclude = payload.exclude_ids[:120] if payload.exclude_ids else []
    try:
        return await refresh_explore_media_batch(
            db=db,
            user_id=current_user_id,
            media_type=mtype,
            exclude_ids=safe_exclude,
            limit=safe_limit,
        )
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail="Erro ao gerar novas sugestões.")


async def _persist_media_embedding_bg(
    media_type: str,
    tmdb_id: int,
    candidate_obj: Dict[str, Any],
    emb: List[float],
) -> None:
    """Persiste embedding e overview gerados sob demanda no /score/ sem bloquear a resposta HTTP."""
    if not emb or not tmdb_id:
        return
    try:
        from sqlalchemy.future import select
        from app.core.database import AsyncSessionLocal
        from app.media.models import Media as MediaModel
        from app.recommendation.vector_search import invalidate_vector_cache

        mtype = "tv" if media_type == "tv" else "movie"
        async with AsyncSessionLocal() as session:
            res = await session.execute(
                select(MediaModel).where(MediaModel.tmdb_id == tmdb_id, MediaModel.media_type == mtype)
            )
            existing_m = res.scalars().first()
            if existing_m:
                existing_m.embedding = emb
                if candidate_obj.get("overview") and not getattr(existing_m, "overview", None):
                    existing_m.overview = candidate_obj.get("overview")
                if candidate_obj.get("runtime") and not existing_m.runtime:
                    existing_m.runtime = int(candidate_obj.get("runtime") or 0)
            else:
                new_m = MediaModel(
                    tmdb_id=tmdb_id,
                    media_type=mtype,
                    title=candidate_obj.get("title") or "Mídia",
                    overview=candidate_obj.get("overview"),
                    poster_path=candidate_obj.get("poster_path"),
                    backdrop_path=candidate_obj.get("backdrop_path"),
                    original_language=candidate_obj.get("original_language"),
                    genres=[
                        g if isinstance(g, dict) else {"id": 0, "name": str(g)}
                        for g in (candidate_obj.get("genres") or [])
                    ],
                    directors=candidate_obj.get("crew") or [],
                    main_cast=candidate_obj.get("cast") or [],
                    keywords=candidate_obj.get("keywords_list") or [],
                    runtime=int(candidate_obj.get("runtime") or 0),
                    popularity=float(candidate_obj.get("popularity") or 0.0),
                    vote_average=float(candidate_obj.get("vote_average") or 0.0),
                    vote_count=int(candidate_obj.get("vote_count") or 0),
                    belongs_to_collection=candidate_obj.get("belongs_to_collection"),
                    embedding=emb,
                )
                session.add(new_m)
            await session.commit()
            invalidate_vector_cache()
    except Exception as e:
        logger.debug(f"[SCORE-EMB] Erro ao persistir embedding em background para {media_type}:{tmdb_id}: {e}")


async def _compute_loaded_user_item_score(
    media_type: str,
    tmdb_id: int,
    user: User,
    user_list: List[Any],
    active_personas: List[Dict[str, Any]],
    cand_emb: Optional[List[float]],
    lgbm_ranker: Any,
    tmdb_data: Any = None,
    penalty_ctx: Any = None,
):
    """Calcula a compatibilidade (OmniMatch + LightGBM + DismissPenalty + Raio-X) usando o contexto do usuário já carregado."""
    try:
        if tmdb_data is None:
            if media_type == "movie":
                tmdb_data = await fetch_movie_details(tmdb_id)
            else:
                tmdb_data = await fetch_tv_details(tmdb_id)

        from app.recommendation.orchestrator import build_canonical_candidate_from_details
        candidate_obj = build_canonical_candidate_from_details(tmdb_data, media_type, tmdb_id=tmdb_id)

        # Divergência #1: gera embedding sob demanda quando obra não está no banco local
        if not cand_emb:
            try:
                from app.recommendation.embeddings import build_text_for_embedding, generate_embedding
                emb_text = build_text_for_embedding(candidate_obj)
                generated_emb = await generate_embedding(emb_text)
                if generated_emb:
                    cand_emb = generated_emb
                    try:
                        asyncio.create_task(_persist_media_embedding_bg(media_type, tmdb_id, candidate_obj, generated_emb))
                    except RuntimeError:
                        pass
            except Exception as emb_err:
                logger.debug(f"[SCORE-EMB] Fallback sem embedding para {media_type}:{tmdb_id}: {emb_err}")

        candidate_vector = build_candidate_vector(candidate_obj)

        from app.recommendation.profile_manager import build_leave_one_out_profile_context
        (
            eff_user_vector,
            eff_user_embedding,
            eff_active_personas,
            eff_cand_emb,
            library_context,
        ) = build_leave_one_out_profile_context(
            user_vector=user.feature_vector,
            user_embedding=user.embedding,
            active_personas=active_personas,
            user_list=user_list,
            media_type=media_type,
            tmdb_id=tmdb_id,
            cand_emb=cand_emb,
            candidate_vector=candidate_vector,
        )

        omni = compute_omnimatch_score(
            user_vector=eff_user_vector,
            candidate_vector=candidate_vector,
            user_embedding=eff_user_embedding,
            candidate_embedding=eff_cand_emb,
            active_personas=eff_active_personas,
            vote_average=float(candidate_obj.get("vote_average") or 0.0),
            vote_count=int(candidate_obj.get("vote_count") or 0),
            user_item_count=len(user_list),
            candidate=candidate_obj,
            user_items=user_list,
            include_breakdown=True,
        )

        final_score = omni["match_score"]
        breakdown = omni.get("breakdown")
        try:
            if lgbm_ranker is not None and lgbm_ranker.is_ready():
                final_score = lgbm_ranker.predict_score(
                    user=user,
                    candidate=candidate_obj,
                    cand_emb=eff_cand_emb,
                    base_omnimatch=final_score,
                    user_items=user_list,
                    active_personas=eff_active_personas,
                )
        except Exception:
            pass

        if breakdown is not None and final_score != omni["match_score"]:
            diff = round(float(final_score) - float(omni["match_score"]), 1)
            breakdown["score"] = final_score
            breakdown["net_adjustment"] = round(
                float(final_score) - float(breakdown.get("base_score", omni["match_score"])),
                1,
            )
            if abs(diff) >= 0.5:
                cal_item = {
                    "key": "behavioral_calibration",
                    "label": "Calibração comportamental",
                    "detail": "Ajuste fino baseado nos padrões de interação do seu perfil.",
                    "delta": diff,
                }
                if diff > 0:
                    breakdown.setdefault("boosts", []).append(cal_item)
                else:
                    breakdown.setdefault("restraints", []).insert(0, cal_item)
                    breakdown["restraints"] = breakdown["restraints"][:4]

        # Divergência #3: aplica DismissPenaltyContext (idêntico ao /feed) e explica em restraints
        if penalty_ctx is not None and library_context is None:
            dismiss_pen = float(penalty_ctx.score_penalty(eff_cand_emb, candidate=candidate_obj) or 0.0)
            if dismiss_pen > 0:
                score_before_pen = float(final_score)
                final_score = max(0.0, round(score_before_pen - dismiss_pen, 1))
                actual_delta = round(final_score - score_before_pen, 1)
                if breakdown is not None:
                    breakdown["score"] = final_score
                    breakdown["net_adjustment"] = round(
                        float(final_score) - float(breakdown.get("base_score", omni["match_score"])),
                        1,
                    )
                    if actual_delta < 0:
                        breakdown.setdefault("restraints", []).insert(0, {
                            "key": "dismiss_similarity",
                            "label": "Semelhante a obra dispensada",
                            "detail": "Afinidade temática ou de franquia com um título que você dispensou anteriormente.",
                            "delta": actual_delta,
                        })
                        breakdown["restraints"] = breakdown["restraints"][:4]

        if breakdown is not None and library_context is not None:
            breakdown["is_in_library"] = True
            breakdown["user_status"] = library_context["status"]
            breakdown["user_rating"] = library_context["rating"]
            breakdown["is_leave_one_out"] = library_context["is_leave_one_out"]

        payload = {
            "match_score": final_score,
            "match_tags": omni["match_tags"],
            "is_preliminary": omni.get("is_preliminary", False),
            "is_leave_one_out": bool(library_context and library_context["is_leave_one_out"]),
            "user_status": library_context["status"] if library_context else None,
            "backdrop_path": getattr(tmdb_data, "backdrop_path", None),
            "breakdown": breakdown,
        }
        snapshot = (
            {
                "title": candidate_obj["title"],
                "overview": getattr(tmdb_data, "overview", "") or "",
                "media_type": media_type,
                "genres": candidate_obj["genres"],
                "breakdown": breakdown,
            }
            if breakdown is not None
            else None
        )
        return payload, snapshot
    except Exception:
        # Ignora falhas silenciosamente caso a busca externa ao TMDB não responda
        return {"match_score": 0, "match_tags": [], "breakdown": None}, None


def _build_user_score_fingerprint(
    user: User,
    user_list: List[Any],
    dismissed_records: Optional[List[Any]] = None,
) -> str:
    """Gera uma assinatura determinística do perfil de gosto (incluindo dispensados) para cache seguro de compatibilidade."""
    vec = user.feature_vector or {}
    vec_sig = sorted((str(k), round(float(v), 4)) for k, v in vec.items() if isinstance(v, (int, float)))
    emb = user.embedding or []
    emb_sig = [round(float(x), 4) for x in emb[:16]] if isinstance(emb, list) else []
    clusters_sig = [
        (str(c.get("id", "")), bool(c.get("is_active", True)), round(float(c.get("weight", 0.0) or 0.0), 3))
        for c in (user.taste_clusters or [])
        if isinstance(c, dict)
    ]
    list_sig = sorted(
        (
            str(getattr(it, "media_id", "")),
            str(getattr(it, "status", "")),
            round(float(getattr(it, "rating", 0.0) or 0.0), 2),
            bool(getattr(it, "is_favorite", False)),
            int(getattr(it, "rewatch_count", 0) or 0),
        )
        for it in (user_list or [])
    )
    dismissed_sig = sorted(
        (
            str(getattr(d, "media_type", "") or ""),
            int(getattr(d, "tmdb_id", 0) or 0),
            str(getattr(d, "reason", "") or ""),
        )
        for d in (dismissed_records or [])
    )
    raw = json.dumps(["v3", vec_sig, emb_sig, clusters_sig, list_sig, dismissed_sig], separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


async def _load_score_dismiss_context(
    db: AsyncSession,
    user_id: str,
    user_list: List[Any],
) -> tuple[List[Any], Any]:
    """Carrega registros dispensados e constrói DismissPenaltyContext idêntico ao /feed."""
    try:
        from app.recommendation.service import (
            get_user_dismissed_records,
            build_enriched_dismissed_snapshots,
            DismissPenaltyContext,
        )
        dismissed_records = await get_user_dismissed_records(db, user_id)
        if not dismissed_records:
            return [], None
        dismissed_snapshots = await build_enriched_dismissed_snapshots(db, dismissed_records, user_id=user_id)
        if not dismissed_snapshots:
            return dismissed_records, None
        user_item_snapshots = []
        for it in (user_list or []):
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
            })
        return dismissed_records, DismissPenaltyContext(dismissed_snapshots, user_items=user_item_snapshots)
    except Exception:
        return [], None


async def _compute_item_score_bundle(
    media_type: str,
    tmdb_id: int,
    current_user_id: str,
    db: AsyncSession,
):
    from sqlalchemy.future import select
    user_result = await db.execute(select(User).where(User.id == current_user_id))
    user = user_result.scalars().first()

    if not user or not user.feature_vector:
        return {"match_score": 0, "match_tags": [], "breakdown": None}, None

    user_list = []
    try:
        from app.tracking.services import get_user_list
        user_list = await get_user_list(db, user.id)
    except Exception:
        pass

    dismissed_records, penalty_ctx = await _load_score_dismiss_context(db, current_user_id, user_list)
    profile_fp = _build_user_score_fingerprint(user, user_list, dismissed_records=dismissed_records)
    score_cache_key = f"{current_user_id}:{profile_fp}:{media_type}:{tmdb_id}"
    cached_bundle, is_stale = match_score_cache.get_with_status(score_cache_key)
    if cached_bundle is not None and not is_stale:
        return cached_bundle

    from app.media.models import Media as MediaModel
    local_media = await db.execute(
        select(MediaModel).where(MediaModel.tmdb_id == tmdb_id, MediaModel.media_type == media_type)
    )
    local_media_obj = local_media.scalars().first()
    cand_emb = local_media_obj.embedding if local_media_obj else None

    active_personas = (
        [p for p in user.taste_clusters if p.get("is_active", True)]
        if (user.taste_clusters and len(user.taste_clusters) > 1)
        else []
    )

    lgbm_ranker = None
    try:
        from app.recommendation.ranker import LightGBMRanker
        lgbm_ranker = LightGBMRanker()
    except Exception:
        pass

    bundle = await _compute_loaded_user_item_score(
        media_type=media_type,
        tmdb_id=tmdb_id,
        user=user,
        user_list=user_list,
        active_personas=active_personas,
        cand_emb=cand_emb,
        lgbm_ranker=lgbm_ranker,
        penalty_ctx=penalty_ctx,
    )
    if bundle[0].get("match_score", 0) > 0:
        match_score_cache.set(score_cache_key, bundle)
    return bundle


@router.post("/score/batch")
@limiter.limit("30/minute")
async def get_batch_item_scores(
    request: Request,
    payload: BatchScoreRequest,
    current_user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db),
):
    """
    Calcula em lote o nível de compatibilidade e o Raio-X para múltiplos títulos (ex: aba Indicações de amigos),
    reutilizando cache por assinatura de perfil, consulta única e concorrência controlada no TMDB.
    """
    try:
        if not payload.items:
            return {"scores": {}}

        unique_pairs: List[tuple[str, int]] = []
        seen_pairs = set()
        for item in payload.items:
            if not item.tmdb_id or item.tmdb_id <= 0:
                continue
            normalized_type = "tv" if item.media_type == "tv" else "movie"
            pair = (normalized_type, int(item.tmdb_id))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                unique_pairs.append(pair)
            if len(unique_pairs) >= MAX_BATCH_SCORE_ITEMS:
                break

        if not unique_pairs:
            return {"scores": {}}

        from sqlalchemy import and_, or_
        from sqlalchemy.future import select
        from sqlalchemy.orm import load_only
        from app.media.models import Media as MediaModel

        user_result = await db.execute(select(User).where(User.id == current_user_id))
        user = user_result.scalars().first()
        if not user or not user.feature_vector:
            return {"scores": {}}

        user_list = []
        try:
            from app.tracking.services import get_user_list
            user_list = await get_user_list(db, user.id)
        except Exception:
            pass

        dismissed_records, penalty_ctx = await _load_score_dismiss_context(db, current_user_id, user_list)
        profile_fp = _build_user_score_fingerprint(user, user_list, dismissed_records=dismissed_records)
        scores_map: Dict[str, Any] = {}
        uncached_pairs: List[tuple[str, int]] = []

        for mtype, tid in unique_pairs:
            score_cache_key = f"{current_user_id}:{profile_fp}:{mtype}:{tid}"
            cached_bundle, is_stale = match_score_cache.get_with_status(score_cache_key)
            if cached_bundle is not None and not is_stale:
                item_payload, item_snapshot = cached_bundle
                if item_snapshot and item_snapshot.get("breakdown"):
                    match_breakdown_cache.set(f"{current_user_id}:{mtype}:{tid}", item_snapshot)
                scores_map[f"{mtype}-{tid}"] = item_payload
            else:
                uncached_pairs.append((mtype, tid))

        if not uncached_pairs:
            return {"scores": scores_map, "profile_fingerprint": profile_fp}

        active_personas = (
            [p for p in user.taste_clusters if p.get("is_active", True)]
            if (user.taste_clusters and len(user.taste_clusters) > 1)
            else []
        )

        media_filters = [
            and_(MediaModel.tmdb_id == tid, MediaModel.media_type == mtype)
            for mtype, tid in uncached_pairs
        ]
        media_res = await db.execute(
            select(MediaModel)
            .options(load_only(MediaModel.tmdb_id, MediaModel.media_type, MediaModel.embedding))
            .where(or_(*media_filters))
        )
        embeddings_by_pair = {
            (m.media_type, m.tmdb_id): m.embedding
            for m in media_res.scalars().all()
        }

        lgbm_ranker = None
        try:
            from app.recommendation.ranker import LightGBMRanker
            lgbm_ranker = LightGBMRanker()
        except Exception:
            pass

        semaphore = asyncio.Semaphore(BATCH_TMDB_CONCURRENCY)

        async def _fetch_details(mtype: str, tid: int):
            async with semaphore:
                try:
                    data = await (fetch_movie_details(tid) if mtype == "movie" else fetch_tv_details(tid))
                    return mtype, tid, data
                except Exception:
                    return mtype, tid, None

        fetched_details = await asyncio.gather(
            *(_fetch_details(mtype, tid) for mtype, tid in uncached_pairs)
        )
        details_by_pair = {(mtype, tid): data for mtype, tid, data in fetched_details}

        # Divergência #1 em lote: 1 único generate_embeddings_batch para os itens sem embedding local
        from app.recommendation.orchestrator import build_canonical_candidate_from_details
        missing_emb_items: List[tuple[str, int, Dict[str, Any], str]] = []
        for mtype, tid in uncached_pairs:
            if not embeddings_by_pair.get((mtype, tid)) and details_by_pair.get((mtype, tid)) is not None:
                c_obj = build_canonical_candidate_from_details(details_by_pair[(mtype, tid)], mtype, tmdb_id=tid)
                from app.recommendation.embeddings import build_text_for_embedding
                missing_emb_items.append((mtype, tid, c_obj, build_text_for_embedding(c_obj)))

        if missing_emb_items:
            try:
                from app.recommendation.embeddings import generate_embeddings_batch
                batch_embs = await generate_embeddings_batch([row[3] for row in missing_emb_items])
                for (mtype, tid, c_obj, _), new_emb in zip(missing_emb_items, batch_embs):
                    if new_emb:
                        embeddings_by_pair[(mtype, tid)] = new_emb
                        try:
                            asyncio.create_task(_persist_media_embedding_bg(mtype, tid, c_obj, new_emb))
                        except RuntimeError:
                            pass
            except Exception as batch_err:
                logger.debug(f"[SCORE-BATCH-EMB] Erro no batch de embeddings: {batch_err}")

        async def _score_one(mtype: str, tid: int):
            async with semaphore:
                item_payload, item_snapshot = await _compute_loaded_user_item_score(
                    media_type=mtype,
                    tmdb_id=tid,
                    user=user,
                    user_list=user_list,
                    active_personas=active_personas,
                    cand_emb=embeddings_by_pair.get((mtype, tid)),
                    lgbm_ranker=lgbm_ranker,
                    tmdb_data=details_by_pair.get((mtype, tid)),
                    penalty_ctx=penalty_ctx,
                )
                return mtype, tid, item_payload, item_snapshot

        scored_results = await asyncio.gather(
            *(_score_one(mtype, tid) for mtype, tid in uncached_pairs)
        )

        for mtype, tid, item_payload, item_snapshot in scored_results:
            if item_payload.get("match_score", 0) > 0:
                score_cache_key = f"{current_user_id}:{profile_fp}:{mtype}:{tid}"
                match_score_cache.set(score_cache_key, (item_payload, item_snapshot))
            if item_snapshot and item_snapshot.get("breakdown"):
                cache_key = f"{current_user_id}:{mtype}:{tid}"
                match_breakdown_cache.set(cache_key, item_snapshot)
            scores_map[f"{mtype}-{tid}"] = item_payload

        return {"scores": scores_map, "profile_fingerprint": profile_fp}
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail="Ocorreu um erro interno ao calcular a compatibilidade.")


@router.get("/score/{media_type}/{tmdb_id}")
async def get_item_score(
    media_type: str = Path(...),
    tmdb_id: int = Path(...),
    current_user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    """
    Calculates the match score for a specific item on the details page.
    Includes genres, cast, crew, keywords (Fase 1) and original_language (Fase 2).
    """
    payload, snapshot = await _compute_item_score_bundle(
        media_type=media_type,
        tmdb_id=tmdb_id,
        current_user_id=current_user_id,
        db=db,
    )
    if snapshot and snapshot.get("breakdown"):
        cache_key = f"{current_user_id}:{media_type}:{tmdb_id}"
        match_breakdown_cache.set(cache_key, snapshot)
    return payload


@router.get("/score/{media_type}/{tmdb_id}/insight")
async def get_item_score_insight(
    media_type: str = Path(...),
    tmdb_id: int = Path(...),
    current_user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db),
):
    """
    Gera sob demanda (apenas ao abrir o Raio-X) e com cache TTL de 24h
    um parágrafo editorial curto explicando a compatibilidade com a obra.
    """
    cache_key = f"{current_user_id}:{media_type}:{tmdb_id}"
    snapshot, is_stale = match_breakdown_cache.get_with_status(cache_key)
    if snapshot is None or is_stale or not snapshot.get("breakdown"):
        _, snapshot = await _compute_item_score_bundle(
            media_type=media_type,
            tmdb_id=tmdb_id,
            current_user_id=current_user_id,
            db=db,
        )
        if snapshot and snapshot.get("breakdown"):
            match_breakdown_cache.set(cache_key, snapshot)

    if not snapshot or not snapshot.get("breakdown"):
        return {"insight": None, "source": "unavailable", "cached": False}

    return await generate_match_editorial_insight(
        user_id=current_user_id,
        tmdb_id=tmdb_id,
        media_type=media_type,
        title=snapshot["title"],
        overview=snapshot["overview"],
        genres=snapshot["genres"],
        breakdown=snapshot["breakdown"],
    )

@router.post("/visit/{media_type}/{tmdb_id}")
async def record_visit(
    media_type: str = Path(...),
    tmdb_id: int = Path(...)
):
    """
    Feedback implícito desativado por design:
    Visitas a páginas de detalhes não alteram mais o perfil do usuário
    nem invalidam o cache de recomendações. Mantido como no-op para compatibilidade.
    """
    return {"status": "ok", "recorded": False}

@router.get("/similar-users")
async def get_similar_users(
    current_user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    """
    Fase 5 - Collaborative Filtering (Debug/Metrics):
    Retorna os usuários com perfil de gosto mais similar ao usuário autenticado,
    calculado via NearestNeighbors (distância cosseno) sobre os feature vectors esparsos.
    """
    from app.recommendation.collaborative import find_similar_users
    try:
        similar_users = await find_similar_users(
            db,
            current_user_id,
            n_neighbors=5,
            min_similarity=0.10
        )
        return {
            "user_id": current_user_id,
            "similar_users_count": len(similar_users),
            "similar_users": similar_users
        }
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail='Ocorreu um erro interno ao processar a solicitação.')

@router.post("/events")
async def record_recommendation_events(
    payload: TelemetryBatchRequest,
    current_user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    """
    Coleta eventos de telemetria leve (impressions, clicks, add_to_list, dismiss)
    para alimentar o treino do ranker LambdaMART sem viés de posição (Sub-etapa 6.1 + Ideia 10).
    """
    try:
        import uuid
        from app.recommendation.models import RecommendationInteractionEvent

        u_uuid = uuid.UUID(current_user_id) if isinstance(current_user_id, str) else current_user_id
        events_to_add = []
        for ev in payload.events:
            events_to_add.append(
                RecommendationInteractionEvent(
                    user_id=u_uuid,
                    tmdb_id=ev.tmdb_id,
                    media_type=ev.media_type or "movie",
                    event_type=(ev.event_type or "impression").strip().lower(),
                    carousel_type=ev.carousel_type or "explore",
                    position=ev.position if ev.position is not None else 0,
                    score_presented=ev.score_presented,
                )
            )

        if events_to_add:
            db.add_all(events_to_add)
            # Atualiza braços do Contextual Bandit Beta-Binomial para sinais explícitos/positivos no Explorar
            try:
                feedback_events = [
                    ev for ev in events_to_add
                    if ev.carousel_type == "explore" and ev.event_type in ("click", "add_to_list", "completed_high", "dismiss")
                ]
                if feedback_events:
                    from sqlalchemy.future import select
                    from sqlalchemy.orm.attributes import flag_modified
                    from app.recommendation.models import UserRecommendation
                    from app.recommendation.bandit import update_bandit_arms

                    rec_res = await db.execute(
                        select(UserRecommendation).where(UserRecommendation.user_id == u_uuid)
                    )
                    rec_obj = rec_res.scalars().first()
                    if rec_obj is not None:
                        tag_by_key = {
                            (it.get("media_type", "movie"), it.get("id")): (it.get("match_tags") or [])
                            for it in (rec_obj.explore_items or [])
                            if isinstance(it, dict)
                        }
                        imps = dict(rec_obj.impressions or {})
                        arms = imps.get("_bandit_arms")
                        for ev in feedback_events:
                            tags = tag_by_key.get((ev.media_type, ev.tmdb_id), [])
                            arm = "discovery" if any("Ponte Narrativa" in str(t) for t in tags) else "affinity"
                            arms = update_bandit_arms(arms, arm, ev.event_type)
                        imps["_bandit_arms"] = arms
                        rec_obj.impressions = imps
                        flag_modified(rec_obj, "impressions")
            except Exception as bandit_err:
                logger.debug(f"[BANDIT] Erro ao atualizar _bandit_arms: {bandit_err}")
            await db.commit()

        return {"status": "success", "recorded": len(events_to_add)}
    except Exception as e:
        logger.exception(f"Erro ao registrar eventos de telemetria: {e}")
        raise HTTPException(status_code=500, detail="Erro interno ao registrar eventos de telemetria.")

@router.post("/dismiss")
async def dismiss_recommendation_endpoint(
    payload: DismissRecommendationRequest,
    current_user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    """
    Registra que o usuário não tem interesse na obra.
    Ejeta a obra do carrossel imediatamente e salva a preferência com expiração (snooze de 6-12 meses).
    """
    try:
        item = await dismiss_recommendation(
            db=db,
            user_id=current_user_id,
            tmdb_id=payload.tmdb_id,
            media_type=payload.media_type,
            title=payload.title or "",
            poster_path=payload.poster_path,
            days_snooze=payload.days_snooze or 180
        )

        # Telemetria: registra evento de dismiss (Sub-etapa 6.1)
        try:
            import uuid
            from app.recommendation.models import RecommendationInteractionEvent
            u_uuid = uuid.UUID(current_user_id) if isinstance(current_user_id, str) else current_user_id
            db.add(
                RecommendationInteractionEvent(
                    user_id=u_uuid,
                    tmdb_id=payload.tmdb_id,
                    media_type=payload.media_type or "movie",
                    event_type="dismiss",
                    carousel_type="explore",
                    position=0,
                )
            )
            await db.commit()
        except Exception as te:
            logger.warning(f"Erro ao registrar telemetria de dismiss: {te}")

        recommendations_seen_cache.delete_prefix(str(current_user_id))

        return {
            "status": "success",
            "message": "Recomendação dispensada com sucesso.",
            "tmdb_id": item.tmdb_id,
            "expires_at": item.expires_at.isoformat(),
            "hidden_in_universes": getattr(item, "_hidden_in_universes", []),
        }
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail="Erro ao dispensar recomendação.")

@router.post("/undismiss")
async def undismiss_recommendation_endpoint(
    payload: UndismissRecommendationRequest,
    current_user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    """
    Restaura uma recomendação previamente dispensada.
    """
    try:
        res = await undismiss_recommendation_detailed(
            db=db,
            user_id=current_user_id,
            tmdb_id=payload.tmdb_id,
            media_type=payload.media_type
        )
        recommendations_seen_cache.delete_prefix(str(current_user_id))
        success = bool(res.get("restored"))
        return {
            "status": "success" if success else "not_found",
            "restored": success,
            "tmdb_id": payload.tmdb_id,
            "restored_universes": res.get("restored_universes", []),
            "added_to_library": bool(res.get("added_to_library", False)),
        }
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail="Erro ao restaurar recomendação.")

@router.get("/dismissed")
async def list_dismissed_recommendations_endpoint(
    limit: int = Query(50, ge=1, le=100),
    current_user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    """
    Retorna a lista de obras dispensadas ativas do usuário para a tela de configurações/perfil,
    incluindo os universos seguidos onde cada obra também está ocultada.
    """
    try:
        import uuid
        from sqlalchemy import and_
        from sqlalchemy.future import select
        from app.universes.models import Universe, UserUniverse, UserUniverseIgnoredItem

        items = await get_user_dismissed_records(db, current_user_id, limit=limit)
        hidden_map: dict[tuple[str, int], list[str]] = {}
        tids = [it.tmdb_id for it in items if getattr(it, "tmdb_id", None)]
        if tids:
            try:
                from app.universes.models import UniverseItem
                u_uuid = uuid.UUID(str(current_user_id))
                u_stmt = (
                    select(
                        UserUniverseIgnoredItem.media_type,
                        UserUniverseIgnoredItem.tmdb_id,
                        Universe.name,
                    )
                    .join(Universe, Universe.id == UserUniverseIgnoredItem.universe_id)
                    .where(
                        UserUniverseIgnoredItem.user_id == u_uuid,
                        UserUniverseIgnoredItem.tmdb_id.in_(tids),
                    )
                )
                u_res = await db.execute(u_stmt)
                for mtype, tid, uname in u_res.all():
                    if uname:
                        key = (mtype or "movie", tid)
                        names = hidden_map.setdefault(key, [])
                        if uname not in names:
                            names.append(uname)

                ui_stmt = (
                    select(UniverseItem.media_type, UniverseItem.tmdb_id, Universe.name)
                    .join(Universe, Universe.id == UniverseItem.universe_id)
                    .where(UniverseItem.tmdb_id.in_(tids))
                )
                ui_res = await db.execute(ui_stmt)
                for mtype, tid, uname in ui_res.all():
                    if uname:
                        key = (mtype or "movie", tid)
                        names = hidden_map.setdefault(key, [])
                        if uname not in names:
                            names.append(uname)
            except Exception as ue:
                logger.warning(f"Falha ao carregar universos ocultos para /dismissed: {ue}")

        return [
            {
                "id": str(it.id),
                "tmdb_id": it.tmdb_id,
                "media_type": it.media_type,
                "title": it.title,
                "poster_path": it.poster_path,
                "expires_at": it.expires_at.isoformat(),
                "created_at": it.created_at.isoformat(),
                "hidden_in_universes": hidden_map.get((it.media_type or "movie", it.tmdb_id), []),
            }
            for it in items
        ]
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail="Erro ao listar recomendações dispensadas.")

@router.get("/together")
async def get_together_recommendations_endpoint(
    friend_id: str = Query(..., description="ID do amigo com quem fazer o match"),
    unseen_mode: str = Query("one", description="'one' (inédito para pelo menos 1) ou 'both' (inédito para ambos)"),
    media_type: str = Query("all", description="'all', 'movie' ou 'tv'"),
    genre_id: Optional[int] = Query(None, description="ID do gênero TMDB para filtrar"),
    min_vote_average: Optional[float] = Query(None, ge=0.0, le=10.0, description="Nota mínima TMDB"),
    limit: int = Query(30, ge=1, le=100),
    current_user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    """
    Gera recomendações conjuntas ('Assistir Juntos') combinando os gostos
    do usuário autenticado e do amigo especificado.
    """
    try:
        import uuid
        u_uuid = uuid.UUID(current_user_id) if isinstance(current_user_id, str) else current_user_id
        f_uuid = uuid.UUID(friend_id) if isinstance(friend_id, str) else friend_id

        from app.recommendation.together_service import get_together_recommendations
        return await get_together_recommendations(
            db=db,
            current_user_id=u_uuid,
            friend_id=f_uuid,
            unseen_mode=unseen_mode,
            media_type=media_type,
            genre_id=genre_id,
            min_vote_average=min_vote_average,
            limit=limit,
        )
    except HTTPException:
        raise
    except ValueError:
        raise HTTPException(status_code=400, detail="ID de amigo inválido.")
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail="Erro interno ao gerar recomendações em dupla.")

