from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from sqlalchemy.orm import selectinload, load_only, joinedload, contains_eager
from sqlalchemy import text, update, func, case, or_, and_
from fastapi import BackgroundTasks
import logging
import uuid
from typing import Optional
from datetime import datetime, timezone, timedelta
import asyncio
import math

logger = logging.getLogger(__name__)

from app.tracking.models import UserListItem, UserEpisodeProgress
from app.tracking.schemas import UserListItemCreate, UserListItemUpdate, UserEpisodeProgressCreate
from app.friends.models import FriendRecommendation
from app.media.services import get_media_by_tmdb_id, create_media
from app.media.schemas import MediaCreate
from app.media.models import Media
from app.core.cache import tv_status_cache, stats_cache, details_cache

_tv_status_semaphore = asyncio.Semaphore(4)

async def _resolve_tv_season_status(tmdb_id: int, next_season: int, next_ep_num: int, cache_key: str):
    """Consulta temporadas com concorrência controlada, realizando rollover automático de temporada (ex: fim da S1 -> S2 E1)."""
    from fastapi import HTTPException
    from app.core.utils import is_date_released
    from app.details.services import fetch_season_details

    async with _tv_status_semaphore:
        try:
            season_details = await fetch_season_details(tmdb_id, next_season)
            episodes = season_details.episodes or []
        except HTTPException as exc:
            if exc.status_code == 404:
                tv_status_cache.set(cache_key, {"is_up_to_date": True, "next_episode": None})
                return True, None
            raise

        max_ep_in_season = max((getattr(e, "episode_number", 0) or 0 for e in episodes), default=len(episodes))
        if episodes and next_ep_num > max_ep_in_season:
            next_season += 1
            next_ep_num = 1
            try:
                season_details = await fetch_season_details(tmdb_id, next_season)
                episodes = season_details.episodes or []
            except HTTPException as exc:
                if exc.status_code == 404:
                    tv_status_cache.set(cache_key, {"is_up_to_date": True, "next_episode": None})
                    return True, None
                raise

        ep_data = next((e for e in episodes if getattr(e, "episode_number", None) == next_ep_num), None)
        if not ep_data:
            tv_status_cache.set(cache_key, {"is_up_to_date": True, "next_episode": None})
            return True, None

        is_released = is_date_released(ep_data.air_date)
        next_ep_dict = {
            "season_number": next_season,
            "episode_number": next_ep_num,
            "name": getattr(ep_data, "name", None) or f"Episódio {next_ep_num}",
            "air_date": ep_data.air_date,
            "is_released": is_released,
        }
        is_up = not is_released
        tv_status_cache.set(cache_key, {"is_up_to_date": is_up, "next_episode": next_ep_dict})
        return is_up, next_ep_dict


async def _warm_tv_status_in_background(tmdb_id: int, next_season: int, next_ep_num: int, cache_key: str):
    """Atualiza o cache de status e episódios de TV em background sem bloquear requisições HTTP."""
    try:
        await _resolve_tv_season_status(tmdb_id, next_season, next_ep_num, cache_key)
    except Exception as e:
        logger.debug(f"_warm_tv_status_in_background failed for {tmdb_id}: {e}")


async def determine_tv_next_episode_status(
    tmdb_id: int,
    progress_list: Optional[list] = None,
    max_season: int = 0,
    max_ep: int = 0,
):
    """
    Retorna (is_up_to_date, next_episode_dict) para uma série de TV.
    - is_up_to_date é True quando todos os episódios já lançados foram assistidos ou o próximo ainda não estreou.
    - Lida com troca automática de temporada (ex: último episódio da S1 assistido -> aponta para S2 E1 se já existir).
    - Nunca retorna falso negativo (is_up_to_date=False sem verificação): em caso de timeout de rede, retorna (None, None).
    """
    if progress_list:
        for ep in progress_list:
            s = getattr(ep, "season_number", 0)
            e = getattr(ep, "episode_number", 0)
            if s > max_season:
                max_season = s
                max_ep = e
            elif s == max_season and e > max_ep:
                max_ep = e

    cache_key = f"tv_status:{tmdb_id}:{max_season}:{max_ep}"
    cached_data, is_stale = tv_status_cache.get_with_status(cache_key)
    if cached_data is not None and not is_stale:
        from app.core.utils import is_date_released
        next_ep = cached_data.get("next_episode")
        if next_ep and isinstance(next_ep, dict) and next_ep.get("air_date"):
            # Recalcula dinamicamente se o episódio já estreou em relação à data civil de hoje do servidor
            is_rel = is_date_released(next_ep["air_date"])
            next_ep_copy = dict(next_ep)
            next_ep_copy["is_released"] = is_rel
            is_up = not is_rel
            return is_up, next_ep_copy
        return cached_data.get("is_up_to_date"), next_ep

    next_season = max_season if max_season > 0 else 1
    next_ep_num = (max_ep + 1) if max_season > 0 else 1

    # 1. Fast-path em memória (< 1ms) quando a temporada já está em details_cache
    season_cache_key = f"details:tv:{tmdb_id}:season:{next_season}"
    season_cached_data, season_is_stale = details_cache.get_with_status(season_cache_key)
    if season_cached_data and not season_is_stale and isinstance(season_cached_data.get("episodes"), list):
        try:
            from app.core.utils import is_date_released
            episodes = season_cached_data.get("episodes", [])
            max_ep_in_season = max((e.get("episode_number", 0) or 0 for e in episodes), default=len(episodes))
            can_resolve_from_mem = True

            if episodes and next_ep_num > max_ep_in_season:
                next_season = next_season + 1
                next_ep_num = 1
                next_season_key = f"details:tv:{tmdb_id}:season:{next_season}"
                next_season_cached, next_season_is_stale = details_cache.get_with_status(next_season_key)
                if next_season_cached is not None and not next_season_is_stale and isinstance(next_season_cached.get("episodes"), list):
                    episodes = next_season_cached.get("episodes", [])
                else:
                    # A próxima temporada não está em memória ainda: já avança next_season e consulta direto a nova temporada!
                    can_resolve_from_mem = False

            if can_resolve_from_mem:
                ep_data = next((e for e in episodes if e.get("episode_number") == next_ep_num), None)
                if not ep_data:
                    tv_status_cache.set(cache_key, {"is_up_to_date": True, "next_episode": None})
                    return True, None

                air_date = ep_data.get("air_date")
                is_released = is_date_released(air_date)
                next_ep_dict = {
                    "season_number": next_season,
                    "episode_number": next_ep_num,
                    "name": ep_data.get("name") or f"Episódio {next_ep_num}",
                    "air_date": air_date,
                    "is_released": is_released,
                }
                is_up = not is_released
                tv_status_cache.set(cache_key, {"is_up_to_date": is_up, "next_episode": next_ep_dict})
                return is_up, next_ep_dict
        except Exception:
            pass

    # 2. Consulta real controlada por semáforo com timeout curto (2.5s) para nunca mentir is_up_to_date=False
    try:
        return await asyncio.wait_for(
            _resolve_tv_season_status(tmdb_id, next_season, next_ep_num, cache_key),
            timeout=2.5,
        )
    except Exception:
        # Se o TMDB demorar, agenda aquecimento em background e retorna None (não verificado) sem poluir cache
        try:
            asyncio.create_task(_warm_tv_status_in_background(tmdb_id, next_season, next_ep_num, cache_key))
        except Exception:
            pass
        return None, None

def invalidate_user_stats_cache(user_id: str):
    """Invalida o cache de estatísticas do usuário marcando como stale para o SWR funcionar e agenda recomputação em background."""
    uid_str = str(user_id)
    stats_cache.invalidate_prefix(f"stats:{uid_str}")
    schedule_user_stats_recompute(uid_str, debounce_seconds=3.0)

VALID_MY_LIST_SORTS = {
    "recent",
    "rating_desc",
    "rating_asc",
    "release_date_desc",
    "release_date_asc",
    "title_asc",
    "title_desc",
}


def _build_my_list_order_by(sort_by: Optional[str]):
    """Constrói as cláusulas ORDER BY SQL para todas as ordenações suportadas em /my-list."""
    sort_key = sort_by if sort_by in VALID_MY_LIST_SORTS else "recent"

    if sort_key == "rating_desc":
        unrated_flag = case(
            (or_(UserListItem.rating.is_(None), UserListItem.rating <= 0), 1),
            else_=0,
        )
        return [
            unrated_flag.asc(),
            UserListItem.rating.desc().nullslast(),
            func.lower(Media.title).asc(),
            UserListItem.created_at.desc().nullslast(),
            UserListItem.id.desc(),
        ]
    if sort_key == "rating_asc":
        unrated_flag = case(
            (or_(UserListItem.rating.is_(None), UserListItem.rating <= 0), 1),
            else_=0,
        )
        return [
            unrated_flag.asc(),
            UserListItem.rating.asc().nullslast(),
            func.lower(Media.title).asc(),
            UserListItem.created_at.desc().nullslast(),
            UserListItem.id.desc(),
        ]
    if sort_key == "release_date_desc":
        missing_date_flag = case(
            (or_(Media.release_date.is_(None), Media.release_date == ""), 1),
            else_=0,
        )
        return [
            missing_date_flag.asc(),
            Media.release_date.desc().nullslast(),
            func.lower(Media.title).asc(),
            UserListItem.created_at.desc().nullslast(),
            UserListItem.id.desc(),
        ]
    if sort_key == "release_date_asc":
        missing_date_flag = case(
            (or_(Media.release_date.is_(None), Media.release_date == ""), 1),
            else_=0,
        )
        return [
            missing_date_flag.asc(),
            Media.release_date.asc().nullslast(),
            func.lower(Media.title).asc(),
            UserListItem.created_at.desc().nullslast(),
            UserListItem.id.desc(),
        ]
    if sort_key == "title_asc":
        return [
            func.lower(Media.title).asc(),
            UserListItem.created_at.desc().nullslast(),
            UserListItem.id.desc(),
        ]
    if sort_key == "title_desc":
        return [
            func.lower(Media.title).desc(),
            UserListItem.created_at.desc().nullslast(),
            UserListItem.id.desc(),
        ]

    # Padrão: "recent" (Recém Adicionados na lista do usuário)
    return [
        UserListItem.created_at.desc().nullslast(),
        UserListItem.id.desc(),
    ]


def _autocorrect_release_statuses(items: list):
    """Autocorreção transparente de status upcoming / plan_to_watch em memória + persistência em background."""
    from app.core.utils import is_date_released

    items_to_persist = []
    for item in items:
        media = item.media
        if not media or not media.release_date:
            continue

        if item.status in ["upcoming", "plan_to_watch"]:
            is_released = is_date_released(media.release_date)
            if is_released and item.status == "upcoming":
                item.status = "plan_to_watch"
                items_to_persist.append((item.id, "plan_to_watch"))
            elif not is_released and item.status == "plan_to_watch":
                item.status = "upcoming"
                items_to_persist.append((item.id, "upcoming"))

    if items_to_persist:
        from app.core.database import AsyncSessionLocal

        async def _persist_status_corrections(records):
            try:
                async with AsyncSessionLocal() as session:
                    for item_id, new_status in records:
                        await session.execute(
                            update(UserListItem)
                            .where(UserListItem.id == item_id)
                            .values(status=new_status)
                        )
                    await session.commit()
            except Exception as e:
                logger.warning(f"Erro ao persistir correções de status em background: {e}")

        try:
            asyncio.create_task(_persist_status_corrections(items_to_persist))
        except RuntimeError:
            pass


async def _enrich_tv_watching_items(db: AsyncSession, items: list):
    """Determina o status de 'em dia' e próximo episódio APENAS para séries em watching."""
    tv_watching_items = [
        item for item in items
        if item.media and item.media.media_type == "tv" and item.status == "watching"
    ]

    if not tv_watching_items:
        return

    item_ids = [item.id for item in tv_watching_items]
    prog_stmt = (
        select(
            UserEpisodeProgress.user_list_item_id,
            UserEpisodeProgress.season_number,
            UserEpisodeProgress.episode_number,
        )
        .where(UserEpisodeProgress.user_list_item_id.in_(item_ids))
        .distinct(UserEpisodeProgress.user_list_item_id)
        .order_by(
            UserEpisodeProgress.user_list_item_id,
            UserEpisodeProgress.season_number.desc(),
            UserEpisodeProgress.episode_number.desc(),
        )
    )
    prog_result = await db.execute(prog_stmt)
    prog_map = {row[0]: (row[1], row[2]) for row in prog_result.all()}

    tv_watching_tasks = [
        determine_tv_next_episode_status(
            item.media.tmdb_id,
            max_season=prog_map.get(item.id, (0, 0))[0],
            max_ep=prog_map.get(item.id, (0, 0))[1],
        )
        for item in tv_watching_items
    ]
    results = await asyncio.gather(*tv_watching_tasks, return_exceptions=True)
    for item, res in zip(tv_watching_items, results):
        if isinstance(res, tuple) and len(res) == 2:
            is_up_to_date, next_ep_dict = res
            item.is_up_to_date = is_up_to_date
            item.next_episode = next_ep_dict


async def get_user_list(
    db: AsyncSession,
    user_id: str,
    status_filter: Optional[str] = None,
    sort_by: str = "recent",
):
    target_uuid = user_id if isinstance(user_id, uuid.UUID) else uuid.UUID(str(user_id))
    # Carrega a lista com media em um único INNER JOIN ordenado diretamente no SQL
    query = (
        select(UserListItem)
        .join(UserListItem.media)
        .where(UserListItem.user_id == target_uuid)
        .options(contains_eager(UserListItem.media))
    )
    if status_filter:
        statuses = [s.strip() for s in status_filter.split(",") if s.strip()]
        if len(statuses) == 1:
            query = query.where(UserListItem.status == statuses[0])
        elif len(statuses) > 1:
            query = query.where(UserListItem.status.in_(statuses))

    query = query.order_by(*_build_my_list_order_by(sort_by))

    result = await db.execute(query)
    items = list(result.scalars().unique().all())

    _autocorrect_release_statuses(items)
    await _enrich_tv_watching_items(db, items)

    return items


async def get_user_list_paginated(
    db: AsyncSession,
    user_id: str,
    page: int = 1,
    page_size: int = 24,
    sort_by: str = "recent",
    media_type: Optional[str] = None,
    status_filter: Optional[str] = None,
    favorites: bool = False,
    rating_filter: Optional[str] = None,
    progress_filter: Optional[str] = None,
    search: Optional[str] = None,
):
    target_uuid = user_id if isinstance(user_id, uuid.UUID) else uuid.UUID(str(user_id))
    page = max(1, page)
    page_size = max(1, min(page_size, 100))
    sort_key = sort_by if sort_by in VALID_MY_LIST_SORTS else "recent"

    normalized_media_type = media_type if media_type in ("movie", "tv") else None
    normalized_status = (
        status_filter
        if status_filter in ("plan_to_watch", "watching", "completed", "dropped", "upcoming")
        else None
    )
    normalized_rating = rating_filter if rating_filter in ("rated", "unrated") else None
    normalized_progress = progress_filter if progress_filter in ("up_to_date", "pending") else None
    normalized_search = search.strip() if search and search.strip() else None

    # Filtros base (media_type + search) usados para calcular contadores de status da toolbar
    base_conditions = [UserListItem.user_id == target_uuid]
    if normalized_media_type:
        base_conditions.append(Media.media_type == normalized_media_type)
    if normalized_search:
        base_conditions.append(Media.title.ilike(f"%{normalized_search}%"))

    # Agregação única em SQL para contadores da toolbar (status + favoritos)
    counts_stmt = (
        select(
            func.count(UserListItem.id).label("all_count"),
            func.coalesce(func.sum(case((UserListItem.status == "plan_to_watch", 1), else_=0)), 0).label("plan_to_watch"),
            func.coalesce(func.sum(case((UserListItem.status == "upcoming", 1), else_=0)), 0).label("upcoming"),
            func.coalesce(func.sum(case((UserListItem.status == "watching", 1), else_=0)), 0).label("watching"),
            func.coalesce(func.sum(case((UserListItem.status == "completed", 1), else_=0)), 0).label("completed"),
            func.coalesce(func.sum(case((UserListItem.status == "dropped", 1), else_=0)), 0).label("dropped"),
            func.coalesce(func.sum(case((UserListItem.is_favorite.is_(True), 1), else_=0)), 0).label("favorites"),
        )
        .select_from(UserListItem)
        .join(UserListItem.media)
        .where(*base_conditions)
    )
    counts_row = (await db.execute(counts_stmt)).one()

    # Sub-contadores (rated/unrated/has_series) respeitando o status ativo (quando houver)
    sub_conditions = list(base_conditions)
    if normalized_status:
        sub_conditions.append(UserListItem.status == normalized_status)

    sub_counts_stmt = (
        select(
            func.count(UserListItem.id).label("base_total"),
            func.coalesce(
                func.sum(case((and_(UserListItem.rating.isnot(None), UserListItem.rating > 0), 1), else_=0)),
                0,
            ).label("rated"),
            func.coalesce(
                func.sum(case((or_(UserListItem.rating.is_(None), UserListItem.rating <= 0), 1), else_=0)),
                0,
            ).label("unrated"),
            func.coalesce(
                func.sum(case((Media.media_type == "tv", 1), else_=0)),
                0,
            ).label("tv_count"),
        )
        .select_from(UserListItem)
        .join(UserListItem.media)
        .where(*sub_conditions)
    )
    sub_row = (await db.execute(sub_counts_stmt)).one()

    counts = {
        "all": int(counts_row.all_count or 0),
        "plan_to_watch": int(counts_row.plan_to_watch or 0),
        "upcoming": int(counts_row.upcoming or 0),
        "watching": int(counts_row.watching or 0),
        "completed": int(counts_row.completed or 0),
        "dropped": int(counts_row.dropped or 0),
        "favorites": int(counts_row.favorites or 0),
        "base_total": int(sub_row.base_total or 0),
        "rated": int(sub_row.rated or 0),
        "unrated": int(sub_row.unrated or 0),
        "up_to_date": 0,
        "pending": 0,
        "has_series": int(sub_row.tv_count or 0) > 0,
    }

    # Condições completas da consulta de itens
    item_conditions = list(sub_conditions)
    if favorites:
        item_conditions.append(UserListItem.is_favorite.is_(True))
    if normalized_rating == "rated":
        item_conditions.append(and_(UserListItem.rating.isnot(None), UserListItem.rating > 0))
    elif normalized_rating == "unrated":
        item_conditions.append(or_(UserListItem.rating.is_(None), UserListItem.rating <= 0))

    order_clauses = _build_my_list_order_by(sort_key)

    # Caso B: filtro de progresso de séries ('up_to_date' ou 'pending') depende do cálculo dinâmico de próximo episódio
    if normalized_progress in ("up_to_date", "pending"):
        tv_conditions = list(item_conditions)
        if not normalized_media_type:
            tv_conditions.append(Media.media_type == "tv")
        elif normalized_media_type != "tv":
            return {
                "items": [],
                "total": 0,
                "page": page,
                "page_size": page_size,
                "total_pages": 0,
                "has_more": False,
                "sort_by": sort_key,
                "counts": counts,
            }

        all_tv_stmt = (
            select(UserListItem)
            .join(UserListItem.media)
            .where(*tv_conditions)
            .options(contains_eager(UserListItem.media))
            .order_by(*order_clauses)
        )
        all_tv_items = list((await db.execute(all_tv_stmt)).scalars().unique().all())
        await _enrich_tv_watching_items(db, all_tv_items)

        counts["up_to_date"] = sum(1 for it in all_tv_items if it.is_up_to_date is True)
        counts["pending"] = sum(1 for it in all_tv_items if it.is_up_to_date is False)

        if normalized_progress == "up_to_date":
            filtered_items = [it for it in all_tv_items if it.is_up_to_date is True]
        else:
            filtered_items = [it for it in all_tv_items if it.is_up_to_date is False]

        total = len(filtered_items)
        offset = (page - 1) * page_size
        page_items = filtered_items[offset : offset + page_size]
        total_pages = math.ceil(total / page_size) if total > 0 else 0
        return {
            "items": page_items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "has_more": (offset + len(page_items)) < total,
            "sort_by": sort_key,
            "counts": counts,
        }

    # Caso A: paginação 100% em SQL com LIMIT/OFFSET
    total_stmt = (
        select(func.count(UserListItem.id))
        .select_from(UserListItem)
        .join(UserListItem.media)
        .where(*item_conditions)
    )
    total = int((await db.execute(total_stmt)).scalar() or 0)

    offset = (page - 1) * page_size
    items_stmt = (
        select(UserListItem)
        .join(UserListItem.media)
        .where(*item_conditions)
        .options(contains_eager(UserListItem.media))
        .order_by(*order_clauses)
        .offset(offset)
        .limit(page_size)
    )
    page_items = list((await db.execute(items_stmt)).scalars().unique().all())

    _autocorrect_release_statuses(page_items)
    await _enrich_tv_watching_items(db, page_items)

    # Quando o usuário está na aba 'watching' e há séries, calcula contadores de 'Em dia' / 'Novos eps'
    if normalized_status == "watching" and counts["has_series"]:
        watching_tv_in_page = [
            it for it in page_items if it.media and it.media.media_type == "tv"
        ]
        if page == 1 and len(watching_tv_in_page) == int(sub_row.tv_count or 0):
            counts["up_to_date"] = sum(1 for it in watching_tv_in_page if it.is_up_to_date is True)
            counts["pending"] = sum(1 for it in watching_tv_in_page if it.is_up_to_date is False)
        elif page == 1:
            tv_watch_stmt = (
                select(UserListItem)
                .join(UserListItem.media)
                .where(*sub_conditions, Media.media_type == "tv")
                .options(contains_eager(UserListItem.media))
            )
            all_watching_tv = list((await db.execute(tv_watch_stmt)).scalars().unique().all())
            await _enrich_tv_watching_items(db, all_watching_tv)
            counts["up_to_date"] = sum(1 for it in all_watching_tv if it.is_up_to_date is True)
            counts["pending"] = sum(1 for it in all_watching_tv if it.is_up_to_date is False)

    total_pages = math.ceil(total / page_size) if total > 0 else 0
    return {
        "items": page_items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "has_more": (offset + len(page_items)) < total,
        "sort_by": sort_key,
        "counts": counts,
    }

async def _clear_hidden_records_sync(
    db: AsyncSession,
    user_uuid: uuid.UUID,
    tmdb_id: int,
    media_type: str,
) -> bool:
    """Remove imediatamente registros de oculto/dispensa quando o usuário adiciona a obra manualmente."""
    try:
        from app.core.config import settings
        if not settings.HIDDEN_SYNC_ENABLED:
            return False
        from sqlalchemy import delete as sql_delete
        from app.recommendation.models import UserDismissedRecommendation
        from app.universes.models import UserUniverseIgnoredItem

        mtype = media_type or "movie"
        r1 = await db.execute(
            sql_delete(UserDismissedRecommendation).where(
                UserDismissedRecommendation.user_id == user_uuid,
                UserDismissedRecommendation.tmdb_id == tmdb_id,
                UserDismissedRecommendation.media_type == mtype,
            )
        )
        r2 = await db.execute(
            sql_delete(UserUniverseIgnoredItem).where(
                UserUniverseIgnoredItem.user_id == user_uuid,
                UserUniverseIgnoredItem.tmdb_id == tmdb_id,
                UserUniverseIgnoredItem.media_type == mtype,
            )
        )
        return bool((getattr(r1, "rowcount", 0) or 0) > 0 or (getattr(r2, "rowcount", 0) or 0) > 0)
    except Exception as e:
        logger.warning(f"Erro ao limpar registros ocultos na adição manual de {tmdb_id}: {e}")
        return False


async def _accept_pending_friend_recommendations(
    db: AsyncSession,
    user_uuid: uuid.UUID,
    tmdb_id: int,
    media_type: str,
) -> int:
    """Marca indicações pendentes recebidas para esta mídia como aceitas ao adicioná-la à lista."""
    res = await db.execute(
        update(FriendRecommendation)
        .where(
            FriendRecommendation.recipient_id == user_uuid,
            FriendRecommendation.tmdb_id == tmdb_id,
            FriendRecommendation.media_type == media_type,
            FriendRecommendation.status == "pending",
        )
        .values(status="accepted")
    )
    return res.rowcount or 0


async def add_to_list(db: AsyncSession, user_id: str, item: UserListItemCreate, background_tasks: Optional[BackgroundTasks] = None):
    media = await get_media_by_tmdb_id(db, item.tmdb_id)
    if not media:
        title = item.title
        poster_path = item.poster_path
        backdrop_path = item.backdrop_path
        release_date = item.release_date
        runtime = 0
        genres = item.genres or []
        
        # Se não mandou do front, busca do TMDB
        directors = item.directors or []
        main_cast = item.main_cast or []
        keywords = []
        original_language = None
        # Fase 4: person_ids (inicializado aqui caso o fetch seja pulado)
        cast_ids = []
        crew_ids = []
        
        collection_tmdb_id = None
        collection_name = None
        
        if not title or not runtime or not genres or not directors or not main_cast or not release_date:
            from app.details.services import fetch_movie_details, fetch_tv_details
            try:
                if item.media_type == "movie":
                    tmdb_data = await fetch_movie_details(item.tmdb_id)
                    title = title or tmdb_data.title
                    poster_path = poster_path or tmdb_data.poster_path
                    backdrop_path = backdrop_path or tmdb_data.backdrop_path
                    runtime = tmdb_data.runtime or 0
                    original_language = tmdb_data.original_language or None
                    release_date = release_date or tmdb_data.release_date
                    if hasattr(tmdb_data, 'belongs_to_collection') and tmdb_data.belongs_to_collection:
                        collection_tmdb_id = tmdb_data.belongs_to_collection.id
                        collection_name = tmdb_data.belongs_to_collection.name
                    else:
                        collection_tmdb_id = 0
                    if not genres and tmdb_data.genres:
                        genres = [{"id": g.id, "name": g.name} for g in tmdb_data.genres]
                    if not directors and tmdb_data.credits and tmdb_data.credits.crew:
                        directors = [
                            c.name
                            for c in tmdb_data.credits.crew
                            if getattr(c, "job", "") in ("Director", "Creator", "Series Director")
                        ]
                    if not main_cast and tmdb_data.credits and tmdb_data.credits.cast:
                        main_cast = [c.name for c in tmdb_data.credits.cast]
                    if hasattr(tmdb_data, 'keywords') and tmdb_data.keywords:
                        keywords = tmdb_data.keywords
                    # Fase 4: salvar person_ids estruturados
                    cast_ids = tmdb_data.cast_ids or []
                    crew_ids = tmdb_data.crew_ids or []
                else:
                    tmdb_data = await fetch_tv_details(item.tmdb_id)
                    title = title or tmdb_data.title
                    poster_path = poster_path or tmdb_data.poster_path
                    backdrop_path = backdrop_path or tmdb_data.backdrop_path
                    original_language = tmdb_data.original_language or None
                    release_date = release_date or tmdb_data.first_air_date
                    
                    if tmdb_data.episode_run_time and len(tmdb_data.episode_run_time) > 0:
                        runtime = tmdb_data.episode_run_time[0]
                    else:
                        runtime = 45 # Default estimate for TV shows
                        
                    if not genres and tmdb_data.genres:
                        genres = [{"id": g.id, "name": g.name} for g in tmdb_data.genres]
                    if not directors and tmdb_data.credits and tmdb_data.credits.crew:
                        directors = [
                            c.name
                            for c in tmdb_data.credits.crew
                            if getattr(c, "job", "") in ("Director", "Creator", "Series Director")
                        ]
                    if not main_cast and tmdb_data.credits and tmdb_data.credits.cast:
                        main_cast = [c.name for c in tmdb_data.credits.cast]
                    if hasattr(tmdb_data, 'keywords') and tmdb_data.keywords:
                        keywords = tmdb_data.keywords
                    # Fase 4: salvar person_ids estruturados
                    cast_ids = tmdb_data.cast_ids or []
                    crew_ids = tmdb_data.crew_ids or []
            except Exception:
                title = title or "Desconhecido"

        # Metadados preparados para geração assíncrona de embedding em background
        media_create = MediaCreate(
            tmdb_id=item.tmdb_id,
            media_type=item.media_type,
            title=title,
            poster_path=poster_path,
            backdrop_path=backdrop_path,
            original_language=original_language,
            genres=genres,
            directors=directors,
            main_cast=main_cast,
            keywords=keywords,
            cast_ids=cast_ids if cast_ids else None,
            crew_ids=crew_ids if crew_ids else None,
            embedding=None,  # Gerado em background sem bloquear o POST
            release_date=release_date,
            runtime=runtime,
            collection_tmdb_id=collection_tmdb_id,
            collection_name=collection_name
        )
        media = await create_media(db, media_create)
    else:
        # Se a mídia já existe no banco mas não tem poster_path, preenche
        if not media.poster_path and item.poster_path:
            media.poster_path = item.poster_path
            if not media.backdrop_path and item.backdrop_path:
                media.backdrop_path = item.backdrop_path
            await db.commit()
            await db.refresh(media)
        elif not media.poster_path:
            from app.details.services import fetch_movie_details, fetch_tv_details
            try:
                if item.media_type == "movie":
                    tmdb_data = await fetch_movie_details(item.tmdb_id)
                else:
                    tmdb_data = await fetch_tv_details(item.tmdb_id)
                if tmdb_data and tmdb_data.poster_path:
                    media.poster_path = tmdb_data.poster_path
                    if not media.backdrop_path and tmdb_data.backdrop_path:
                        media.backdrop_path = tmdb_data.backdrop_path
                    await db.commit()
                    await db.refresh(media)
            except Exception:
                pass

        if not media.release_date:
            from app.details.services import fetch_movie_details, fetch_tv_details
            try:
                if media.media_type == "movie":
                    tmdb_data = await fetch_movie_details(media.tmdb_id)
                    media.release_date = tmdb_data.release_date
                else:
                    tmdb_data = await fetch_tv_details(media.tmdb_id)
                    media.release_date = tmdb_data.first_air_date
                if media.release_date:
                    await db.commit()
                    await db.refresh(media)
            except Exception:
                pass

        if media.media_type == "movie" and media.collection_tmdb_id is None:
            from app.details.services import fetch_movie_details
            try:
                tmdb_data = await fetch_movie_details(media.tmdb_id)
                if tmdb_data and getattr(tmdb_data, "belongs_to_collection", None):
                    media.collection_tmdb_id = tmdb_data.belongs_to_collection.id
                    media.collection_name = tmdb_data.belongs_to_collection.name
                else:
                    media.collection_tmdb_id = 0
                await db.commit()
                await db.refresh(media)
            except Exception:
                pass

        if getattr(media, "content_tier", None) is None:
            from app.recommendation.content_tier import classify_content
            fmt, tier = classify_content(media)
            media.content_format = fmt
            media.content_tier = tier
            await db.commit()
            await db.refresh(media)

    # Determinação e validação de status para títulos não lançados
    from app.core.utils import is_date_released
    from fastapi import HTTPException
    
    rel_date = media.release_date or item.release_date
    is_released = is_date_released(rel_date)
    
    final_status = item.status or "plan_to_watch"
    if not is_released:
        if final_status in ["completed", "watching"]:
            raise HTTPException(
                status_code=400,
                detail="Títulos que ainda não estrearam só podem ser adicionados com status 'Aguardando Estreia'."
            )
        final_status = "upcoming"
    elif final_status == "upcoming":
        # Se já foi lançado, regulariza para plan_to_watch
        final_status = "plan_to_watch"

    # Check if already in list
    user_uuid = uuid.UUID(str(user_id))
    result = await db.execute(
        select(UserListItem)
        .where(UserListItem.user_id == user_uuid, UserListItem.media_id == media.id)
        .options(selectinload(UserListItem.media))
    )
    existing_item = result.scalars().first()
    if existing_item:
        changed = False
        if existing_item.status != final_status:
            existing_item.status = final_status
            changed = True
            if existing_item.status not in ["watching", "completed"] and existing_item.is_favorite:
                existing_item.is_favorite = False
        if item.rating is not None and existing_item.rating != item.rating:
            existing_item.rating = item.rating
            changed = True
        if item.is_favorite is not None:
            new_fav = bool(item.is_favorite) and final_status in ["watching", "completed"]
            if existing_item.is_favorite != new_fav:
                existing_item.is_favorite = new_fav
                changed = True
        
        accepted_count = await _accept_pending_friend_recommendations(
            db, user_uuid, media.tmdb_id, media.media_type
        )
        unhidden = await _clear_hidden_records_sync(db, user_uuid, media.tmdb_id, media.media_type)
        if changed or accepted_count > 0 or unhidden:
            await db.commit()
        if changed:
            await db.refresh(existing_item)
            if background_tasks:
                background_tasks.add_task(_async_post_process_list_item_update, user_id=user_id, item_id=str(existing_item.id))
            else:
                asyncio.create_task(_async_post_process_list_item_update(user_id=user_id, item_id=str(existing_item.id)))
        
        reloaded = await db.execute(
            select(UserListItem)
            .where(UserListItem.id == existing_item.id)
            .options(
                selectinload(UserListItem.media),
                selectinload(UserListItem.episodes)
            )
        )
        existing_item = reloaded.scalars().first() or existing_item
        if existing_item.media and existing_item.media.media_type == "tv" and existing_item.status == "watching":
            is_up_to_date, next_ep = await determine_tv_next_episode_status(existing_item.media.tmdb_id, existing_item.episodes)
            existing_item.is_up_to_date = is_up_to_date
            existing_item.next_episode = next_ep
        return existing_item

    initial_fav = bool(item.is_favorite) if final_status in ["watching", "completed"] else False
    new_item = UserListItem(
        user_id=user_uuid,
        media_id=media.id,
        status=final_status,
        rating=item.rating,
        rewatch_count=item.rewatch_count,
        is_favorite=initial_fav
    )
    db.add(new_item)
    await _accept_pending_friend_recommendations(db, user_uuid, media.tmdb_id, media.media_type)
    await _clear_hidden_records_sync(db, user_uuid, media.tmdb_id, media.media_type)
    await db.commit()
    await db.refresh(new_item)
    
    # Reload with media and episodes relationship
    result = await db.execute(
        select(UserListItem)
        .where(UserListItem.id == new_item.id)
        .options(
            selectinload(UserListItem.media),
            selectinload(UserListItem.episodes)
        )
    )
    saved_item = result.scalars().first()
    if saved_item and saved_item.media and saved_item.media.media_type == "tv" and saved_item.status == "watching":
        is_up_to_date, next_ep = await determine_tv_next_episode_status(saved_item.media.tmdb_id, saved_item.episodes)
        saved_item.is_up_to_date = is_up_to_date
        saved_item.next_episode = next_ep
    
    # Fast-Path: Processamento pesado de IA, perfis, recomendações e cacheamentos 100% em background (0ms no request)
    media_data_for_emb = None
    if saved_item and saved_item.media and not saved_item.media.embedding:
        media_data_for_emb = {
            "title": saved_item.media.title,
            "media_type": saved_item.media.media_type,
            "genres": saved_item.media.genres or [],
            "crew": saved_item.media.directors or [],
            "cast": saved_item.media.main_cast or [],
            "keywords": saved_item.media.keywords or []
        }

    if background_tasks:
        background_tasks.add_task(
            _async_post_process_new_item,
            user_id=user_id,
            item_id=str(saved_item.id),
            poster_path=saved_item.media.poster_path if saved_item.media else None,
            media_type=saved_item.media.media_type if saved_item.media else None,
            media_id=str(saved_item.media.id) if saved_item.media else None,
            media_data_for_emb=media_data_for_emb
        )
    else:
        asyncio.create_task(
            _async_post_process_new_item(
                user_id=user_id,
                item_id=str(saved_item.id),
                poster_path=saved_item.media.poster_path if saved_item.media else None,
                media_type=saved_item.media.media_type if saved_item.media else None,
                media_id=str(saved_item.media.id) if saved_item.media else None,
                media_data_for_emb=media_data_for_emb
            )
        )

    invalidate_user_stats_cache(user_id)
    try:
        from app.core.cache import recommendations_seen_cache
        recommendations_seen_cache.delete_prefix(str(user_id))
    except Exception:
        pass
    return saved_item

async def _get_tv_released_episodes_and_status(tmdb_id: int, tv_data=None):
    """
    Retorna (released_episode_keys, has_unreleased_episodes, tv_data) para uma série de TV,
    onde released_episode_keys é a lista de tuplas (season_number, episode_number) já lançados.
    """
    from app.details.services import fetch_tv_details, fetch_season_details
    from app.core.utils import is_date_released

    if tv_data is None:
        tv_data = await fetch_tv_details(tmdb_id)

    has_unreleased_episodes = False
    released_keys = []

    valid_seasons = [s for s in (tv_data.seasons or []) if s.season_number > 0]

    async def _fetch_season_eps(season):
        s_keys = []
        s_has_unreleased = False
        try:
            season_details = await fetch_season_details(tmdb_id, season.season_number)
            for ep in (season_details.episodes or []):
                if is_date_released(ep.air_date):
                    s_keys.append((season.season_number, ep.episode_number))
                else:
                    s_has_unreleased = True
        except Exception as e:
            logger.warning(f"Failed to fetch season {season.season_number} details: {e}")
            if season.air_date and not is_date_released(season.air_date):
                s_has_unreleased = True
            else:
                for ep_num in range(1, (season.episode_count or 0) + 1):
                    s_keys.append((season.season_number, ep_num))
        return s_keys, s_has_unreleased

    if valid_seasons:
        season_results = await asyncio.gather(
            *[_fetch_season_eps(s) for s in valid_seasons],
            return_exceptions=True
        )
        for res in season_results:
            if isinstance(res, tuple) and len(res) == 2:
                s_keys, s_has_unrel = res
                released_keys.extend(s_keys)
                if s_has_unrel:
                    has_unreleased_episodes = True

    return released_keys, has_unreleased_episodes, tv_data


async def sync_tv_rewatch_from_episodes(db: AsyncSession, item: UserListItem, tv_data=None) -> int:
    """
    Calcula o rewatch_count da série inteira baseado nos episódios:
    Se todos os episódios lançados foram assistidos e possuem rewatch_count >= k (k >= 1),
    a obra toda é marcada como reassistida com rewatch_count = min(ep.rewatch_count).
    Caso contrário, se algum episódio não foi reassistido (ou não assistido), rewatch_count = 0.
    """
    if not item or not item.media or item.media.media_type != "tv":
        return item.rewatch_count if item else 0

    try:
        released_keys, has_unreleased, tv_data = await _get_tv_released_episodes_and_status(
            item.media.tmdb_id, tv_data=tv_data
        )
        if not released_keys:
            return item.rewatch_count or 0

        await db.flush()
        prog_res = await db.execute(
            select(UserEpisodeProgress).where(UserEpisodeProgress.user_list_item_id == item.id)
        )
        prog_map = {(p.season_number, p.episode_number): p for p in prog_res.scalars().all()}

        all_watched = all(k in prog_map for k in released_keys)
        if all_watched:
            min_rewatch = min((prog_map[k].rewatch_count or 0) for k in released_keys)
            item.rewatch_count = max(0, min_rewatch)
            is_series_ended = tv_data and tv_data.status in ("Ended", "Canceled")
            if is_series_ended and not has_unreleased:
                item.status = "completed"
            elif item.status in ("plan_to_watch", "upcoming"):
                item.status = "watching"
        else:
            item.rewatch_count = 0
    except Exception as e:
        logger.warning(f"Error syncing TV rewatch from episodes: {e}")

    return item.rewatch_count or 0


async def update_list_item(
    db: AsyncSession, 
    user_id: str, 
    item_id: str, 
    update_data: UserListItemUpdate,
    background_tasks: Optional[BackgroundTasks] = None
):
    try:
        item_uuid = uuid.UUID(item_id)
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return None

    result = await db.execute(
        select(UserListItem)
        .where(UserListItem.id == item_uuid, UserListItem.user_id == user_uuid)
        .options(selectinload(UserListItem.media))
    )
    item = result.scalars().first()
    if not item:
        return None

    from app.core.utils import is_date_released
    from fastapi import HTTPException

    rel_date = item.media.release_date if item.media else None
    if not rel_date and item.media:
        from app.core.cache import details_cache
        cached_details, _ = details_cache.get_with_status(f"details:{item.media.media_type}:{item.media.tmdb_id}")
        if cached_details and "release_date" in cached_details:
            rel_date = cached_details["release_date"]
            item.media.release_date = rel_date
        elif cached_details and "first_air_date" in cached_details:
            rel_date = cached_details["first_air_date"]
            item.media.release_date = rel_date
        else:
            from app.details.services import fetch_movie_details, fetch_tv_details
            try:
                if item.media.media_type == "movie":
                    tmdb_data = await fetch_movie_details(item.media.tmdb_id)
                    rel_date = getattr(tmdb_data, 'release_date', None)
                else:
                    tmdb_data = await fetch_tv_details(item.media.tmdb_id)
                    rel_date = getattr(tmdb_data, 'first_air_date', None)
                if rel_date:
                    item.media.release_date = rel_date
            except Exception:
                pass

    is_released = is_date_released(rel_date)

    if update_data.status is not None:
        # Regra de Negócio: 'upcoming' é 100% automático gerenciado pelo sistema
        if update_data.status == "upcoming" and is_released:
            raise HTTPException(
                status_code=400,
                detail="O status 'Aguardando Estreia' é gerenciado automaticamente pelo sistema."
            )

        # Títulos não lançados só podem ter status 'upcoming' ou 'dropped'
        if not is_released and update_data.status in ["plan_to_watch", "watching", "completed"]:
            raise HTTPException(
                status_code=400,
                detail="Títulos que ainda não estrearam permanecem automaticamente em 'Aguardando Estreia' até o lançamento."
            )

        if update_data.status == "completed":
            if item.media.media_type == "movie":
                rel_date = item.media.release_date
                if not is_date_released(rel_date):
                    raise HTTPException(
                        status_code=400,
                        detail="Filmes que ainda não estrearam não podem ser marcados como assistidos."
                    )
                item.status = "completed"
                item.last_watched_at = datetime.now(timezone.utc)
            elif item.media.media_type == "tv":
                try:
                    released_keys, has_unreleased_episodes, tv_data = await _get_tv_released_episodes_and_status(item.media.tmdb_id)
                    prog_res = await db.execute(
                        select(UserEpisodeProgress).where(UserEpisodeProgress.user_list_item_id == item.id)
                    )
                    existing_map = {(p.season_number, p.episode_number): p for p in prog_res.scalars().all()}

                    new_progresses = []
                    for s_num, e_num in released_keys:
                        if (s_num, e_num) not in existing_map:
                            new_progresses.append(
                                UserEpisodeProgress(
                                    user_list_item_id=item.id,
                                    season_number=s_num,
                                    episode_number=e_num
                                )
                            )
                    if new_progresses:
                        db.add_all(new_progresses)
                        item.last_watched_at = datetime.now(timezone.utc)
                    
                    is_series_ended = tv_data.status in ("Ended", "Canceled")
                    if is_series_ended and not has_unreleased_episodes:
                        item.status = "completed"
                    else:
                        item.status = "watching"
                except Exception as e:
                    logger.warning(f"Failed to auto-mark episodes: {e}")
        elif update_data.status == "watching" and item.media.media_type == "movie":
            rel_date = item.media.release_date
            if not is_date_released(rel_date):
                raise HTTPException(
                    status_code=400,
                    detail="Filmes que ainda não estrearam não podem ser marcados como em andamento."
                )
            item.status = "watching"
        else:
            item.status = update_data.status

        # Regra de negócio: se mudou status para fora de 'watching'/'completed', automaticamente desfavorita
        if item.status not in ["watching", "completed"] and item.is_favorite:
            item.is_favorite = False

        # Regra de negócio: se foi para plan_to_watch ou upcoming sem nota explícita, limpa nota e rewatches
        if item.status in ["plan_to_watch", "upcoming"]:
            if update_data.rating is None:
                item.rating = None
            if update_data.rewatch_count is None:
                item.rewatch_count = 0

    # Tratamento de Favoritos
    if update_data.is_favorite is not None:
        if update_data.is_favorite:
            if item.status not in ["watching", "completed"]:
                raise HTTPException(
                    status_code=400,
                    detail="Apenas mídias com status 'Assistindo' ou 'Assistido' podem ser favoritadas."
                )
            item.is_favorite = True
        else:
            item.is_favorite = False

    # Resolução de corrida e nota:
    # Se recebeu nota e o item estava em 'plan_to_watch' ou 'upcoming' (sem status explícito no payload),
    # gradua automaticamente para 'watching' para nunca descartar a nota enviada pelo usuário
    if update_data.rating is not None:
        if item.status in ["plan_to_watch", "upcoming"] and update_data.status is None:
            item.status = "watching"
        if item.status not in ["plan_to_watch", "upcoming"]:
            item.rating = update_data.rating

    if update_data.rewatch_count is not None:
        target_rewatch = max(0, update_data.rewatch_count)
        old_rewatch = item.rewatch_count or 0
        if target_rewatch > 0 and not is_released:
            raise HTTPException(
                status_code=400,
                detail="Títulos que ainda não estrearam não podem ser marcados como reassistidos."
            )

        if item.media and item.media.media_type == "movie":
            if target_rewatch > 0 and item.status != "completed" and update_data.status is None:
                item.status = "completed"
            item.rewatch_count = target_rewatch
            if target_rewatch > old_rewatch:
                item.last_watched_at = datetime.now(timezone.utc)
        elif item.media and item.media.media_type == "tv":
            try:
                released_keys, has_unreleased_episodes, tv_data = await _get_tv_released_episodes_and_status(item.media.tmdb_id)
                prog_res = await db.execute(
                    select(UserEpisodeProgress).where(UserEpisodeProgress.user_list_item_id == item.id)
                )
                existing_map = {(p.season_number, p.episode_number): p for p in prog_res.scalars().all()}

                if target_rewatch > 0:
                    new_progresses = []
                    for s_num, e_num in released_keys:
                        ep_prog = existing_map.get((s_num, e_num))
                        if ep_prog:
                            if target_rewatch > old_rewatch:
                                ep_prog.rewatch_count = max(ep_prog.rewatch_count or 0, target_rewatch)
                            else:
                                if (ep_prog.rewatch_count or 0) > target_rewatch:
                                    ep_prog.rewatch_count = target_rewatch
                        else:
                            new_progresses.append(
                                UserEpisodeProgress(
                                    user_list_item_id=item.id,
                                    season_number=s_num,
                                    episode_number=e_num,
                                    rewatch_count=target_rewatch
                                )
                            )
                    if new_progresses:
                        db.add_all(new_progresses)
                    is_series_ended = tv_data.status in ("Ended", "Canceled")
                    if is_series_ended and not has_unreleased_episodes:
                        item.status = "completed"
                    elif item.status in ("plan_to_watch", "upcoming"):
                        item.status = "watching"
                    if target_rewatch > old_rewatch:
                        item.last_watched_at = datetime.now(timezone.utc)
                else:
                    for ep_prog in existing_map.values():
                        ep_prog.rewatch_count = 0
                item.rewatch_count = target_rewatch
            except Exception as e:
                logger.warning(f"Failed to sync TV episodes on rewatch_count update: {e}")
                item.rewatch_count = target_rewatch
        else:
            item.rewatch_count = target_rewatch

    media_ref = item.media
    await db.commit()
    await db.refresh(item)
    
    # Fast-Path: Trigger Profile Update em background (0ms no request)
    if media_ref:
        if background_tasks:
            background_tasks.add_task(_async_post_process_list_item_update, user_id=user_id, item_id=str(item.id))
        else:
            asyncio.create_task(_async_post_process_list_item_update(user_id=user_id, item_id=str(item.id)))

    # Recalcula próximo episódio de TV se status ou rewatch_count foi alterado
    if (update_data.status is not None or update_data.rewatch_count is not None) and item.media and item.media.media_type == "tv":
        tv_status_cache.delete_prefix(f"tv_status:{item.media.tmdb_id}")
        if item.status == "watching":
            reloaded = await db.execute(
                select(UserListItem)
                .where(UserListItem.id == item.id)
                .options(selectinload(UserListItem.episodes))
            )
            item_with_episodes = reloaded.scalars().first() or item
            is_up_to_date, next_ep = await determine_tv_next_episode_status(item.media.tmdb_id, item_with_episodes.episodes)
            item.is_up_to_date = is_up_to_date
            item.next_episode = next_ep

    invalidate_user_stats_cache(user_id)
    return item

async def remove_from_list(db: AsyncSession, user_id: str, item_id: str):
    try:
        item_uuid = uuid.UUID(item_id)
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return False

    result = await db.execute(
        select(UserListItem)
        .where(UserListItem.id == item_uuid, UserListItem.user_id == user_uuid)
        .options(selectinload(UserListItem.media))
    )
    item = result.scalars().first()
    if item:
        is_movie = bool(item.media and item.media.media_type == "movie")
        deleted_media = item.media

        # Deleta e confirma ANTES de reconstruir o perfil para não reincluir a obra removida
        await db.delete(item)
        await db.commit()

        if deleted_media:
            from app.recommendation.profile_manager import update_user_profile
            await update_user_profile(db, user_id, None, deleted_media, explicit_scale=-0.5)

        invalidate_user_stats_cache(user_id)
        if is_movie:
            try:
                from app.media_collections.services import schedule_collection_suggestions_scan
                schedule_collection_suggestions_scan(str(user_id))
            except Exception:
                pass
        try:
            from app.universes.services import schedule_universe_suggestions_scan
            schedule_universe_suggestions_scan(str(user_id))
        except Exception:
            pass
        return True
    return False

async def _async_post_process_episode(
    user_id: str,
    item_id: str,
    media_id: Optional[int],
    rating: Optional[float],
    is_completed: bool,
    needs_completion_check: bool
):
    from app.core.database import AsyncSessionLocal
    from app.tracking.models import UserListItem, UserEpisodeProgress
    from sqlalchemy.orm import selectinload
    
    async with AsyncSessionLocal() as session:
        # 1. Se precisa checar finalização da série em background
        if needs_completion_check and media_id:
            try:
                from app.details.services import fetch_tv_details
                tv_data = await fetch_tv_details(media_id)
                if tv_data.status in ("Ended", "Canceled") and tv_data.number_of_episodes:
                    all_prog = await session.execute(
                        select(UserEpisodeProgress).where(UserEpisodeProgress.user_list_item_id == uuid.UUID(item_id))
                    )
                    if len(all_prog.scalars().all()) >= tv_data.number_of_episodes:
                        item_res = await session.execute(
                            select(UserListItem).where(UserListItem.id == uuid.UUID(item_id))
                        )
                        it = item_res.scalars().first()
                        if it and it.status != "completed":
                            it.status = "completed"
                            is_completed = True
                            await session.commit()
            except Exception as e:
                logger.warning(f"Error in background completion check: {e}")

        # 2. Atualiza perfil do usuário e recomendações
        try:
            from app.recommendation.profile_manager import update_user_profile, calculate_episode_rating_scale
            item_res = await session.execute(
                select(UserListItem)
                .where(UserListItem.id == uuid.UUID(item_id))
                .options(selectinload(UserListItem.media))
            )
            item_obj = item_res.scalars().first()
            if item_obj and item_obj.media:
                if rating is not None:
                    episode_scale = calculate_episode_rating_scale(rating)
                    await update_user_profile(session, user_id, item_obj, item_obj.media, explicit_scale=episode_scale)
                else:
                    completion_boost = 1.5 if is_completed else None
                    await update_user_profile(session, user_id, item_obj, item_obj.media, explicit_scale=completion_boost)
        except Exception as e:
            logger.warning(f"Error in background update_user_profile: {e}")

async def _async_post_process_new_item(
    user_id: str,
    item_id: str,
    poster_path: Optional[str] = None,
    media_type: Optional[str] = None,
    media_id: Optional[str] = None,
    media_data_for_emb: Optional[dict] = None
):
    from app.core.database import AsyncSessionLocal
    from app.tracking.models import UserListItem
    from app.media.models import Media
    from sqlalchemy.orm import selectinload
    from sqlalchemy import update
    import uuid

    # 1. Gera embedding da mídia em background se não existir
    if media_id and media_data_for_emb:
        try:
            from app.recommendation.embeddings import build_text_for_embedding, generate_embedding
            emb_text = build_text_for_embedding(media_data_for_emb)
            emb = await generate_embedding(emb_text)
            if emb:
                async with AsyncSessionLocal() as session:
                    await session.execute(
                        update(Media)
                        .where(Media.id == uuid.UUID(media_id))
                        .values(embedding=emb)
                    )
                    await session.commit()
                    from app.recommendation.vector_search import invalidate_vector_cache
                    invalidate_vector_cache()
        except Exception as e:
            logger.warning(f"Erro ao gerar embedding de mídia em background: {e}")

    # 1.5. Classifica a mídia com OpenRouter Decisions em background
    if media_id and media_data_for_emb:
        try:
            from app.core.config import settings
            if settings.DECISIONS_ENABLED:
                from app.recommendation.decision_classifier import (
                    classify_media_with_decisions,
                    resolve_editorial_classification,
                )
                dm = await classify_media_with_decisions(media_data_for_emb)
                if dm:
                    enriched_for_resolve = dict(media_data_for_emb)
                    enriched_for_resolve["decision_metadata"] = dm
                    editorial = resolve_editorial_classification(enriched_for_resolve)
                    async with AsyncSessionLocal() as session:
                        await session.execute(
                            update(Media)
                            .where(Media.id == uuid.UUID(media_id))
                            .values(
                                decision_metadata=dm,
                                content_format=editorial["content_format"],
                                content_tier=editorial["content_tier"],
                            )
                        )
                        await session.commit()
        except Exception as e:
            logger.warning(f"Erro ao classificar mídia com Decisions em background: {e}")

    # 2. Atualiza perfil do usuário e clusters
    async with AsyncSessionLocal() as session:
        try:
            from app.recommendation.profile_manager import update_user_profile
            item_res = await session.execute(
                select(UserListItem)
                .where(UserListItem.id == uuid.UUID(item_id))
                .options(
                    selectinload(UserListItem.media),
                    selectinload(UserListItem.episodes)
                )
            )
            item_obj = item_res.scalars().first()
            if item_obj and item_obj.media:
                await update_user_profile(session, user_id, item_obj, item_obj.media, update_clusters=True)
                # F3: Limpa silenciosamente qualquer dispensa/ocultamento anterior da obra adicionada manualmente
                try:
                    from app.core.config import settings
                    if settings.HIDDEN_SYNC_ENABLED:
                        from sqlalchemy import delete as sql_delete
                        from app.recommendation.models import UserDismissedRecommendation
                        from app.universes.models import UserUniverseIgnoredItem
                        from app.core.cache import recommendations_seen_cache

                        u_uuid = uuid.UUID(str(user_id))
                        m_tmdb_id = item_obj.media.tmdb_id
                        m_type = item_obj.media.media_type or "movie"
                        await session.execute(
                            sql_delete(UserDismissedRecommendation).where(
                                UserDismissedRecommendation.user_id == u_uuid,
                                UserDismissedRecommendation.tmdb_id == m_tmdb_id,
                                UserDismissedRecommendation.media_type == m_type,
                            )
                        )
                        await session.execute(
                            sql_delete(UserUniverseIgnoredItem).where(
                                UserUniverseIgnoredItem.user_id == u_uuid,
                                UserUniverseIgnoredItem.tmdb_id == m_tmdb_id,
                                UserUniverseIgnoredItem.media_type == m_type,
                            )
                        )
                        await session.commit()
                        recommendations_seen_cache.delete_prefix(str(user_id))
                except Exception as clean_err:
                    logger.warning(f"Erro ao limpar ocultos após adição manual: {clean_err}")
        except Exception as e:
            logger.warning(f"Erro ao atualizar perfil do usuário em background: {e}")

    # 3. Dispara cacheamento local do poster em segundo plano (LRU ~45KB)
    if poster_path:
        try:
            from app.images.router import ensure_image_cached
            await ensure_image_cached(poster_path, "w342")
        except Exception:
            pass

    # 4. Dispara sugestões de coleções em segundo plano se for filme
    if media_type == "movie":
        try:
            from app.media_collections.services import schedule_collection_suggestions_scan
            schedule_collection_suggestions_scan(str(user_id))
        except Exception:
            pass

    # 5. Dispara sugestões de universos em segundo plano (filmes e séries)
    try:
        from app.universes.services import schedule_universe_suggestions_scan
        schedule_universe_suggestions_scan(str(user_id))
    except Exception:
        pass


async def _async_post_process_list_item_update(user_id: str, item_id: str):
    from app.core.database import AsyncSessionLocal
    from app.tracking.models import UserListItem
    from sqlalchemy.orm import selectinload
    
    async with AsyncSessionLocal() as session:
        try:
            from app.recommendation.profile_manager import update_user_profile
            item_res = await session.execute(
                select(UserListItem)
                .where(UserListItem.id == uuid.UUID(item_id))
                .options(
                    selectinload(UserListItem.media),
                    selectinload(UserListItem.episodes)
                )
            )
            item_obj = item_res.scalars().first()
            if item_obj and item_obj.media:
                await update_user_profile(session, user_id, item_obj, item_obj.media)
        except Exception as e:
            logger.warning(f"Error in background update_list_item profile update: {e}")

async def _async_post_process_bulk(
    user_id: str,
    item_id: str,
    media_id: Optional[int] = None,
    is_completed: bool = False,
    needs_completion_check: bool = False
):
    from app.core.database import AsyncSessionLocal
    from app.tracking.models import UserListItem, UserEpisodeProgress
    from sqlalchemy.orm import selectinload
    
    async with AsyncSessionLocal() as session:
        # Checa finalização da série em background sem travar a resposta HTTP
        if needs_completion_check and media_id and not is_completed:
            try:
                from app.details.services import fetch_tv_details
                tv_data = await fetch_tv_details(media_id)
                if tv_data and tv_data.status in ("Ended", "Canceled") and tv_data.number_of_episodes:
                    all_prog = await session.execute(
                        select(UserEpisodeProgress).where(UserEpisodeProgress.user_list_item_id == uuid.UUID(item_id))
                    )
                    if len(all_prog.scalars().all()) >= tv_data.number_of_episodes:
                        item_res = await session.execute(
                            select(UserListItem).where(UserListItem.id == uuid.UUID(item_id))
                        )
                        it = item_res.scalars().first()
                        if it and it.status != "completed":
                            it.status = "completed"
                            is_completed = True
                            await session.commit()
            except Exception as e:
                logger.warning(f"Error in background bulk completion check: {e}")

        try:
            from app.recommendation.profile_manager import update_user_profile
            item_res = await session.execute(
                select(UserListItem)
                .where(UserListItem.id == uuid.UUID(item_id))
                .options(selectinload(UserListItem.media))
            )
            item_obj = item_res.scalars().first()
            if item_obj and item_obj.media:
                completion_boost = 1.5 if is_completed else None
                await update_user_profile(session, user_id, item_obj, item_obj.media, explicit_scale=completion_boost)
        except Exception as e:
            logger.warning(f"Error in background bulk update_user_profile: {e}")

async def add_episode_progress(
    db: AsyncSession, 
    user_id: str, 
    item_id: str, 
    progress: UserEpisodeProgressCreate,
    background_tasks: Optional[BackgroundTasks] = None
):
    try:
        item_uuid = uuid.UUID(item_id)
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return None

    from sqlalchemy.orm import selectinload
    result = await db.execute(
        select(UserListItem)
        .where(UserListItem.id == item_uuid, UserListItem.user_id == user_uuid)
        .options(selectinload(UserListItem.media))
    )
    item = result.scalars().first()
    if not item:
        return None

    # Validação de data de lançamento do episódio (Fast-path com cache de temporada)
    if item.media and item.media.media_type == "tv":
        from app.details.services import fetch_episode_details
        from app.core.utils import is_date_released
        from fastapi import HTTPException
        try:
            ep_data = await fetch_episode_details(item.media.tmdb_id, progress.season_number, progress.episode_number)
            if not is_date_released(ep_data.air_date):
                raise HTTPException(
                    status_code=400,
                    detail=f"O episódio S{progress.season_number} E{progress.episode_number} ainda não foi lançado (estreia prevista: {ep_data.air_date or 'Indefinida'})."
                )
        except HTTPException:
            raise
        except Exception as e:
            logger.warning(f"Error checking episode release date: {e}")

    # Check if episode already marked
    prog_result = await db.execute(
        select(UserEpisodeProgress)
        .where(
            UserEpisodeProgress.user_list_item_id == item_uuid,
            UserEpisodeProgress.season_number == progress.season_number,
            UserEpisodeProgress.episode_number == progress.episode_number
        )
    )
    existing = prog_result.scalars().first()
    if existing:
        if progress.rating is not None and existing.rating != progress.rating:
            existing.rating = progress.rating
            await db.commit()
            await db.refresh(existing)
            if background_tasks:
                background_tasks.add_task(
                    _async_post_process_episode,
                    user_id=user_id,
                    item_id=str(item.id),
                    media_id=item.media.tmdb_id if item.media else None,
                    rating=progress.rating,
                    is_completed=False,
                    needs_completion_check=False
                )
            else:
                asyncio.create_task(
                    _async_post_process_episode(
                        user_id=user_id,
                        item_id=str(item.id),
                        media_id=item.media.tmdb_id if item.media else None,
                        rating=progress.rating,
                        is_completed=False,
                        needs_completion_check=False
                    )
                )
        return existing

    new_progress = UserEpisodeProgress(
        user_list_item_id=item_uuid,
        season_number=progress.season_number,
        episode_number=progress.episode_number,
        rating=progress.rating
    )
    db.add(new_progress)
    
    # Update last_watched_at
    item.last_watched_at = datetime.now(timezone.utc)
    
    is_completed = False
    needs_completion_check = False
    if item.media and item.media.media_type == "tv":
        cached_tv, _ = details_cache.get_with_status(f"details:tv:{item.media.tmdb_id}")
        if cached_tv and cached_tv.get("status") in ("Ended", "Canceled") and cached_tv.get("number_of_episodes"):
            all_prog = await db.execute(select(UserEpisodeProgress).where(UserEpisodeProgress.user_list_item_id == item_uuid))
            total_marked = len(all_prog.scalars().all()) + 1
            if total_marked >= cached_tv["number_of_episodes"]:
                item.status = "completed"
                is_completed = True
        else:
            needs_completion_check = True

    if not is_completed and item.status == "plan_to_watch":
        item.status = "watching"

    media_ref = item.media
    tmdb_id_val = media_ref.tmdb_id if media_ref else None

    await db.commit()
    await db.refresh(new_progress)
    
    if tmdb_id_val:
        tv_status_cache.delete_prefix(f"tv_status:{tmdb_id_val}")
        try:
            # Pré-aquece o novo status (incluindo rollover de temporada) para que o próximo GET seja imediato
            next_s = progress.season_number
            next_e = progress.episode_number + 1
            new_key = f"tv_status:{tmdb_id_val}:{progress.season_number}:{progress.episode_number}"
            asyncio.create_task(_warm_tv_status_in_background(tmdb_id_val, next_s, next_e, new_key))
        except Exception:
            pass
    
    invalidate_user_stats_cache(user_id)

    # Fast-Path: Processa perfis e recomendações em segundo plano sem travar a resposta HTTP
    if background_tasks:
        background_tasks.add_task(
            _async_post_process_episode,
            user_id=user_id,
            item_id=str(item.id),
            media_id=tmdb_id_val,
            rating=progress.rating,
            is_completed=is_completed,
            needs_completion_check=needs_completion_check
        )
    else:
        asyncio.create_task(
            _async_post_process_episode(
                user_id=user_id,
                item_id=str(item.id),
                media_id=tmdb_id_val,
                rating=progress.rating,
                is_completed=is_completed,
                needs_completion_check=needs_completion_check
            )
        )

    return new_progress

async def update_episode_rating(
    db: AsyncSession,
    user_id: str,
    item_id_or_tmdb_id: str,
    season_number: int,
    episode_number: int,
    rating: Optional[float],
    background_tasks: Optional[BackgroundTasks] = None
):
    try:
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return None

    from sqlalchemy.orm import selectinload
    from app.media.models import Media

    # Tenta achar por item_id (UUID)
    item = None
    try:
        item_uuid = uuid.UUID(item_id_or_tmdb_id)
        res = await db.execute(
            select(UserListItem)
            .where(UserListItem.id == item_uuid, UserListItem.user_id == user_uuid)
            .options(selectinload(UserListItem.media))
        )
        item = res.scalars().first()
    except ValueError:
        pass

    # Se não achou por UUID, tenta por tmdb_id (int)
    if not item:
        try:
            tmdb_id_int = int(item_id_or_tmdb_id)
            res = await db.execute(
                select(UserListItem)
                .join(UserListItem.media)
                .where(Media.tmdb_id == tmdb_id_int, UserListItem.user_id == user_uuid)
                .options(selectinload(UserListItem.media))
            )
            item = res.scalars().first()
        except ValueError:
            pass

    # Se a série ainda não está na lista do usuário, cria automaticamente como watching
    if not item:
        try:
            tmdb_id_int = int(item_id_or_tmdb_id)
            from app.tracking.schemas import UserListItemCreate
            item = await add_to_list(db, user_id, UserListItemCreate(
                tmdb_id=tmdb_id_int,
                media_type="tv",
                status="watching"
            ))
        except Exception:
            return None

    if not item:
        return None

    # Valida se o episódio já foi lançado caso uma avaliação seja enviada
    if rating is not None and item.media and item.media.media_type == "tv":
        from app.details.services import fetch_episode_details
        from app.core.utils import is_date_released
        from fastapi import HTTPException
        try:
            ep_data = await fetch_episode_details(item.media.tmdb_id, season_number, episode_number)
            if not is_date_released(ep_data.air_date):
                raise HTTPException(
                    status_code=400,
                    detail=f"O episódio S{season_number} E{episode_number} ainda não foi lançado (estreia prevista: {ep_data.air_date or 'Indefinida'})."
                )
        except HTTPException:
            raise
        except Exception as e:
            print(f"Error checking episode release date: {e}")

    # Busca ou cria o registro de progresso do episódio
    prog_result = await db.execute(
        select(UserEpisodeProgress)
        .where(
            UserEpisodeProgress.user_list_item_id == item.id,
            UserEpisodeProgress.season_number == season_number,
            UserEpisodeProgress.episode_number == episode_number
        )
    )
    prog = prog_result.scalars().first()
    if not prog:
        prog = UserEpisodeProgress(
            user_list_item_id=item.id,
            season_number=season_number,
            episode_number=episode_number,
            rating=rating
        )
        db.add(prog)
    else:
        prog.rating = rating

    item.last_watched_at = datetime.now(timezone.utc)
    if item.status == "plan_to_watch":
        item.status = "watching"

    media_ref = item.media
    tmdb_id_val = media_ref.tmdb_id if media_ref else None

    await db.commit()
    await db.refresh(prog)

    if rating is not None and media_ref:
        if background_tasks:
            background_tasks.add_task(
                _async_post_process_episode,
                user_id=user_id,
                item_id=str(item.id),
                media_id=tmdb_id_val,
                rating=rating,
                is_completed=False,
                needs_completion_check=False
            )
        else:
            asyncio.create_task(
                _async_post_process_episode(
                    user_id=user_id,
                    item_id=str(item.id),
                    media_id=tmdb_id_val,
                    rating=rating,
                    is_completed=False,
                    needs_completion_check=False
                )
            )

    if tmdb_id_val:
        tv_status_cache.delete_prefix(f"tv_status:{tmdb_id_val}")

    return prog

async def update_episode_rewatch(
    db: AsyncSession,
    user_id: str,
    item_id_or_tmdb_id: str,
    season_number: int,
    episode_number: int,
    rewatch_count: int,
    background_tasks: Optional[BackgroundTasks] = None
):
    try:
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return None

    from sqlalchemy.orm import selectinload
    from app.media.models import Media

    item = None
    try:
        item_uuid = uuid.UUID(item_id_or_tmdb_id)
        res = await db.execute(
            select(UserListItem)
            .where(UserListItem.id == item_uuid, UserListItem.user_id == user_uuid)
            .options(selectinload(UserListItem.media))
        )
        item = res.scalars().first()
    except ValueError:
        pass

    if not item:
        try:
            tmdb_id_int = int(item_id_or_tmdb_id)
            res = await db.execute(
                select(UserListItem)
                .join(UserListItem.media)
                .where(Media.tmdb_id == tmdb_id_int, UserListItem.user_id == user_uuid)
                .options(selectinload(UserListItem.media))
            )
            item = res.scalars().first()
        except ValueError:
            pass

    if not item and rewatch_count > 0:
        try:
            tmdb_id_int = int(item_id_or_tmdb_id)
            from app.tracking.schemas import UserListItemCreate
            item = await add_to_list(db, user_id, UserListItemCreate(
                tmdb_id=tmdb_id_int,
                media_type="tv",
                status="watching"
            ))
        except Exception:
            return None

    if not item:
        return None

    target_rewatch = max(0, rewatch_count)

    if target_rewatch > 0 and item.media and item.media.media_type == "tv":
        from app.details.services import fetch_episode_details
        from app.core.utils import is_date_released
        from fastapi import HTTPException
        try:
            ep_data = await fetch_episode_details(item.media.tmdb_id, season_number, episode_number)
            if not is_date_released(ep_data.air_date):
                raise HTTPException(
                    status_code=400,
                    detail=f"O episódio S{season_number} E{episode_number} ainda não foi lançado (estreia prevista: {ep_data.air_date or 'Indefinida'})."
                )
        except HTTPException:
            raise
        except Exception as e:
            logger.warning(f"Error checking episode release date: {e}")

    prog_result = await db.execute(
        select(UserEpisodeProgress)
        .where(
            UserEpisodeProgress.user_list_item_id == item.id,
            UserEpisodeProgress.season_number == season_number,
            UserEpisodeProgress.episode_number == episode_number
        )
    )
    prog = prog_result.scalars().first()
    old_ep_rewatch = (prog.rewatch_count or 0) if prog else 0

    if not prog:
        prog = UserEpisodeProgress(
            user_list_item_id=item.id,
            season_number=season_number,
            episode_number=episode_number,
            rewatch_count=target_rewatch
        )
        db.add(prog)
    else:
        prog.rewatch_count = target_rewatch
        if target_rewatch > old_ep_rewatch:
            prog.watched_at = datetime.now(timezone.utc)

    if target_rewatch > old_ep_rewatch:
        item.last_watched_at = datetime.now(timezone.utc)
    if item.status == "plan_to_watch":
        item.status = "watching"

    # Sincroniza o rewatch_count da obra toda caso todos os episódios estejam reassistidos
    await sync_tv_rewatch_from_episodes(db, item)

    media_ref = item.media
    tmdb_id_val = media_ref.tmdb_id if media_ref else None

    await db.commit()
    await db.refresh(prog)

    if tmdb_id_val:
        tv_status_cache.delete_prefix(f"tv_status:{tmdb_id_val}")
    invalidate_user_stats_cache(user_id)

    if media_ref:
        if background_tasks:
            background_tasks.add_task(_async_post_process_list_item_update, user_id=user_id, item_id=str(item.id))
        else:
            asyncio.create_task(_async_post_process_list_item_update(user_id=user_id, item_id=str(item.id)))

    return prog

async def update_season_rewatch(
    db: AsyncSession,
    user_id: str,
    item_id: str,
    season_number: int,
    rewatch_count: int,
    background_tasks: Optional[BackgroundTasks] = None
):
    try:
        item_uuid = uuid.UUID(item_id)
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return None

    from sqlalchemy.orm import selectinload
    from fastapi import HTTPException
    result = await db.execute(
        select(UserListItem)
        .where(UserListItem.id == item_uuid, UserListItem.user_id == user_uuid)
        .options(selectinload(UserListItem.media))
    )
    item = result.scalars().first()
    if not item or not item.media or item.media.media_type != "tv":
        return None

    from app.details.services import fetch_tv_details, fetch_season_details
    from app.core.utils import is_date_released

    target_rewatch = max(0, rewatch_count)
    tv_data = None
    try:
        tv_data = await fetch_tv_details(item.media.tmdb_id)
    except Exception:
        pass

    prog_res = await db.execute(
        select(UserEpisodeProgress).where(UserEpisodeProgress.user_list_item_id == item_uuid)
    )
    existing_map = {(p.season_number, p.episode_number): p for p in prog_res.scalars().all()}

    released_ep_nums = []
    try:
        season_details = await fetch_season_details(item.media.tmdb_id, season_number)
        for ep in (season_details.episodes or []):
            if is_date_released(ep.air_date):
                released_ep_nums.append(ep.episode_number)
    except Exception as e:
        logger.warning(f"Failed to fetch season {season_number} details in update_season_rewatch: {e}")
        if tv_data:
            season_meta = next((s for s in tv_data.seasons if s.season_number == season_number), None)
            if season_meta and (not season_meta.air_date or is_date_released(season_meta.air_date)):
                released_ep_nums = list(range(1, (season_meta.episode_count or 0) + 1))

    if not released_ep_nums:
        raise HTTPException(
            status_code=400,
            detail=f"A temporada {season_number} ainda não possui episódios lançados."
        )

    new_progresses = []
    now_utc = datetime.now(timezone.utc)
    for ep_num in released_ep_nums:
        ep_prog = existing_map.get((season_number, ep_num))
        if ep_prog:
            if target_rewatch > (ep_prog.rewatch_count or 0):
                ep_prog.watched_at = now_utc
            ep_prog.rewatch_count = target_rewatch
        elif target_rewatch > 0:
            new_progresses.append(
                UserEpisodeProgress(
                    user_list_item_id=item.id,
                    season_number=season_number,
                    episode_number=ep_num,
                    rewatch_count=target_rewatch
                )
            )

    if new_progresses:
        db.add_all(new_progresses)

    if target_rewatch > 0:
        item.last_watched_at = now_utc
        if item.status == "plan_to_watch":
            item.status = "watching"

    await sync_tv_rewatch_from_episodes(db, item, tv_data=tv_data)

    media_ref = item.media
    tmdb_id_val = media_ref.tmdb_id if media_ref else None

    await db.commit()
    await db.refresh(item)

    if tmdb_id_val:
        tv_status_cache.delete_prefix(f"tv_status:{tmdb_id_val}")
    invalidate_user_stats_cache(user_id)

    if media_ref:
        if background_tasks:
            background_tasks.add_task(_async_post_process_list_item_update, user_id=user_id, item_id=str(item.id))
        else:
            asyncio.create_task(_async_post_process_list_item_update(user_id=user_id, item_id=str(item.id)))

    return {
        "status": "ok",
        "season_rewatch_count": target_rewatch,
        "series_rewatch_count": item.rewatch_count or 0
    }

async def get_episode_progress(db: AsyncSession, user_id: str, item_id: str):
    try:
        item_uuid = uuid.UUID(item_id)
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return []

    # First, verify if the item belongs to the user
    result = await db.execute(
        select(UserListItem)
        .where(UserListItem.id == item_uuid, UserListItem.user_id == user_uuid)
    )
    item = result.scalars().first()
    if not item:
        return []

    prog_result = await db.execute(
        select(UserEpisodeProgress)
        .where(UserEpisodeProgress.user_list_item_id == item_uuid)
    )
    return prog_result.scalars().all()

async def remove_episode_progress(db: AsyncSession, user_id: str, item_id: str, season_number: int, episode_number: int):
    try:
        item_uuid = uuid.UUID(item_id)
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return False

    from sqlalchemy.orm import selectinload
    # Verify if the item belongs to the user
    result = await db.execute(
        select(UserListItem)
        .where(UserListItem.id == item_uuid, UserListItem.user_id == user_uuid)
        .options(selectinload(UserListItem.media))
    )
    item = result.scalars().first()
    if not item:
        return False

    tmdb_id_val = item.media.tmdb_id if item.media else None

    prog_result = await db.execute(
        select(UserEpisodeProgress)
        .where(
            UserEpisodeProgress.user_list_item_id == item_uuid,
            UserEpisodeProgress.season_number == season_number,
            UserEpisodeProgress.episode_number == episode_number
        )
    )
    existing = prog_result.scalars().first()
    if existing:
        await db.delete(existing)
        if item.status == "completed":
            item.status = "watching"
        if item.rewatch_count and item.rewatch_count > 0:
            item.rewatch_count = 0
        await db.commit()
        if tmdb_id_val:
            tv_status_cache.delete_prefix(f"tv_status:{tmdb_id_val}")
        invalidate_user_stats_cache(user_id)
        return True
    
    return False

async def mark_season_watched(
    db: AsyncSession,
    user_id: str,
    item_id: str,
    season_number: int,
    background_tasks: Optional[BackgroundTasks] = None
):
    try:
        item_uuid = uuid.UUID(item_id)
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return None

    from sqlalchemy.orm import selectinload
    from fastapi import HTTPException
    result = await db.execute(
        select(UserListItem)
        .where(UserListItem.id == item_uuid, UserListItem.user_id == user_uuid)
        .options(selectinload(UserListItem.media))
    )
    item = result.scalars().first()
    if not item or not item.media or item.media.media_type != "tv":
        return None

    from app.details.services import fetch_season_details
    from app.core.utils import is_date_released

    prog_res = await db.execute(
        select(UserEpisodeProgress).where(UserEpisodeProgress.user_list_item_id == item_uuid)
    )
    existing_map = {(p.season_number, p.episode_number): p for p in prog_res.scalars().all()}

    new_progresses = []
    released_in_season = 0

    try:
        season_details = await fetch_season_details(item.media.tmdb_id, season_number)
        for ep in (season_details.episodes or []):
            if is_date_released(ep.air_date):
                released_in_season += 1
                if (season_number, ep.episode_number) not in existing_map:
                    new_progresses.append(
                        UserEpisodeProgress(
                            user_list_item_id=item.id,
                            season_number=season_number,
                            episode_number=ep.episode_number
                        )
                    )
    except Exception as e:
        logger.warning(f"Failed to fetch season {season_number} details in mark_season_watched: {e}")
        from app.core.cache import details_cache
        cached_tv, _ = details_cache.get_with_status(f"details:tv:{item.media.tmdb_id}")
        if cached_tv and "seasons" in cached_tv:
            season_meta = next((s for s in cached_tv["seasons"] if s.get("season_number") == season_number), None)
            if season_meta and (not season_meta.get("air_date") or is_date_released(season_meta.get("air_date"))):
                ep_cnt = season_meta.get("episode_count", 0)
                released_in_season = ep_cnt
                for ep_num in range(1, ep_cnt + 1):
                    if (season_number, ep_num) not in existing_map:
                        new_progresses.append(
                            UserEpisodeProgress(
                                user_list_item_id=item.id,
                                season_number=season_number,
                                episode_number=ep_num
                            )
                        )

    if released_in_season == 0:
        raise HTTPException(
            status_code=400,
            detail=f"A temporada {season_number} ainda não possui episódios lançados."
        )

    if new_progresses:
        db.add_all(new_progresses)
        item.last_watched_at = datetime.now(timezone.utc)

        if item.status in ("plan_to_watch", "upcoming"):
            item.status = "watching"

        media_ref = item.media
        tmdb_id_val = media_ref.tmdb_id if media_ref else None

        await db.commit()
        await db.refresh(item)

        if media_ref:
            if background_tasks:
                background_tasks.add_task(
                    _async_post_process_bulk,
                    user_id=user_id,
                    item_id=str(item.id),
                    media_id=tmdb_id_val,
                    needs_completion_check=True
                )
            else:
                asyncio.create_task(
                    _async_post_process_bulk(
                        user_id=user_id,
                        item_id=str(item.id),
                        media_id=tmdb_id_val,
                        needs_completion_check=True
                    )
                )

        if tmdb_id_val:
            tv_status_cache.delete_prefix(f"tv_status:{tmdb_id_val}")
        invalidate_user_stats_cache(user_id)

    return True

async def remove_season_progress(
    db: AsyncSession,
    user_id: str,
    item_id: str,
    season_number: int
):
    try:
        item_uuid = uuid.UUID(item_id)
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return False

    from sqlalchemy.orm import selectinload
    from sqlalchemy import delete
    result = await db.execute(
        select(UserListItem)
        .where(UserListItem.id == item_uuid, UserListItem.user_id == user_uuid)
        .options(selectinload(UserListItem.media))
    )
    item = result.scalars().first()
    if not item:
        return False

    tmdb_id_val = item.media.tmdb_id if item.media else None

    await db.execute(
        delete(UserEpisodeProgress).where(
            UserEpisodeProgress.user_list_item_id == item_uuid,
            UserEpisodeProgress.season_number == season_number
        )
    )
    if item.status == "completed":
        item.status = "watching"
    if item.rewatch_count and item.rewatch_count > 0:
        item.rewatch_count = 0

    await db.commit()
    if tmdb_id_val:
        tv_status_cache.delete_prefix(f"tv_status:{tmdb_id_val}")
    invalidate_user_stats_cache(user_id)
    return True

async def bulk_mark_episodes(
    db: AsyncSession, 
    user_id: str, 
    item_id: str, 
    target: UserEpisodeProgressCreate,
    background_tasks: Optional[BackgroundTasks] = None
):
    try:
        item_uuid = uuid.UUID(item_id)
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return None

    # Check item belongs to user
    from sqlalchemy.orm import selectinload
    from app.tracking.models import UserListItem
    result = await db.execute(select(UserListItem).where(UserListItem.id == item_uuid, UserListItem.user_id == user_uuid).options(selectinload(UserListItem.media)))
    item = result.scalars().first()
    if not item or item.media.media_type != "tv":
        return None

    from app.core.cache import details_cache
    from app.details.services import fetch_tv_details, fetch_season_details
    from app.core.utils import is_date_released

    # 1. Recupera dados da serie (do cache em memoria se disponivel, senao busca TMDB)
    tv_data = None
    cached_tv, is_stale = details_cache.get_with_status(f"details:tv:{item.media.tmdb_id}")
    if not is_stale and cached_tv:
        try:
            from app.details.schemas import TvSeriesDetailsResponse
            tv_data = TvSeriesDetailsResponse(**cached_tv)
        except Exception:
            tv_data = None

    if not tv_data:
        try:
            tv_data = await fetch_tv_details(item.media.tmdb_id)
        except Exception:
            return None

    prog_res = await db.execute(select(UserEpisodeProgress).where(UserEpisodeProgress.user_list_item_id == item_uuid))
    existing_map = {(p.season_number, p.episode_number): p for p in prog_res.scalars().all()}

    is_ended = tv_data.status in ("Ended", "Canceled")
    target_seasons = [s for s in tv_data.seasons if 0 < s.season_number <= target.season_number]

    # Identifica quais temporadas precisam de fetch de detalhes de episodios
    seasons_needing_fetch = []
    for s in target_seasons:
        if s.season_number == target.season_number:
            seasons_needing_fetch.append(s.season_number)
        else:
            season_aired = bool(s.air_date and is_date_released(s.air_date))
            if not is_ended and not season_aired:
                seasons_needing_fetch.append(s.season_number)

    # Busca em paralelo apenas as temporadas que realmente precisam (aproveitando cache se disponivel)
    season_details_map = {}
    fetch_tasks = []
    fetch_season_nums = []

    for s_num in seasons_needing_fetch:
        cache_key = f"details:tv:{item.media.tmdb_id}:season:{s_num}"
        cached_season, s_stale = details_cache.get_with_status(cache_key)
        if not s_stale and cached_season:
            try:
                from app.details.schemas import SeasonDetailsResponse
                season_details_map[s_num] = SeasonDetailsResponse(**cached_season)
            except Exception:
                pass

        if s_num not in season_details_map:
            fetch_tasks.append(fetch_season_details(item.media.tmdb_id, s_num))
            fetch_season_nums.append(s_num)

    if fetch_tasks:
        fetched_results = await asyncio.gather(*fetch_tasks, return_exceptions=True)
        for s_num, res in zip(fetch_season_nums, fetched_results):
            if isinstance(res, Exception):
                logger.warning(f"Failed to fetch season {s_num} in bulk_mark: {res}")
            else:
                season_details_map[s_num] = res

    new_progresses = []
    has_unreleased = False

    for season in target_seasons:
        max_ep = target.episode_number if season.season_number == target.season_number else season.episode_count
        s_details = season_details_map.get(season.season_number)

        if s_details and s_details.episodes:
            for ep in s_details.episodes:
                if ep.episode_number <= max_ep:
                    if is_date_released(ep.air_date):
                        if (season.season_number, ep.episode_number) not in existing_map:
                            new_progresses.append(UserEpisodeProgress(
                                user_list_item_id=item.id,
                                season_number=season.season_number,
                                episode_number=ep.episode_number
                            ))
                    else:
                        has_unreleased = True
        else:
            season_aired = bool(season.air_date and is_date_released(season.air_date))
            if is_ended or season_aired or season.season_number < target.season_number:
                for ep_num in range(1, max_ep + 1):
                    if (season.season_number, ep_num) not in existing_map:
                        new_progresses.append(UserEpisodeProgress(
                            user_list_item_id=item.id,
                            season_number=season.season_number,
                            episode_number=ep_num
                        ))
            else:
                has_unreleased = True
    
    if new_progresses:
        db.add_all(new_progresses)
        item.last_watched_at = datetime.now(timezone.utc)
        
        total_episodes_now = len(existing_map) + len(new_progresses)
        
        is_completed = False
        if is_ended and not has_unreleased and total_episodes_now >= tv_data.number_of_episodes:
            item.status = "completed"
            is_completed = True
        elif item.status in ("plan_to_watch", "upcoming"):
            item.status = "watching"
            
        media_ref = item.media
        tmdb_id_val = media_ref.tmdb_id if media_ref else None

        await db.commit()
        await db.refresh(item)

        # Trigger Profile Update in background
        if media_ref:
            if background_tasks:
                background_tasks.add_task(
                    _async_post_process_bulk,
                    user_id=user_id,
                    item_id=str(item.id),
                    media_id=tmdb_id_val,
                    is_completed=is_completed,
                    needs_completion_check=(not is_completed)
                )
            else:
                asyncio.create_task(
                    _async_post_process_bulk(
                        user_id=user_id,
                        item_id=str(item.id),
                        media_id=tmdb_id_val,
                        is_completed=is_completed,
                        needs_completion_check=(not is_completed)
                    )
                )

        if tmdb_id_val:
            tv_status_cache.delete_prefix(f"tv_status:{tmdb_id_val}")
        invalidate_user_stats_cache(user_id)
    return True


GENRE_NORMALIZATION = {
    "action & adventure": "Ação e Aventura",
    "action": "Ação",
    "adventure": "Aventura",
    "animation": "Animação",
    "comedy": "Comédia",
    "crime": "Crime",
    "documentary": "Documentário",
    "drama": "Drama",
    "family": "Família",
    "fantasy": "Fantasia",
    "history": "História",
    "horror": "Terror",
    "music": "Música",
    "mystery": "Mistério",
    "romance": "Romance",
    "sci-fi & fantasy": "Ficção Científica e Fantasia",
    "science fiction": "Ficção Científica",
    "tv movie": "Cinema TV",
    "thriller": "Suspense",
    "war & politics": "Guerra e Política",
    "war": "Guerra",
    "western": "Faroeste",
    "ação": "Ação",
    "ação e aventura": "Ação e Aventura",
    "aventura": "Aventura",
    "animação": "Animação",
    "comédia": "Comédia",
    "documentário": "Documentário",
    "família": "Família",
    "fantasia": "Fantasia",
    "história": "História",
    "terror": "Terror",
    "música": "Música",
    "mistério": "Mistério",
    "ficção científica": "Ficção Científica",
    "ficção científica e fantasia": "Ficção Científica e Fantasia",
    "suspense": "Suspense",
    "guerra": "Guerra",
    "guerra e política": "Guerra e Política",
    "faroeste": "Faroeste",
}

MONTH_NAMES_PT = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]

def normalize_genre(name: str) -> str:
    clean = name.strip()
    return GENRE_NORMALIZATION.get(clean.lower(), clean)

_revalidating_stats_keys: set = set()
_prewarming_tasks: set = set()
_pending_stats_recompute: dict = {}


async def _run_debounced_stats_recompute(user_id_str: str, debounce_seconds: float = 3.0):
    """
    Executa em background (após debounce de inatividade de mutações) a atualização
    da tabela user_stats_summary e do cache de estatísticas sem bloquear requisições HTTP.
    """
    try:
        if debounce_seconds > 0:
            await asyncio.sleep(debounce_seconds)
        from app.core.database import AsyncSessionLocal
        async with AsyncSessionLocal() as session:
            await _compute_user_statistics(session, user_id_str, period="all", media_type="all")
        await asyncio.sleep(0.25)
        await prewarm_period_stats_cache(user_id_str, "all")
    except asyncio.CancelledError:
        pass
    except Exception as e:
        logger.warning("Erro ao recomputar estatísticas em background (debounce) para %s: %s", user_id_str, e)
    finally:
        _pending_stats_recompute.pop(user_id_str, None)


def schedule_user_stats_recompute(user_id: str, debounce_seconds: float = 3.0):
    """Agenda recomputação assíncrona com debounce para consolidar user_stats_summary após adições/edições."""
    uid_str = str(user_id)
    existing_task = _pending_stats_recompute.get(uid_str)
    if existing_task and not existing_task.done():
        existing_task.cancel()
    try:
        loop = asyncio.get_running_loop()
        task = loop.create_task(_run_debounced_stats_recompute(uid_str, debounce_seconds))
        _pending_stats_recompute[uid_str] = task
    except RuntimeError:
        pass


async def prewarm_period_stats_cache(user_id: str, media_type: str = "all"):
    """
    Pré-aquece os filtros comuns de período ('30days', '6months', 'year') e rankings de talentos em background.
    Executa sequencialmente com yield para não sobrecarregar o hardware do dispositivo host.
    """
    prewarm_key = f"prewarm:{user_id}:{media_type}"
    if prewarm_key in _prewarming_tasks:
        return
    _prewarming_tasks.add(prewarm_key)
    try:
        for p in ("30days", "6months", "year"):
            cache_key = f"stats:{user_id}:{p}:{media_type}"
            cached, is_stale = stats_cache.get_with_status(cache_key)
            if (cached is None or is_stale) and cache_key not in _revalidating_stats_keys:
                _revalidating_stats_keys.add(cache_key)
                try:
                    from app.core.database import AsyncSessionLocal
                    async with AsyncSessionLocal() as session:
                        await _compute_user_statistics(session, user_id, period=p, media_type=media_type)
                    await asyncio.sleep(0.2)
                except Exception as e:
                    logger.warning("Erro ao pré-aquecer cache de estatísticas (%s, %s): %s", p, media_type, e)
                finally:
                    _revalidating_stats_keys.discard(cache_key)

        if media_type == "all":
            for role in ("cast", "directors"):
                p_key = f"stats:{user_id}:people:{role}:count:all:1:10:"
                p_cached, p_stale = stats_cache.get_with_status(p_key)
                if (p_cached is None or p_stale) and p_key not in _revalidating_people_keys:
                    _revalidating_people_keys.add(p_key)
                    try:
                        from app.core.database import AsyncSessionLocal
                        async with AsyncSessionLocal() as session:
                            await _compute_user_people_ranking(session, user_id, role=role, sort_by="count", period="all", page=1, page_size=10, search=None)
                        await asyncio.sleep(0.2)
                    except Exception as e:
                        logger.warning("Erro ao pré-aquecer cache de pessoas (%s): %s", role, e)
                    finally:
                        _revalidating_people_keys.discard(p_key)
    finally:
        _prewarming_tasks.discard(prewarm_key)

async def recompute_and_cache_stats(user_id: str, period: str, media_type: str):
    """Recomputa as estatísticas do usuário em background e atualiza o cache."""
    cache_key = f"stats:{user_id}:{period}:{media_type}"
    try:
        from app.core.database import AsyncSessionLocal
        async with AsyncSessionLocal() as session:
            await _compute_user_statistics(session, user_id, period=period, media_type=media_type)
    except Exception as e:
        logger.error("Erro ao revalidar estatísticas em background para usuário %s: %s", user_id, e)
    finally:
        _revalidating_stats_keys.discard(cache_key)

def _process_statistics_cpu(
    catalog_rows: list,
    ep_agg_map: dict,
    ep_timeline_map: dict,
    sql_rating_dist: Optional[dict],
    sql_genres_rows: Optional[list],
    period: str,
    media_type: str,
    now: datetime,
    cutoff: Optional[datetime],
    days_span: int,
    earliest_ep_date: datetime,
) -> dict:
    """
    Executa a agregação intensiva de CPU (elenco, diretores, KPIs, backlog e rankings)
    fora do Event Loop principal (via asyncio.to_thread).
    Complexidade O(K) estrita com lookup preguiçoso de cast_ids/crew_ids.
    """
    num_months = 12 if period in ("year", "all") else 6
    activity_months = {}
    for i in range(num_months - 1, -1, -1):
        m_date = now - timedelta(days=i * 30)
        key = f"{m_date.year:04d}-{m_date.month:02d}"
        tl_data = ep_timeline_map.get(key, {"count": 0, "minutes": 0})
        activity_months[key] = {
            "minutes": tl_data["minutes"],
            "count": tl_data["count"],
            "label": f"{MONTH_NAMES_PT[m_date.month - 1]}/{str(m_date.year)[2:]}"
        }

    total_movies_watched = 0
    total_episodes_watched = 0
    total_time_movies_minutes = 0
    total_time_tv_minutes = 0

    use_sql_ratings = sql_rating_dist is not None
    use_sql_genres = sql_genres_rows is not None

    rating_distribution = (
        {str(i): int(sql_rating_dist.get(str(i), 0)) for i in range(1, 6)}
        if use_sql_ratings
        else {str(i): 0 for i in range(1, 6)}
    )
    all_ratings = []
    series_counts = {"completed": 0, "watching": 0, "plan_to_watch": 0, "dropped": 0, "paused": 0}
    movies_counts = {"completed": 0, "watching": 0, "plan_to_watch": 0, "dropped": 0, "paused": 0}
    total_counts = {"completed": 0, "watching": 0, "plan_to_watch": 0, "dropped": 0, "paused": 0}

    genres_stats = {}
    if use_sql_genres:
        for g_row in sql_genres_rows:
            raw_g = g_row["raw_genre"]
            if not raw_g:
                continue
            g_name = normalize_genre(raw_g)
            g_entry = genres_stats.setdefault(g_name, {"count": 0, "totalTime": 0, "ratingSum": 0.0, "ratingCount": 0, "ratings": []})
            g_entry["count"] += int(g_row["cnt"] or 0)
            g_entry["totalTime"] += int(g_row["total_time"] or 0)
            g_entry["ratingSum"] += float(g_row["rating_sum"] or 0.0)
            g_entry["ratingCount"] += int(g_row["rating_cnt"] or 0)

    cast_stats = {}
    directors_stats = {}
    earliest_date = min(now, earliest_ep_date)

    include_movies = media_type in ("all", "movie")
    include_tv = media_type in ("all", "tv")
    movies_plan_count = 0
    movies_plan_mins = 0
    tv_plan_count = 0
    tv_plan_mins = 0
    tv_plan_eps = 0
    tv_watching_count = 0
    tv_watching_remaining_mins = 0
    tv_watching_remaining_eps = 0

    for r in catalog_rows:
        m_type = r.media_type
        if not m_type:
            continue
        if media_type != "all" and m_type != media_type:
            continue

        runtime = r.runtime or 0
        status = r.status
        rating = r.rating
        rewatch_count = r.rewatch_count or 0
        ep_watched_col = r.episodes_watched_count or 0
        tmdb_id = r.tmdb_id

        item_date = r.last_watched_at or r.updated_at or r.created_at
        if item_date:
            if item_date.tzinfo is None:
                item_date = item_date.replace(tzinfo=timezone.utc)
            if item_date < earliest_date:
                earliest_date = item_date

        if m_type == "tv":
            if status in series_counts:
                series_counts[status] += 1
            if include_tv:
                if status == "plan_to_watch":
                    tv_plan_count += 1
                    cached_det, _ = details_cache.get_with_status(f"details:tv:{tmdb_id}")
                    total_eps = cached_det.get("number_of_episodes", 0) if cached_det else 0
                    eps = total_eps if total_eps > 0 else 12
                    rt = runtime or 45
                    tv_plan_eps += eps
                    tv_plan_mins += eps * rt
                elif status == "watching":
                    tv_watching_count += 1
                    rt = runtime or 45
                    cached_det, _ = details_cache.get_with_status(f"details:tv:{tmdb_id}")
                    total_eps = cached_det.get("number_of_episodes", 0) if cached_det else 0
                    rem = (total_eps - ep_watched_col) if total_eps > ep_watched_col else 6
                    tv_watching_remaining_eps += rem
                    tv_watching_remaining_mins += rem * rt
        elif m_type == "movie":
            if status in movies_counts:
                movies_counts[status] += 1
            if include_movies and status == "plan_to_watch":
                movies_plan_count += 1
                movies_plan_mins += (runtime or 100)

        if status in total_counts:
            total_counts[status] += 1

        item_time_minutes = 0
        is_watched_in_period = False

        if m_type == "movie":
            if status in ("completed", "watching"):
                movie_watch_date = r.last_watched_at or (r.created_at if status == "completed" else None)
                if movie_watch_date and movie_watch_date.tzinfo is None:
                    movie_watch_date = movie_watch_date.replace(tzinfo=timezone.utc)
                if cutoff is None or (movie_watch_date and movie_watch_date >= cutoff):
                    is_watched_in_period = True
                    factor = 1 + rewatch_count
                    total_movies_watched += factor
                    item_time_minutes = runtime * factor
                    total_time_movies_minutes += item_time_minutes

                    date_for_activity = movie_watch_date or item_date
                    if date_for_activity:
                        m_key = f"{date_for_activity.year:04d}-{date_for_activity.month:02d}"
                        if m_key in activity_months:
                            activity_months[m_key]["minutes"] += item_time_minutes
                            activity_months[m_key]["count"] += factor

        elif m_type == "tv":
            if cutoff is None:
                # O(1) via coluna desnormalizada mantida por trigger em vez de varrer user_episode_progress
                ep_count_in_period = ep_watched_col
            else:
                ep_info = ep_agg_map.get(r.item_id)
                ep_count_in_period = ep_info["total_eps"] if ep_info else 0

            if ep_count_in_period > 0 or (cutoff is None and status in ("completed", "watching")):
                is_watched_in_period = True
                total_episodes_watched += ep_count_in_period
                item_time_minutes = runtime * ep_count_in_period
                total_time_tv_minutes += item_time_minutes

        if cutoff is not None:
            if not is_watched_in_period:
                continue
        else:
            if not is_watched_in_period and not (rating and rating > 0):
                continue

        if rating and rating > 0:
            if not use_sql_ratings:
                r_key = str(min(5, max(1, int(round(rating)))))
                if r_key in rating_distribution:
                    rating_distribution[r_key] += 1
            all_ratings.append(rating)

        if not use_sql_genres:
            raw_genres = r.genres or []
            normalized_genres = set()
            for g in raw_genres:
                g_raw_name = g.get("name") if isinstance(g, dict) else g
                if g_raw_name:
                    normalized_genres.add(normalize_genre(g_raw_name))

            for g_name in normalized_genres:
                g_entry = genres_stats.setdefault(g_name, {"count": 0, "totalTime": 0, "ratingSum": 0.0, "ratingCount": 0, "ratings": []})
                g_entry["count"] += 1
                g_entry["totalTime"] += item_time_minutes
                if rating:
                    g_entry["ratingSum"] += rating
                    g_entry["ratingCount"] += 1
                    g_entry["ratings"].append(rating)

        # Lookup O(5) preguiçoso: só constrói mapa de cast_ids se um dos top 5 atores ainda não tiver person_id/profile_path
        raw_cast = r.main_cast or []
        if isinstance(raw_cast, list) and raw_cast:
            cast_lookup = None
            for actor in raw_cast[:5]:
                a_name = actor.get("name") if isinstance(actor, dict) else str(actor).strip()
                if not a_name:
                    continue
                c_entry = cast_stats.get(a_name)
                if c_entry is None:
                    c_entry = {"count": 0, "totalTime": 0, "ratings": [], "person_id": None, "profile_path": None}
                    cast_stats[a_name] = c_entry
                c_entry["count"] += 1
                c_entry["totalTime"] += item_time_minutes
                if rating:
                    c_entry["ratings"].append(rating)
                if not c_entry["person_id"] or not c_entry["profile_path"]:
                    if cast_lookup is None:
                        cast_lookup = {}
                        if r.cast_ids and isinstance(r.cast_ids, list):
                            for c_info in r.cast_ids:
                                if isinstance(c_info, dict) and c_info.get("name"):
                                    cast_lookup[c_info["name"]] = c_info
                    c_found = cast_lookup.get(a_name)
                    if c_found:
                        if not c_entry["person_id"] and c_found.get("person_id"):
                            c_entry["person_id"] = c_found["person_id"]
                        if not c_entry["profile_path"] and c_found.get("profile_path"):
                            c_entry["profile_path"] = c_found["profile_path"]

        raw_dirs = r.directors or []
        if isinstance(raw_dirs, list) and raw_dirs:
            crew_lookup = None
            for director in raw_dirs:
                d_name = director.get("name") if isinstance(director, dict) else str(director).strip()
                if not d_name:
                    continue
                d_entry = directors_stats.get(d_name)
                if d_entry is None:
                    d_entry = {"count": 0, "totalTime": 0, "ratings": [], "person_id": None, "profile_path": None}
                    directors_stats[d_name] = d_entry
                d_entry["count"] += 1
                d_entry["totalTime"] += item_time_minutes
                if rating:
                    d_entry["ratings"].append(rating)
                if not d_entry["person_id"] or not d_entry["profile_path"]:
                    if crew_lookup is None:
                        crew_lookup = {}
                        if r.crew_ids and isinstance(r.crew_ids, list):
                            for c_info in r.crew_ids:
                                if isinstance(c_info, dict) and c_info.get("name"):
                                    crew_lookup[c_info["name"]] = c_info
                    d_found = crew_lookup.get(d_name)
                    if d_found:
                        if not d_entry["person_id"] and d_found.get("person_id"):
                            d_entry["person_id"] = d_found["person_id"]
                        if not d_entry["profile_path"] and d_found.get("profile_path"):
                            d_entry["profile_path"] = d_found["profile_path"]

    total_time = total_time_movies_minutes + total_time_tv_minutes

    if period == "all":
        delta_days = (now - earliest_date).days
        min_realistic_days = max(30, math.ceil(total_time / (4 * 60)))
        days_span = max(min_realistic_days, delta_days)

    daily_avg_mins = round(total_time / days_span) if days_span > 0 else 0
    daily_avg_mins = min(daily_avg_mins, 1440)
    weekly_avg_mins = daily_avg_mins * 7

    active_series = series_counts["completed"] + series_counts["watching"] + series_counts["plan_to_watch"]
    series_completion_rate = round((series_counts["completed"] / active_series) * 100, 1) if active_series > 0 else 0.0

    active_movies = movies_counts["completed"] + movies_counts["watching"] + movies_counts["plan_to_watch"]
    movies_completion_rate = round((movies_counts["completed"] / active_movies) * 100, 1) if active_movies > 0 else 0.0

    active_total = total_counts["completed"] + total_counts["watching"] + total_counts["plan_to_watch"]
    overall_completion_rate = round((total_counts["completed"] / active_total) * 100, 1) if active_total > 0 else 0.0

    if media_type == "movie":
        dynamic_completion_rate = movies_completion_rate
        dynamic_completed = movies_counts["completed"]
        dynamic_pending = movies_counts["watching"] + movies_counts["plan_to_watch"]
        dynamic_plan = movies_counts["plan_to_watch"]
    elif media_type == "tv":
        dynamic_completion_rate = series_completion_rate
        dynamic_completed = series_counts["completed"]
        dynamic_pending = series_counts["watching"] + series_counts["plan_to_watch"]
        dynamic_plan = series_counts["plan_to_watch"]
    else:
        dynamic_completion_rate = overall_completion_rate
        dynamic_completed = total_counts["completed"]
        dynamic_pending = total_counts["watching"] + total_counts["plan_to_watch"]
        dynamic_plan = total_counts["plan_to_watch"]

    avg_rating = round(sum(all_ratings) / len(all_ratings), 1) if all_ratings else 0.0

    def format_ranking(stats_dict, limit=15, sort_by_count=False):
        res = []
        if sort_by_count:
            sorted_items = sorted(
                stats_dict.items(),
                key=lambda x: (
                    x[1]["count"],
                    x[1]["totalTime"],
                    (x[1]["ratingSum"] / x[1]["ratingCount"]) if x[1].get("ratingCount") else (sum(x[1]["ratings"]) / len(x[1]["ratings"]) if x[1].get("ratings") else 0)
                ),
                reverse=True
            )[:limit]
        else:
            sorted_items = sorted(
                stats_dict.items(),
                key=lambda x: (x[1]["totalTime"], x[1]["count"]),
                reverse=True
            )[:limit]

        for name, data in sorted_items:
            if data.get("ratingCount"):
                avg_r = round(data["ratingSum"] / data["ratingCount"], 1)
            elif data.get("ratings"):
                avg_r = round(sum(data["ratings"]) / len(data["ratings"]), 1)
            else:
                avg_r = None
            res.append({
                "name": name,
                "person_id": data.get("person_id"),
                "profile_path": data.get("profile_path"),
                "count": data["count"],
                "totalTime": data["totalTime"],
                "avgRating": avg_r,
                "percentage": round((data["totalTime"] / total_time) * 100, 1) if total_time > 0 else 0.0
            })
        return res

    genres_ranking = format_ranking(genres_stats, limit=20)
    cast_ranking = format_ranking(cast_stats, limit=50, sort_by_count=True)
    directors_ranking = format_ranking(directors_stats, limit=50, sort_by_count=True)

    timeline = []
    for k in sorted(activity_months.keys()):
        val = activity_months[k]
        timeline.append({
            "month": val["label"],
            "hours": round(val["minutes"] / 60, 1),
            "count": val["count"]
        })

    total_backlog_mins = movies_plan_mins + tv_plan_mins + tv_watching_remaining_mins
    backlog_data = {
        "totalMinutes": total_backlog_mins,
        "totalItems": movies_plan_count + tv_plan_count + tv_watching_count,
        "moviesPlanCount": movies_plan_count,
        "moviesPlanMinutes": movies_plan_mins,
        "tvPlanCount": tv_plan_count,
        "tvPlanEpisodes": tv_plan_eps,
        "tvPlanMinutes": tv_plan_mins,
        "tvWatchingCount": tv_watching_count,
        "tvWatchingRemainingEpisodes": tv_watching_remaining_eps,
        "tvWatchingRemainingMinutes": tv_watching_remaining_mins,
    }

    return {
        "totalTime": total_time,
        "totalTimeMovies": total_time_movies_minutes,
        "totalTimeTv": total_time_tv_minutes,
        "totalMovies": total_movies_watched,
        "totalEpisodes": total_episodes_watched,
        "ratingDistribution": [{"rating": k, "count": v} for k, v in sorted(rating_distribution.items(), key=lambda x: int(x[0]))],
        "topGenres": genres_ranking[:10],
        "kpis": {
            "averageRating": avg_rating,
            "totalRated": len(all_ratings),
            "completionRate": dynamic_completion_rate,
            "completedCount": dynamic_completed,
            "pendingCount": dynamic_pending,
            "planToWatchCount": dynamic_plan,
            "seriesCompleted": series_counts["completed"],
            "seriesWatching": series_counts["watching"],
            "seriesPlanToWatch": series_counts["plan_to_watch"],
            "seriesCompletionRate": series_completion_rate,
            "moviesCompleted": movies_counts["completed"],
            "moviesWatching": movies_counts["watching"],
            "moviesPlanToWatch": movies_counts["plan_to_watch"],
            "moviesCompletionRate": movies_completion_rate,
            "dailyAverageMinutes": daily_avg_mins,
            "weeklyAverageMinutes": weekly_avg_mins,
            "backlog": backlog_data,
        },
        "rankings": {
            "genres": genres_ranking,
            "cast": cast_ranking,
            "directors": directors_ranking
        },
        "timeline": timeline,
        "backlog": backlog_data
    }


async def _compute_user_statistics(db: AsyncSession, user_id: str, period: str = "all", media_type: str = "all"):
    try:
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return {}

    cache_key = f"stats:{user_id}:{period}:{media_type}"
    now = datetime.now(timezone.utc)
    cutoff = None
    days_span = 365
    if period == "30days":
        cutoff = now - timedelta(days=30)
        days_span = 30
    elif period == "6months":
        cutoff = now - timedelta(days=180)
        days_span = 180
    elif period == "year":
        cutoff = now - timedelta(days=365)
        days_span = 365

    # 1. Busca leve de tuplas SQL (sem overhead de instanciação ORM ou selectinload)
    media_filter_sql = "AND m.media_type = :media_type" if media_type != "all" else ""
    base_params = {"user_uuid": user_uuid}
    if media_type != "all":
        base_params["media_type"] = media_type

    catalog_sql = text(f"""
        SELECT
            uli.id AS item_id,
            uli.status,
            uli.rating,
            COALESCE(uli.rewatch_count, 0) AS rewatch_count,
            COALESCE(uli.episodes_watched_count, 0) AS episodes_watched_count,
            COALESCE(uli.total_time_minutes, 0) AS total_time_minutes,
            uli.last_watched_at,
            uli.created_at,
            uli.updated_at,
            m.tmdb_id,
            m.media_type,
            m.title,
            m.genres,
            COALESCE(m.runtime, 0) AS runtime,
            m.directors,
            m.main_cast,
            m.cast_ids,
            m.crew_ids
        FROM user_list_items uli
        JOIN media m ON m.id = uli.media_id
        WHERE uli.user_id = :user_uuid
          {media_filter_sql}
    """)
    res_catalog = await db.execute(catalog_sql, base_params)
    catalog_rows = res_catalog.fetchall()

    # 2. Pushdown SQL em C nativo no PostgreSQL para distribuição de notas e gêneros quando period == 'all'
    sql_rating_dist = None
    sql_genres_rows = None
    if cutoff is None and catalog_rows:
        rating_sql = text(f"""
            SELECT
                LEAST(5, GREATEST(1,
                    CASE
                        WHEN (uli.rating - FLOOR(uli.rating)) = 0.5 AND (FLOOR(uli.rating)::int % 2) = 0
                        THEN FLOOR(uli.rating)::int
                        ELSE ROUND(uli.rating::numeric)::int
                    END
                ))::text AS r_bucket,
                COUNT(*)::int AS cnt
            FROM user_list_items uli
            JOIN media m ON m.id = uli.media_id
            WHERE uli.user_id = :user_uuid
              {media_filter_sql}
              AND uli.rating IS NOT NULL AND uli.rating > 0
              AND (
                  (m.media_type = 'movie' AND uli.status IN ('completed', 'watching'))
                  OR (m.media_type = 'tv' AND (COALESCE(uli.episodes_watched_count, 0) > 0 OR uli.status IN ('completed', 'watching')))
                  OR uli.rating > 0
              )
            GROUP BY 1
        """)
        res_ratings = await db.execute(rating_sql, base_params)
        sql_rating_dist = {row.r_bucket: int(row.cnt) for row in res_ratings.fetchall()}

        genres_sql = text(f"""
            SELECT
                CASE WHEN jsonb_typeof(g_elem) = 'object' THEN g_elem->>'name' ELSE g_elem#>>'{{}}' END AS raw_genre,
                COUNT(*)::int AS cnt,
                SUM(
                    CASE
                        WHEN m.media_type = 'movie' AND uli.status IN ('completed', 'watching')
                            THEN COALESCE(m.runtime, 0) * (1 + COALESCE(uli.rewatch_count, 0))
                        WHEN m.media_type = 'tv' AND (COALESCE(uli.episodes_watched_count, 0) > 0 OR uli.status IN ('completed', 'watching'))
                            THEN COALESCE(m.runtime, 0) * COALESCE(uli.episodes_watched_count, 0)
                        ELSE 0
                    END
                )::bigint AS total_time,
                SUM(CASE WHEN uli.rating IS NOT NULL AND uli.rating > 0 THEN uli.rating ELSE 0 END)::float AS rating_sum,
                COUNT(CASE WHEN uli.rating IS NOT NULL AND uli.rating > 0 THEN 1 END)::int AS rating_cnt
            FROM user_list_items uli
            JOIN media m ON m.id = uli.media_id
            CROSS JOIN LATERAL jsonb_array_elements(
                CASE WHEN m.genres IS NOT NULL AND jsonb_typeof(m.genres::jsonb) = 'array' THEN m.genres::jsonb ELSE '[]'::jsonb END
            ) AS g_elem
            WHERE uli.user_id = :user_uuid
              {media_filter_sql}
              AND (
                  (m.media_type = 'movie' AND uli.status IN ('completed', 'watching'))
                  OR (m.media_type = 'tv' AND (COALESCE(uli.episodes_watched_count, 0) > 0 OR uli.status IN ('completed', 'watching')))
                  OR (uli.rating IS NOT NULL AND uli.rating > 0)
              )
            GROUP BY 1
        """)
        res_genres = await db.execute(genres_sql, base_params)
        sql_genres_rows = [dict(row._mapping) for row in res_genres.fetchall()]

    # 3. Agregação de episódios e timeline:
    # Quando cutoff is None (period == 'all'), eliminamos o GROUP BY O(E) em user_episode_progress
    # e usamos a coluna desnormalizada uli.episodes_watched_count (O(1)).
    ep_agg_map = {}
    ep_timeline_map = {}
    earliest_ep_date = now

    if media_type != "movie" and catalog_rows:
        if cutoff is not None:
            ep_agg_sql = text("""
                SELECT 
                    uep.user_list_item_id,
                    SUM(1 + COALESCE(uep.rewatch_count, 0)) AS total_eps_with_rewatch,
                    MIN(COALESCE(uep.watched_at, uli.last_watched_at)) AS earliest_watched_at
                FROM user_episode_progress uep
                JOIN user_list_items uli ON uli.id = uep.user_list_item_id
                WHERE uli.user_id = :user_uuid
                  AND COALESCE(uep.watched_at, uli.last_watched_at) >= :cutoff
                GROUP BY uep.user_list_item_id
            """)
            res_ep_agg = await db.execute(ep_agg_sql, {"user_uuid": user_uuid, "cutoff": cutoff})
            for row in res_ep_agg.fetchall():
                ep_agg_map[row.user_list_item_id] = {
                    "total_eps": int(row.total_eps_with_rewatch or 0),
                    "earliest": row.earliest_watched_at
                }
                if row.earliest_watched_at:
                    dt = row.earliest_watched_at
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    if dt < earliest_ep_date:
                        earliest_ep_date = dt
        else:
            res_earliest = await db.execute(
                text("""
                    SELECT MIN(COALESCE(uep.watched_at, uli.last_watched_at, uli.updated_at, uli.created_at)) AS earliest_watched_at
                    FROM user_episode_progress uep
                    JOIN user_list_items uli ON uli.id = uep.user_list_item_id
                    WHERE uli.user_id = :user_uuid
                """),
                {"user_uuid": user_uuid}
            )
            earliest_val = res_earliest.scalar_one_or_none()
            if earliest_val:
                if earliest_val.tzinfo is None:
                    earliest_val = earliest_val.replace(tzinfo=timezone.utc)
                if earliest_val < earliest_ep_date:
                    earliest_ep_date = earliest_val

        num_months = 12 if period in ("year", "all") else 6
        timeline_start = now - timedelta(days=num_months * 31)
        start_year_month = f"{timeline_start.year:04d}-{timeline_start.month:02d}"

        # Nível 3: Leitura instantânea (<1ms) via tabela materializada user_monthly_activity
        from app.tracking.models import UserMonthlyActivity
        res_activity = await db.execute(
            select(UserMonthlyActivity).where(
                UserMonthlyActivity.user_id == user_uuid,
                UserMonthlyActivity.year_month >= start_year_month
            )
        )
        activity_rows = res_activity.scalars().all()
        if activity_rows:
            for row in activity_rows:
                ep_timeline_map[row.year_month] = {
                    "count": int(row.episodes_watched or 0),
                    "minutes": int(row.episodes_time_minutes or 0)
                }
        else:
            ep_timeline_sql = text("""
                SELECT 
                    TO_CHAR(COALESCE(uep.watched_at, uli.last_watched_at), 'YYYY-MM') AS month_key,
                    SUM(1 + COALESCE(uep.rewatch_count, 0)) AS ep_count,
                    SUM((1 + COALESCE(uep.rewatch_count, 0)) * COALESCE(m.runtime, 0)) AS ep_minutes
                FROM user_episode_progress uep
                JOIN user_list_items uli ON uli.id = uep.user_list_item_id
                JOIN media m ON m.id = uli.media_id
                WHERE uli.user_id = :user_uuid
                  AND COALESCE(uep.watched_at, uli.last_watched_at) >= :timeline_start
                GROUP BY TO_CHAR(COALESCE(uep.watched_at, uli.last_watched_at), 'YYYY-MM')
            """)
            res_ep_tl = await db.execute(ep_timeline_sql, {"user_uuid": user_uuid, "timeline_start": timeline_start})
            for row in res_ep_tl.fetchall():
                ep_timeline_map[row.month_key] = {
                    "count": int(row.ep_count or 0),
                    "minutes": int(row.ep_minutes or 0)
                }

    # 4. Desacoplamento de CPU via asyncio.to_thread para não bloquear o Event Loop do FastAPI
    output = await asyncio.to_thread(
        _process_statistics_cpu,
        catalog_rows,
        ep_agg_map,
        ep_timeline_map,
        sql_rating_dist,
        sql_genres_rows,
        period,
        media_type,
        now,
        cutoff,
        days_span,
        earliest_ep_date,
    )

    # Nível 3: Persistência em tabela de sumarização pré-calculada para leituras ultra-rápidas
    if period == "all" and media_type == "all":
        try:
            from sqlalchemy.dialects.postgresql import insert
            from app.tracking.models import UserStatsSummary
            stmt = insert(UserStatsSummary).values(
                user_id=user_uuid,
                total_time_movies=output["totalTimeMovies"],
                total_time_tv=output["totalTimeTv"],
                total_movies_watched=output["totalMovies"],
                total_episodes_watched=output["totalEpisodes"],
                average_rating=output["kpis"]["averageRating"],
                total_rated=output["kpis"]["totalRated"],
                rating_distribution=output["ratingDistribution"],
                top_genres=output["topGenres"],
                rankings=output["rankings"],
                timeline=output["timeline"],
                kpis=output["kpis"]
            ).on_conflict_do_update(
                index_elements=[UserStatsSummary.user_id],
                set_={
                    "total_time_movies": output["totalTimeMovies"],
                    "total_time_tv": output["totalTimeTv"],
                    "total_movies_watched": output["totalMovies"],
                    "total_episodes_watched": output["totalEpisodes"],
                    "average_rating": output["kpis"]["averageRating"],
                    "total_rated": output["kpis"]["totalRated"],
                    "rating_distribution": output["ratingDistribution"],
                    "top_genres": output["topGenres"],
                    "rankings": output["rankings"],
                    "timeline": output["timeline"],
                    "kpis": output["kpis"],
                    "updated_at": datetime.now(timezone.utc)
                }
            )
            await db.execute(stmt)
            await db.commit()
        except Exception as e:
            logger.warning("Não foi possível persistir user_stats_summary: %s", e)

    stats_cache.set(cache_key, output)
    return output

async def get_user_statistics(
    db: AsyncSession, 
    user_id: str, 
    period: str = "all", 
    media_type: str = "all",
    background_tasks: Optional[BackgroundTasks] = None
):
    """
    Retorna as estatísticas do usuário com suporte a Stale-While-Revalidate (SWR).
    Se houver cache (mesmo expirado), retorna instantaneamente (<2ms) e agenda
    recomputação assíncrona em background.
    """
    try:
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return {}

    uid_str = str(user_uuid)
    cache_key = f"stats:{uid_str}:{period}:{media_type}"
    cached_data, is_stale = stats_cache.get_with_status(cache_key)

    if cached_data is not None:
        if is_stale and cache_key not in _revalidating_stats_keys and uid_str not in _pending_stats_recompute:
            _revalidating_stats_keys.add(cache_key)
            asyncio.create_task(recompute_and_cache_stats(uid_str, period, media_type))
        if period == "all" and uid_str not in _pending_stats_recompute:
            asyncio.create_task(prewarm_period_stats_cache(uid_str, media_type))
        return cached_data

    # Nível 3: Leitura direta e instantânea (<1ms) de user_stats_summary para o resumo global
    if period == "all" and media_type == "all":
        try:
            from app.tracking.models import UserStatsSummary
            res_summary = await db.execute(
                select(UserStatsSummary).where(UserStatsSummary.user_id == user_uuid)
            )
            summary_row = res_summary.scalar_one_or_none()
            if summary_row:
                output = {
                    "totalTime": summary_row.total_time_movies + summary_row.total_time_tv,
                    "totalTimeMovies": summary_row.total_time_movies,
                    "totalTimeTv": summary_row.total_time_tv,
                    "totalMovies": summary_row.total_movies_watched,
                    "totalEpisodes": summary_row.total_episodes_watched,
                    "ratingDistribution": summary_row.rating_distribution,
                    "topGenres": summary_row.top_genres,
                    "kpis": summary_row.kpis,
                    "rankings": summary_row.rankings,
                    "timeline": summary_row.timeline,
                    "backlog": (summary_row.kpis or {}).get("backlog")
                }
                stats_cache.set(cache_key, output)
                # Só revalida em background se o resumo tiver mais de 60s e não houver debounce ativo
                row_age_seconds = (
                    (datetime.now(timezone.utc) - summary_row.updated_at.replace(tzinfo=timezone.utc)).total_seconds()
                    if summary_row.updated_at else 9999
                )
                if row_age_seconds > 60 and cache_key not in _revalidating_stats_keys and uid_str not in _pending_stats_recompute:
                    _revalidating_stats_keys.add(cache_key)
                    asyncio.create_task(recompute_and_cache_stats(uid_str, period, media_type))
                if uid_str not in _pending_stats_recompute:
                    asyncio.create_task(prewarm_period_stats_cache(uid_str, media_type))
                return output
        except Exception as e:
            logger.warning("Falha ao buscar user_stats_summary: %s", e)

    output = await _compute_user_statistics(db, uid_str, period=period, media_type=media_type)
    if period == "all" and uid_str not in _pending_stats_recompute:
        asyncio.create_task(prewarm_period_stats_cache(uid_str, media_type))
    return output

_revalidating_ranking_keys: set = set()

async def recompute_and_cache_ranking(
    user_id: str,
    media_type: str,
    sort_by: str,
    period: str,
    page: int,
    page_size: int,
    search: Optional[str]
):
    """Recomputa o ranking de mídias em background e atualiza o cache."""
    clean_search = (search or "").strip().lower()
    cache_key = f"stats:{user_id}:rankings:{media_type}:{sort_by}:{period}:{page}:{page_size}:{clean_search}"
    try:
        from app.core.database import AsyncSessionLocal
        async with AsyncSessionLocal() as session:
            await _compute_user_media_ranking(session, user_id, media_type, sort_by, period, page, page_size, search)
    except Exception as e:
        logger.error("Erro ao revalidar ranking em background para usuário %s: %s", user_id, e)
    finally:
        _revalidating_ranking_keys.discard(cache_key)

async def _compute_user_media_ranking(
    db: AsyncSession,
    user_id: str,
    media_type: str = "movie",
    sort_by: str = "time",
    period: str = "all",
    page: int = 1,
    page_size: int = 10,
    search: Optional[str] = None
):
    try:
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return {
            "items": [],
            "total_items": 0,
            "page": page,
            "page_size": page_size,
            "total_pages": 0,
            "media_type": media_type,
            "sort_by": sort_by,
            "period": period
        }

    clean_search = (search or "").strip().lower()
    page = max(1, int(page))
    page_size = max(1, min(50, int(page_size)))
    offset = (page - 1) * page_size

    cache_key = f"stats:{user_id}:rankings:{media_type}:{sort_by}:{period}:{page}:{page_size}:{clean_search}"

    now = datetime.now(timezone.utc)
    cutoff = None
    if period == "30days":
        cutoff = now - timedelta(days=30)
    elif period == "6months":
        cutoff = now - timedelta(days=180)
    elif period == "year":
        cutoff = now - timedelta(days=365)

    params = {
        "user_uuid": user_uuid,
        "limit": page_size,
        "offset": offset
    }

    if media_type == "movie":
        where_conditions = ["uli.user_id = :user_uuid", "m.media_type = 'movie'"]
        if cutoff is not None:
            where_conditions.append("uli.status IN ('completed', 'watching')")
            where_conditions.append("COALESCE(uli.last_watched_at, uli.updated_at, uli.created_at) >= :cutoff")
            params["cutoff"] = cutoff
        else:
            where_conditions.append("(uli.status IN ('completed', 'watching') OR COALESCE(uli.rewatch_count, 0) > 0 OR uli.rating IS NOT NULL)")

        if clean_search:
            where_conditions.append("m.title ILIKE :search_pattern")
            params["search_pattern"] = f"%{clean_search}%"

        where_clause = " AND ".join(where_conditions)

        if sort_by == "rating":
            order_clause = "CASE WHEN uli.rating IS NOT NULL THEN 1 ELSE 0 END DESC, uli.rating DESC NULLS LAST, (COALESCE(m.runtime, 0) * (1 + COALESCE(uli.rewatch_count, 0))) DESC, uli.id ASC"
        elif sort_by == "rewatch":
            order_clause = "COALESCE(uli.rewatch_count, 0) DESC, (COALESCE(m.runtime, 0) * (1 + COALESCE(uli.rewatch_count, 0))) DESC, uli.rating DESC NULLS LAST, uli.id ASC"
        elif sort_by == "episodes":
            order_clause = "(CASE WHEN uli.status = 'completed' THEN 1 ELSE 0 END) DESC, (COALESCE(m.runtime, 0) * (1 + COALESCE(uli.rewatch_count, 0))) DESC, uli.id ASC"
        elif sort_by == "recent":
            order_clause = "COALESCE(uli.last_watched_at, uli.updated_at, uli.created_at) DESC NULLS LAST, (COALESCE(m.runtime, 0) * (1 + COALESCE(uli.rewatch_count, 0))) DESC, uli.id ASC"
        elif sort_by == "title":
            order_clause = "LOWER(m.title) ASC, uli.id ASC"
        else:  # time
            order_clause = "(COALESCE(m.runtime, 0) * (1 + COALESCE(uli.rewatch_count, 0))) DESC, uli.rating DESC NULLS LAST, uli.id ASC"

        query_sql = text(f"""
            SELECT 
                uli.id AS item_id,
                m.id AS media_id,
                m.tmdb_id,
                m.title,
                m.media_type,
                m.poster_path,
                m.release_date,
                COALESCE(m.runtime, 0) AS runtime,
                m.genres,
                uli.rating,
                COALESCE(uli.rewatch_count, 0) AS rewatch_count,
                (COALESCE(m.runtime, 0) * (1 + COALESCE(uli.rewatch_count, 0))) AS total_time_minutes,
                CASE WHEN uli.status = 'completed' THEN 1 ELSE 0 END AS episodes_watched,
                uli.status,
                COALESCE(uli.last_watched_at, uli.updated_at, uli.created_at) AS last_watched_at,
                COUNT(*) OVER() AS total_items_count
            FROM user_list_items uli
            JOIN media m ON m.id = uli.media_id
            WHERE {where_clause}
            ORDER BY {order_clause}
            LIMIT :limit OFFSET :offset
        """)

    else:  # tv
        ep_cutoff_clause = ""
        if cutoff is not None:
            ep_cutoff_clause = "AND uep.watched_at >= :cutoff"
            params["cutoff"] = cutoff

        tv_filter = "COALESCE(ea.ep_count, 0) > 0" if cutoff is not None else "(COALESCE(ea.ep_count, 0) > 0 OR uli.status IN ('completed', 'watching') OR uli.rating IS NOT NULL)"
        search_filter = ""
        if clean_search:
            search_filter = "AND m.title ILIKE :search_pattern"
            params["search_pattern"] = f"%{clean_search}%"

        if sort_by == "rating":
            order_clause = "CASE WHEN rating IS NOT NULL THEN 1 ELSE 0 END DESC, rating DESC NULLS LAST, total_time_minutes DESC, item_id ASC"
        elif sort_by == "rewatch":
            order_clause = "rewatch_count DESC, total_time_minutes DESC, rating DESC NULLS LAST, item_id ASC"
        elif sort_by == "episodes":
            order_clause = "episodes_watched DESC, total_time_minutes DESC, rating DESC NULLS LAST, item_id ASC"
        elif sort_by == "recent":
            order_clause = "last_watched_at DESC NULLS LAST, total_time_minutes DESC, item_id ASC"
        elif sort_by == "title":
            order_clause = "LOWER(title) ASC, item_id ASC"
        else:  # time
            order_clause = "total_time_minutes DESC, rating DESC NULLS LAST, item_id ASC"

        if cutoff is None:
            # Nível 3: Fast-path O(1) usando contadores desnormalizados de UserListItem sem CTE
            query_sql = text(f"""
                SELECT 
                    uli.id AS item_id,
                    m.id AS media_id,
                    m.tmdb_id,
                    m.title,
                    m.media_type,
                    m.poster_path,
                    m.release_date,
                    COALESCE(m.runtime, 0) AS runtime,
                    m.genres,
                    uli.rating,
                    COALESCE(uli.rewatch_count, 0) AS rewatch_count,
                    uli.total_time_minutes,
                    uli.episodes_watched_count AS episodes_watched,
                    uli.status,
                    COALESCE(uli.last_watched_at, uli.updated_at, uli.created_at) AS last_watched_at,
                    COUNT(*) OVER() AS total_items_count
                FROM user_list_items uli
                JOIN media m ON m.id = uli.media_id
                WHERE uli.user_id = :user_uuid
                  AND m.media_type = 'tv'
                  AND (uli.episodes_watched_count > 0 OR uli.status IN ('completed', 'watching') OR uli.rating IS NOT NULL)
                  {search_filter}
                ORDER BY {order_clause}
                LIMIT :limit OFFSET :offset
            """)
        else:
            query_sql = text(f"""
                WITH ep_agg AS (
                    SELECT 
                        uep.user_list_item_id,
                        SUM(1 + COALESCE(uep.rewatch_count, 0)) AS ep_count,
                        MAX(uep.watched_at) AS max_ep_watched_at,
                        AVG(uep.rating) FILTER (WHERE uep.rating IS NOT NULL AND uep.rating > 0) AS avg_ep_rating
                    FROM user_episode_progress uep
                    JOIN user_list_items uli ON uli.id = uep.user_list_item_id
                    WHERE uli.user_id = :user_uuid
                      {ep_cutoff_clause}
                    GROUP BY uep.user_list_item_id
                ),
                tv_candidates AS (
                    SELECT 
                        uli.id AS item_id,
                        m.id AS media_id,
                        m.tmdb_id,
                        m.title,
                        m.media_type,
                        m.poster_path,
                        m.release_date,
                        COALESCE(m.runtime, 0) AS runtime,
                        m.genres,
                        COALESCE(uli.rating, ROUND(CAST(ea.avg_ep_rating AS numeric), 1)) AS rating,
                        COALESCE(uli.rewatch_count, 0) AS rewatch_count,
                        (COALESCE(m.runtime, 0) * COALESCE(ea.ep_count, 0)) AS total_time_minutes,
                        COALESCE(ea.ep_count, 0) AS episodes_watched,
                        uli.status,
                        GREATEST(
                            COALESCE(ea.max_ep_watched_at, '1970-01-01'::timestamptz),
                            COALESCE(uli.last_watched_at, uli.updated_at, uli.created_at, '1970-01-01'::timestamptz)
                        ) AS last_watched_at
                    FROM user_list_items uli
                    JOIN media m ON m.id = uli.media_id
                    LEFT JOIN ep_agg ea ON ea.user_list_item_id = uli.id
                    WHERE uli.user_id = :user_uuid
                      AND m.media_type = 'tv'
                      AND {tv_filter}
                      {search_filter}
                )
                SELECT 
                    *,
                    COUNT(*) OVER() AS total_items_count
                FROM tv_candidates
                ORDER BY {order_clause}
                LIMIT :limit OFFSET :offset
            """)

    res = await db.execute(query_sql, params)
    rows = res.fetchall()

    total_items = rows[0].total_items_count if rows else 0
    total_pages = max(1, (total_items + page_size - 1) // page_size) if total_items > 0 else 0

    page_items = []
    start = (page - 1) * page_size
    for idx, row in enumerate(rows):
        raw_genres = row.genres or []
        genres_list = []
        for g in raw_genres:
            g_name = g.get("name") if isinstance(g, dict) else str(g)
            if g_name:
                genres_list.append(normalize_genre(g_name))

        page_items.append({
            "id": row.item_id,
            "media_id": row.media_id,
            "tmdb_id": row.tmdb_id,
            "title": row.title,
            "media_type": row.media_type,
            "poster_path": row.poster_path,
            "release_date": row.release_date,
            "runtime": row.runtime,
            "genres": genres_list[:3],
            "rating": float(row.rating) if row.rating is not None else None,
            "rewatch_count": row.rewatch_count,
            "total_time_minutes": row.total_time_minutes,
            "episodes_watched": row.episodes_watched,
            "status": row.status,
            "last_watched_at": row.last_watched_at,
            "rank": start + idx + 1
        })

    output = {
        "items": page_items,
        "total_items": total_items,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "media_type": media_type,
        "sort_by": sort_by,
        "period": period
    }

    stats_cache.set(cache_key, output)
    return output


async def get_user_media_ranking(
    db: AsyncSession,
    user_id: str,
    media_type: str = "movie",
    sort_by: str = "time",
    period: str = "all",
    page: int = 1,
    page_size: int = 10,
    search: Optional[str] = None,
    background_tasks: Optional[BackgroundTasks] = None
):
    """
    Retorna o ranking de mídias do usuário com suporte a Stale-While-Revalidate (SWR).
    Se houver cache (mesmo expirado), retorna instantaneamente (<2ms) e agenda
    recomputação assíncrona em background.
    """
    try:
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return {
            "items": [],
            "total_items": 0,
            "page": page,
            "page_size": page_size,
            "total_pages": 0,
            "media_type": media_type,
            "sort_by": sort_by,
            "period": period
        }

    clean_search = (search or "").strip().lower()
    page = max(1, int(page))
    page_size = max(1, min(50, int(page_size)))

    cache_key = f"stats:{user_id}:rankings:{media_type}:{sort_by}:{period}:{page}:{page_size}:{clean_search}"
    cached_data, is_stale = stats_cache.get_with_status(cache_key)

    if cached_data is not None:
        if is_stale and cache_key not in _revalidating_ranking_keys:
            _revalidating_ranking_keys.add(cache_key)
            if background_tasks is not None:
                background_tasks.add_task(
                    recompute_and_cache_ranking,
                    user_id, media_type, sort_by, period, page, page_size, search
                )
            else:
                asyncio.create_task(
                    recompute_and_cache_ranking(
                        user_id, media_type, sort_by, period, page, page_size, search
                    )
                )
        return cached_data

    return await _compute_user_media_ranking(
        db, user_id, media_type=media_type, sort_by=sort_by, period=period, page=page, page_size=page_size, search=search
    )


_revalidating_people_keys: set = set()

async def recompute_and_cache_people_ranking(
    user_id: str,
    role: str,
    sort_by: str,
    period: str,
    page: int,
    page_size: int,
    search: Optional[str]
):
    """Recomputa o ranking de pessoas (elenco/diretores) em background e atualiza o cache."""
    clean_search = (search or "").strip().lower()
    cache_key = f"stats:{user_id}:people:{role}:{sort_by}:{period}:{page}:{page_size}:{clean_search}"
    try:
        from app.core.database import AsyncSessionLocal
        async with AsyncSessionLocal() as session:
            await _compute_user_people_ranking(session, user_id, role, sort_by, period, page, page_size, search)
    except Exception as e:
        logger.error("Erro ao revalidar people ranking em background para usuário %s: %s", user_id, e)
    finally:
        _revalidating_people_keys.discard(cache_key)

def _process_people_ranking_cpu(
    rows: list,
    role: str,
    sort_by: str,
    period: str,
    page: int,
    page_size: int,
    search: Optional[str],
    clean_search: str,
) -> dict:
    """
    Executa a agregação e ordenação de elenco/diretores em thread separada (asyncio.to_thread).
    Complexidade O(K) estrita com lookup preguiçoso de cast_ids/crew_ids.
    """
    people_map = {}
    for r in rows:
        item_time = r.total_time_minutes or 0
        if item_time == 0 and r.media_type == "movie":
            item_time = (r.runtime or 0) * (1 + (r.rewatch_count or 0))

        people_list = (r.directors or []) if role == "directors" else (r.main_cast or [])[:5]
        if not isinstance(people_list, list) or not people_list:
            continue

        id_lookup = None
        for p in people_list:
            name = p.get("name") if isinstance(p, dict) else str(p).strip()
            if not name:
                continue

            if clean_search and clean_search not in name.lower():
                continue

            entry = people_map.get(name)
            if entry is None:
                entry = {
                    "name": name,
                    "person_id": None,
                    "profile_path": None,
                    "role": role,
                    "count": 0,
                    "totalTime": 0,
                    "ratings": [],
                    "sample_titles": []
                }
                people_map[name] = entry

            entry["count"] += 1
            entry["totalTime"] += item_time
            if not entry["person_id"] or not entry["profile_path"]:
                if id_lookup is None:
                    id_lookup = {}
                    raw_ids = r.crew_ids if role == "directors" else r.cast_ids
                    if raw_ids and isinstance(raw_ids, list):
                        for c_info in raw_ids:
                            if isinstance(c_info, dict) and c_info.get("name"):
                                id_lookup[c_info["name"]] = c_info
                c_found = id_lookup.get(name)
                if c_found:
                    if not entry["person_id"] and c_found.get("person_id"):
                        entry["person_id"] = c_found["person_id"]
                    if not entry["profile_path"] and c_found.get("profile_path"):
                        entry["profile_path"] = c_found["profile_path"]
            if r.rating and r.rating > 0:
                entry["ratings"].append(r.rating)
            if len(entry["sample_titles"]) < 3 and r.title not in entry["sample_titles"]:
                entry["sample_titles"].append(r.title)

    all_people = list(people_map.values())
    for p in all_people:
        p["avgRating"] = round(sum(p["ratings"]) / len(p["ratings"]), 1) if p["ratings"] else None

    if sort_by == "time":
        all_people.sort(key=lambda x: (x["totalTime"], x["count"], x["avgRating"] or 0), reverse=True)
    elif sort_by == "rating":
        all_people.sort(key=lambda x: (x["avgRating"] is not None, x["avgRating"] or 0, x["count"], x["totalTime"]), reverse=True)
    elif sort_by == "name":
        all_people.sort(key=lambda x: x["name"].lower())
    else:  # count (default)
        all_people.sort(key=lambda x: (x["count"], x["totalTime"], x["avgRating"] or 0), reverse=True)

    total_items = len(all_people)
    total_pages = max(1, (total_items + page_size - 1) // page_size) if total_items > 0 else 0
    start = (page - 1) * page_size
    sliced = all_people[start : start + page_size]

    page_items = []
    for idx, p in enumerate(sliced):
        page_items.append({
            "rank": start + idx + 1,
            "name": p["name"],
            "person_id": p.get("person_id"),
            "profile_path": p.get("profile_path"),
            "role": p["role"],
            "count": p["count"],
            "totalTime": p["totalTime"],
            "avgRating": p["avgRating"],
            "sample_titles": p["sample_titles"]
        })

    return {
        "items": page_items,
        "total_items": total_items,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "role": role,
        "sort_by": sort_by,
        "period": period,
        "search": search
    }


async def _compute_user_people_ranking(
    db: AsyncSession,
    user_id: str,
    role: str = "cast",
    sort_by: str = "count",
    period: str = "all",
    page: int = 1,
    page_size: int = 10,
    search: Optional[str] = None
):
    try:
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return {
            "items": [],
            "total_items": 0,
            "page": page,
            "page_size": page_size,
            "total_pages": 0,
            "role": role,
            "sort_by": sort_by,
            "period": period,
            "search": search
        }

    clean_search = (search or "").strip().lower()
    page = max(1, int(page))
    page_size = max(1, min(50, int(page_size)))
    cache_key = f"stats:{user_id}:people:{role}:{sort_by}:{period}:{page}:{page_size}:{clean_search}"

    now = datetime.now(timezone.utc)
    cutoff = None
    if period == "30days":
        cutoff = now - timedelta(days=30)
    elif period == "6months":
        cutoff = now - timedelta(days=180)
    elif period == "year":
        cutoff = now - timedelta(days=365)

    params = {"user_uuid": user_uuid}
    cutoff_filter = ""
    if cutoff is not None:
        params["cutoff"] = cutoff
        cutoff_filter = "AND COALESCE(uli.last_watched_at, uli.updated_at, uli.created_at) >= :cutoff"

    # Carrega apenas as colunas de elenco ou direção necessárias para o role solicitado
    role_cols = "m.directors, m.crew_ids, NULL::json AS main_cast, NULL::json AS cast_ids" if role == "directors" else "m.main_cast, m.cast_ids, NULL::json AS directors, NULL::json AS crew_ids"

    query = text(f"""
        SELECT 
            uli.id AS item_id,
            uli.status,
            uli.rating,
            COALESCE(uli.rewatch_count, 0) AS rewatch_count,
            uli.total_time_minutes,
            uli.episodes_watched_count,
            m.title,
            m.media_type,
            COALESCE(m.runtime, 0) AS runtime,
            {role_cols}
        FROM user_list_items uli
        JOIN media m ON m.id = uli.media_id
        WHERE uli.user_id = :user_uuid
          AND (uli.episodes_watched_count > 0 OR uli.status IN ('completed', 'watching') OR uli.rating IS NOT NULL)
          {cutoff_filter}
    """)
    res = await db.execute(query, params)
    rows = res.fetchall()

    output = await asyncio.to_thread(
        _process_people_ranking_cpu,
        rows,
        role,
        sort_by,
        period,
        page,
        page_size,
        search,
        clean_search,
    )

    stats_cache.set(cache_key, output)
    return output


async def get_user_people_ranking(
    db: AsyncSession,
    user_id: str,
    role: str = "cast",
    sort_by: str = "count",
    period: str = "all",
    page: int = 1,
    page_size: int = 10,
    search: Optional[str] = None,
    background_tasks: Optional[BackgroundTasks] = None
):
    """
    Retorna o ranking paginado de elenco/diretores com suporte a Stale-While-Revalidate (SWR).
    """
    try:
        user_uuid = uuid.UUID(user_id)
    except ValueError:
        return {
            "items": [],
            "total_items": 0,
            "page": page,
            "page_size": page_size,
            "total_pages": 0,
            "role": role,
            "sort_by": sort_by,
            "period": period,
            "search": search
        }

    uid_str = str(user_uuid)
    clean_search = (search or "").strip().lower()
    page = max(1, int(page))
    page_size = max(1, min(50, int(page_size)))

    cache_key = f"stats:{uid_str}:people:{role}:{sort_by}:{period}:{page}:{page_size}:{clean_search}"
    cached_data, is_stale = stats_cache.get_with_status(cache_key)

    if cached_data is not None:
        if is_stale and cache_key not in _revalidating_people_keys and uid_str not in _pending_stats_recompute:
            _revalidating_people_keys.add(cache_key)
            asyncio.create_task(
                recompute_and_cache_people_ranking(
                    uid_str, role, sort_by, period, page, page_size, search
                )
            )
        return cached_data

    return await _compute_user_people_ranking(
        db, uid_str, role=role, sort_by=sort_by, period=period, page=page, page_size=page_size, search=search
    )



