from fastapi import APIRouter, Depends, HTTPException, Query, status, Response
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List, Optional
from pydantic import TypeAdapter

from app.core.database import get_db
from app.auth.dependencies import get_current_user_id
from app.tracking.schemas import (
    UserListItemCreate, UserListItemUpdate, UserListItemResponse, UserListItemCompactResponse,
    UserListPaginatedResponse,
    UserEpisodeProgressCreate, UserEpisodeProgressResponse, UserEpisodeRatingUpdate,
    UserEpisodeRewatchUpdate, MediaRankingResponse, PeopleRankingResponse
)
from app.tracking.services import (
    get_user_list, get_user_list_paginated, add_to_list, update_list_item, remove_from_list, add_episode_progress
)

router = APIRouter()
_user_list_compact_adapter = TypeAdapter(List[UserListItemCompactResponse])

@router.get("/my-list", response_model=List[UserListItemCompactResponse])
async def get_my_list(
    status: Optional[str] = None,
    sort_by: str = Query("recent"),
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    items = await get_user_list(db, user_id, status_filter=status, sort_by=sort_by)
    return Response(
        content=_user_list_compact_adapter.dump_json(items),
        media_type="application/json"
    )

@router.get("/my-list/paginated", response_model=UserListPaginatedResponse)
async def get_my_list_paginated(
    page: int = Query(1, ge=1),
    page_size: int = Query(24, ge=1, le=100),
    sort_by: str = Query("recent"),
    media_type: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    favorites: bool = Query(False),
    rating_filter: Optional[str] = Query(None),
    progress_filter: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    data = await get_user_list_paginated(
        db=db,
        user_id=user_id,
        page=page,
        page_size=page_size,
        sort_by=sort_by,
        media_type=media_type,
        status_filter=status,
        favorites=favorites,
        rating_filter=rating_filter,
        progress_filter=progress_filter,
        search=search,
    )
    validated = UserListPaginatedResponse.model_validate(data)
    return Response(
        content=validated.model_dump_json(),
        media_type="application/json"
    )

from fastapi import BackgroundTasks

@router.post("/my-list", response_model=UserListItemResponse, status_code=status.HTTP_201_CREATED)
async def add_item_to_list(
    item: UserListItemCreate,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    new_item = await add_to_list(db, user_id, item, background_tasks=background_tasks)
    
    # Trigger background sync for this media
    from app.calendar.sync import sync_single_media_release
    # AsyncSession doesn't work well across background tasks, so we do a quick hack
    from app.core.database import AsyncSessionLocal

    async def run_sync():
        async with AsyncSessionLocal() as session:
            await sync_single_media_release(session, new_item.media_id)
            
    background_tasks.add_task(run_sync)
    
    return new_item

@router.patch("/my-list/{item_id}", response_model=UserListItemResponse)
async def update_item(
    item_id: str,
    update_data: UserListItemUpdate,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    updated = await update_list_item(db, user_id, item_id, update_data, background_tasks=background_tasks)
    if not updated:
        raise HTTPException(status_code=404, detail="Item não encontrado")
    return updated

@router.delete("/my-list/{item_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_item(
    item_id: str,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    success = await remove_from_list(db, user_id, item_id)
    if not success:
        raise HTTPException(status_code=404, detail="Item não encontrado")
    return None

@router.post("/my-list/{item_id}/progress", response_model=UserEpisodeProgressResponse, status_code=status.HTTP_201_CREATED)
async def mark_episode_watched(
    item_id: str,
    progress: UserEpisodeProgressCreate,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    new_progress = await add_episode_progress(db, user_id, item_id, progress, background_tasks=background_tasks)
    if not new_progress:
        raise HTTPException(status_code=404, detail="Item não encontrado ou você não tem permissão")
    return new_progress

@router.post("/my-list/{item_id}/progress/bulk", status_code=status.HTTP_200_OK)
async def bulk_mark_episodes_watched(
    item_id: str,
    progress: UserEpisodeProgressCreate,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    from app.tracking.services import bulk_mark_episodes
    success = await bulk_mark_episodes(db, user_id, item_id, progress, background_tasks=background_tasks)
    if not success:
        raise HTTPException(status_code=404, detail="Item não encontrado ou falha ao marcar em lote")
    return {"status": "ok"}

@router.post("/my-list/{item_id}/progress/season/{season_number}", status_code=status.HTTP_200_OK)
async def mark_season_episodes_watched(
    item_id: str,
    season_number: int,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    from app.tracking.services import mark_season_watched
    success = await mark_season_watched(db, user_id, item_id, season_number, background_tasks=background_tasks)
    if not success:
        raise HTTPException(status_code=404, detail="Item não encontrado ou falha ao marcar temporada")
    return {"status": "ok"}

@router.post("/my-list/{item_id}/progress/season/{season_number}/rewatch", status_code=status.HTTP_200_OK)
async def rewatch_season_episodes(
    item_id: str,
    season_number: int,
    rewatch_data: UserEpisodeRewatchUpdate,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    from app.tracking.services import update_season_rewatch
    result = await update_season_rewatch(
        db, user_id, item_id, season_number, rewatch_data.rewatch_count, background_tasks=background_tasks
    )
    if not result:
        raise HTTPException(status_code=404, detail="Item não encontrado ou falha ao marcar temporada como reassistida")
    return result

@router.delete("/my-list/{item_id}/progress/season/{season_number}", status_code=status.HTTP_204_NO_CONTENT)
async def unmark_season_episodes_watched(
    item_id: str,
    season_number: int,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    from app.tracking.services import remove_season_progress
    success = await remove_season_progress(db, user_id, item_id, season_number)
    if not success:
        raise HTTPException(status_code=404, detail="Progresso da temporada não encontrado ou permissão negada")
    return None

@router.get("/my-list/{item_id}/progress", response_model=List[UserEpisodeProgressResponse])
async def get_item_episode_progress(
    item_id: str,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    from app.tracking.services import get_episode_progress
    progress = await get_episode_progress(db, user_id, item_id)
    return progress

@router.delete("/my-list/{item_id}/progress/{season_number}/{episode_number}", status_code=status.HTTP_204_NO_CONTENT)
async def unmark_episode_watched(
    item_id: str,
    season_number: int,
    episode_number: int,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    from app.tracking.services import remove_episode_progress
    success = await remove_episode_progress(db, user_id, item_id, season_number, episode_number)
    if not success:
        raise HTTPException(status_code=404, detail="Progresso não encontrado ou permissão negada")
    return None

@router.patch("/my-list/{item_id}/progress/{season_number}/{episode_number}/rating", response_model=UserEpisodeProgressResponse)
async def rate_episode(
    item_id: str,
    season_number: int,
    episode_number: int,
    rating_data: UserEpisodeRatingUpdate,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    from app.tracking.services import update_episode_rating
    prog = await update_episode_rating(db, user_id, item_id, season_number, episode_number, rating_data.rating, background_tasks=background_tasks)
    if not prog:
        raise HTTPException(status_code=404, detail="Item ou episódio não encontrado")
    return prog

@router.patch("/my-list/{item_id}/progress/{season_number}/{episode_number}/rewatch", response_model=UserEpisodeProgressResponse)
async def rewatch_episode(
    item_id: str,
    season_number: int,
    episode_number: int,
    rewatch_data: UserEpisodeRewatchUpdate,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    from app.tracking.services import update_episode_rewatch
    prog = await update_episode_rewatch(
        db, user_id, item_id, season_number, episode_number, rewatch_data.rewatch_count, background_tasks=background_tasks
    )
    if not prog:
        raise HTTPException(status_code=404, detail="Item ou episódio não encontrado")
    return prog

@router.get("/statistics")
async def get_statistics(
    response: Response,
    background_tasks: BackgroundTasks,
    period: str = "all",
    media_type: str = "all",
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    response.headers["Cache-Control"] = "private, max-age=60, stale-while-revalidate=300"
    from app.tracking.services import get_user_statistics
    stats = await get_user_statistics(
        db, user_id, period=period, media_type=media_type, background_tasks=background_tasks
    )
    return stats

@router.get("/statistics/rankings/media", response_model=MediaRankingResponse)
async def get_media_ranking(
    response: Response,
    background_tasks: BackgroundTasks,
    media_type: str = "movie",
    sort_by: str = "time",
    period: str = "all",
    page: int = 1,
    page_size: int = 10,
    search: Optional[str] = None,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    response.headers["Cache-Control"] = "private, max-age=60, stale-while-revalidate=300"
    from app.tracking.services import get_user_media_ranking
    return await get_user_media_ranking(
        db=db,
        user_id=user_id,
        media_type=media_type,
        sort_by=sort_by,
        period=period,
        page=page,
        page_size=page_size,
        search=search,
        background_tasks=background_tasks
    )

@router.get("/statistics/rankings/people", response_model=PeopleRankingResponse)
async def get_people_ranking(
    response: Response,
    background_tasks: BackgroundTasks,
    role: str = "cast",
    sort_by: str = "count",
    period: str = "all",
    page: int = 1,
    page_size: int = 10,
    search: Optional[str] = None,
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db)
):
    response.headers["Cache-Control"] = "private, max-age=60, stale-while-revalidate=300"
    from app.tracking.services import get_user_people_ranking
    return await get_user_people_ranking(
        db=db,
        user_id=user_id,
        role=role,
        sort_by=sort_by,
        period=period,
        page=page,
        page_size=page_size,
        search=search,
        background_tasks=background_tasks
    )


