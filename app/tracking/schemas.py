from pydantic import BaseModel
from typing import List, Optional, Union
from datetime import datetime
from uuid import UUID
from app.media.schemas import MediaResponse

class UserListItemBase(BaseModel):
    status: Optional[str] = "plan_to_watch"
    rating: Optional[float] = None
    rewatch_count: Optional[int] = 0
    is_favorite: Optional[bool] = False

class UserListItemCreate(UserListItemBase):
    tmdb_id: int
    media_type: str
    title: str = ""
    poster_path: Optional[str] = None
    backdrop_path: Optional[str] = None
    genres: Optional[List[str]] = []
    directors: Optional[List[str]] = []
    main_cast: Optional[List[str]] = []
    release_date: Optional[str] = None

class UserListItemUpdate(BaseModel):
    status: Optional[str] = None
    rating: Optional[float] = None
    rewatch_count: Optional[int] = None
    is_favorite: Optional[bool] = None

class NextEpisodeInfo(BaseModel):
    season_number: int
    episode_number: int
    name: Optional[str] = None
    air_date: Optional[str] = None
    is_released: bool = True

class UserListItemResponse(UserListItemBase):
    id: UUID
    user_id: UUID
    media_id: UUID
    last_watched_at: Optional[datetime]
    created_at: datetime
    updated_at: datetime
    media: MediaResponse
    is_up_to_date: Optional[bool] = None
    next_episode: Optional[Union[NextEpisodeInfo, dict]] = None

    class Config:
        from_attributes = True

class MediaCompactResponse(BaseModel):
    id: UUID
    tmdb_id: int
    media_type: str
    title: str
    poster_path: Optional[str] = None
    backdrop_path: Optional[str] = None
    release_date: Optional[str] = None

    class Config:
        from_attributes = True

class UserListItemCompactResponse(UserListItemBase):
    id: UUID
    user_id: UUID
    media_id: UUID
    last_watched_at: Optional[datetime]
    created_at: datetime
    updated_at: datetime
    media: MediaCompactResponse
    is_up_to_date: Optional[bool] = None
    next_episode: Optional[Union[NextEpisodeInfo, dict]] = None

    class Config:
        from_attributes = True

class MyListCountsResponse(BaseModel):
    all: int = 0
    plan_to_watch: int = 0
    upcoming: int = 0
    watching: int = 0
    completed: int = 0
    dropped: int = 0
    favorites: int = 0
    base_total: int = 0
    rated: int = 0
    unrated: int = 0
    up_to_date: int = 0
    pending: int = 0
    has_series: bool = False

class UserListPaginatedResponse(BaseModel):
    items: List[UserListItemCompactResponse]
    total: int
    page: int
    page_size: int
    total_pages: int
    has_more: bool
    sort_by: str
    counts: MyListCountsResponse

class UserEpisodeProgressCreate(BaseModel):
    season_number: int
    episode_number: int
    rating: Optional[float] = None
    rewatch_count: Optional[int] = 0

class UserEpisodeRatingUpdate(BaseModel):
    rating: Optional[float] = None

class UserEpisodeRewatchUpdate(BaseModel):
    rewatch_count: int = 1

class UserEpisodeProgressResponse(BaseModel):
    id: UUID
    user_list_item_id: UUID
    season_number: int
    episode_number: int
    rating: Optional[float] = None
    rewatch_count: int = 0
    watched_at: datetime

    class Config:
        from_attributes = True

class MediaRankingItem(BaseModel):
    rank: int
    id: UUID
    media_id: UUID
    tmdb_id: int
    title: str
    media_type: str
    poster_path: Optional[str] = None
    release_date: Optional[str] = None
    runtime: Optional[int] = 0
    genres: List[str] = []
    rating: Optional[float] = None
    rewatch_count: int = 0
    total_time_minutes: int = 0
    episodes_watched: int = 0
    status: str = "completed"
    last_watched_at: Optional[datetime] = None

class MediaRankingResponse(BaseModel):
    items: List[MediaRankingItem]
    total_items: int
    page: int
    page_size: int
    total_pages: int
    media_type: str
    sort_by: str
    period: str

class PeopleRankingItem(BaseModel):
    rank: int
    name: str
    person_id: Optional[int] = None
    profile_path: Optional[str] = None
    role: str
    count: int
    totalTime: int
    avgRating: Optional[float] = None
    sample_titles: List[str] = []

class PeopleRankingResponse(BaseModel):
    items: List[PeopleRankingItem]
    total_items: int
    page: int
    page_size: int
    total_pages: int
    role: str
    sort_by: str
    period: str
    search: Optional[str] = None

