import logging
from typing import Dict, Optional, List, Any, Tuple
from datetime import datetime, timezone
import math
import numpy as np

logger = logging.getLogger(__name__)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from sqlalchemy.orm import selectinload
from app.core.config import settings
from app.users.models import User
from app.tracking.models import UserListItem
from app.media.models import Media
from app.recommendation.models import UserDismissedRecommendation
from app.recommendation.vector_builder import build_sparse_vector, merge_vectors, sublinear_scale


def calculate_time_decay(action_date: Optional[datetime], half_life_days: float = 365.0) -> float:
    """
    Decaimento temporal exponencial com meia-vida padrão de 365 dias.
    lambda = ln(2) / half_life_days.
    """
    if not action_date:
        return 1.0
    now = datetime.now(timezone.utc)
    if action_date.tzinfo is None:
        action_date = action_date.replace(tzinfo=timezone.utc)
    delta_days = max(0.0, (now - action_date).total_seconds() / 86400.0)
    decay_lambda = math.log(2) / half_life_days
    return float(math.exp(-decay_lambda * delta_days))


def apply_bayesian_satisfaction_blend(
    scaled_vector: Dict[str, float],
    rating_stats: Dict[str, Tuple[float, int]],
    global_mean: float = 3.5,
    m0: float = 3.0,
    volume_weight: float = 0.55,
    satisfaction_weight: float = 0.45,
) -> Dict[str, float]:
    """
    Combina volume sublinear com Média Bayesiana de Satisfação nos grupos `genre_*` e `keyword_*`:
      A_u(f) = 0.55 * (s_f / max_g s_g) + 0.45 * (bayes_r(f) / 5.0)
    reescalado para o teto positivo do próprio grupo. Evita que gêneros de alto volume
    com nota mediana sufoquem gêneros emergentes com avaliações 4.5–5.0★.
    Atributos negativos (dealbreakers) e demais prefixos não são alterados.
    """
    if not scaled_vector or not rating_stats:
        return dict(scaled_vector)

    prior_mean = float(global_mean) if (global_mean and global_mean > 0) else 3.5
    result = dict(scaled_vector)

    for prefix in ("genre_", "keyword_"):
        pos_keys = [k for k, v in result.items() if k.startswith(prefix) and v > 0]
        if not pos_keys:
            continue
        group_max = max(result[k] for k in pos_keys)
        if group_max <= 0:
            continue

        for k in pos_keys:
            stats = rating_stats.get(k)
            if not stats:
                continue
            r_sum, r_cnt = stats
            if r_cnt <= 0:
                continue
            vol_norm = result[k] / group_max
            bayes_r = (float(r_sum) + m0 * prior_mean) / (float(r_cnt) + m0)
            sat_norm = max(0.0, min(1.0, bayes_r / 5.0))
            blended_norm = (volume_weight * vol_norm) + (satisfaction_weight * sat_norm)
            result[k] = round(blended_norm * group_max, 4)

    return result


def calculate_rating_scale(
    rating: Optional[float],
    status: Optional[str] = None,
    rewatch_count: int = 0
) -> float:
    """
    Escala de nota explícita ou status implícito:
    - Nota explícita (0 a 5 estrelas / 0 a 10 TMDB):
      5.0 -> +2.0, 4.0 -> +1.5, 3.0 -> +1.0, 2.5 -> +0.5, 2.0 -> -0.5, <= 1.5 -> -1.5 (feedback negativo)
    - Status implícito:
      completed -> +1.2, watching -> +1.0, plan_to_watch -> +0.5, dropped -> -1.0
    """
    if rating is not None:
        if rating >= 4.5:
            return 2.0
        elif rating >= 3.5:
            return 1.5
        elif rating >= 3.0:
            return 1.0
        elif rating >= 2.5:
            return 0.5
        elif rating >= 2.0:
            return -0.5
        else:
            return -1.5

    if status == "completed":
        return 1.2
    elif status == "watching":
        return 1.0
    elif status == "plan_to_watch":
        return 0.5
    elif status == "dropped":
        return -1.0

    return 1.0


def calculate_rewatch_modifier(rewatch_count: int = 0, ep_rewatches: int = 0) -> float:
    """
    Bônus logarítmico suave para rewatches múltiplos (sinal forte de apreço).
    """
    total_rewatches = max(0, rewatch_count or 0) + max(0, ep_rewatches or 0)
    if total_rewatches <= 0:
        return 1.0
    return float(min(2.5, 1.0 + 0.3 * math.log1p(total_rewatches)))


async def rebuild_user_profile(db: AsyncSession, user_id: str) -> Optional[User]:
    """
    Reconstrói o perfil do usuário (vetor esparso e embedding denso) de forma 100% idempotente,
    eliminando contagem dupla em edições e deriva vetorial (Anomalias 2.1.5 e 2.1.9 + Ideias 3 e 4).

    Utiliza:
    - UserListItem + UserDismissedRecommendation
    - Taxonomia Canônica de Gêneros Filme ↔ Série
    - Escala Sublinear: sign(S_f) * ln(1 + |S_f|)
    - Running Rocchio exato: soma positiva ponderada - (gamma = 0.25) * soma negativa
    - Top 800 chaves mais relevantes
    """
    user_result = await db.execute(select(User).where(User.id == user_id))
    user = user_result.scalars().first()
    if not user:
        return None

    # 1. Carrega todas as obras na lista do usuário
    stmt = (
        select(UserListItem)
        .options(selectinload(UserListItem.media), selectinload(UserListItem.episodes))
        .where(UserListItem.user_id == user_id)
    )
    res = await db.execute(stmt)
    list_items = res.scalars().all()

    # 2. Carrega recomendações dispensadas ativas (Snooze não expirado)
    now = datetime.now(timezone.utc)
    dismissed_res = await db.execute(
        select(UserDismissedRecommendation).where(
            UserDismissedRecommendation.user_id == user_id,
            UserDismissedRecommendation.expires_at > now
        )
    )
    dismissed_items = dismissed_res.scalars().all()

    if not list_items and not dismissed_items:
        user.feature_vector = {}
        user.embedding = None
        await db.commit()
        return user

    raw_scores: Dict[str, float] = {}
    feat_rating_stats: Dict[str, Tuple[float, int]] = {}
    global_rating_sum: float = 0.0
    global_rating_cnt: int = 0
    pos_emb_sum: Optional[np.ndarray] = None
    pos_weight_total: float = 0.0
    neg_emb_sum: Optional[np.ndarray] = None
    neg_weight_total: float = 0.0

    for item in list_items:
        media = item.media
        if not media:
            continue

        action_date = item.last_watched_at or item.updated_at or item.created_at
        time_decay = calculate_time_decay(action_date)
        rating_scale = calculate_rating_scale(item.rating, item.status, rewatch_count=item.rewatch_count)
        fav_mod = 2.0 if item.is_favorite else 1.0

        episodes_list = getattr(item, "episodes", []) or []
        ep_rewatches = sum((getattr(ep, "rewatch_count", 0) or 0) for ep in episodes_list)
        rewatch_mod = calculate_rewatch_modifier(item.rewatch_count, ep_rewatches)

        # Modificador proporcional de episódios para Séries
        episode_mod = 1.0
        if getattr(media, "media_type", None) == "tv":
            if item.status == "completed":
                episode_mod = 1.2
            else:
                ep_count = getattr(item, "episodes_watched_count", 0) or len(episodes_list)
                episode_mod = 1.0 + min(0.2, 0.2 * (ep_count / 10.0))

        item_scale = time_decay * rating_scale * fav_mod * rewatch_mod * episode_mod

        # Acumulação Esparsa
        m_vec = build_sparse_vector(media)
        for k, v in m_vec.items():
            raw_scores[k] = raw_scores.get(k, 0.0) + (v * item_scale)

        # Estatísticas de satisfação explícita para Taxa Bayesiana em gêneros e temas
        item_rating = getattr(item, "rating", None)
        if item_rating is not None and float(item_rating) > 0:
            r_val = float(item_rating)
            global_rating_sum += r_val
            global_rating_cnt += 1
            for k in m_vec:
                if k.startswith("genre_") or k.startswith("keyword_"):
                    prev_sum, prev_cnt = feat_rating_stats.get(k, (0.0, 0))
                    feat_rating_stats[k] = (prev_sum + r_val, prev_cnt + 1)

        # Acumulação Densa via Rocchio
        if media.embedding:
            m_emb = np.array(media.embedding, dtype=np.float32)
            if m_emb.shape == (settings.EMBEDDING_DIM,):
                norm_m = np.linalg.norm(m_emb)
                if norm_m > 0:
                    m_emb = m_emb / norm_m
                    if item_scale > 0:
                        if pos_emb_sum is None:
                            pos_emb_sum = item_scale * m_emb
                        else:
                            pos_emb_sum += item_scale * m_emb
                        pos_weight_total += item_scale
                    elif item_scale < 0:
                        neg_weight = abs(item_scale)
                        if neg_emb_sum is None:
                            neg_emb_sum = neg_weight * m_emb
                        else:
                            neg_emb_sum += neg_weight * m_emb
                        neg_weight_total += neg_weight

    # Penalidade suave de obras dispensadas no vetor semântico (ignora satélites quando TIER_AWARE_PENALTY_ENABLED=True)
    satellite_dismissed_keys = set()
    if dismissed_items and settings.TIER_AWARE_PENALTY_ENABLED:
        from app.recommendation.content_tier import classify_content
        d_tids = [d.tmdb_id for d in dismissed_items if getattr(d, "tmdb_id", None)]
        media_by_pair: Dict[Tuple[str, int], Media] = {}
        if d_tids:
            m_res = await db.execute(select(Media).where(Media.tmdb_id.in_(d_tids)))
            for m_row in m_res.scalars().all():
                media_by_pair[(m_row.media_type or "movie", m_row.tmdb_id)] = m_row
        for d in dismissed_items:
            pair = (getattr(d, "media_type", "movie") or "movie", getattr(d, "tmdb_id", None))
            m_row = media_by_pair.get(pair)
            if m_row is not None:
                c_tier = m_row.content_tier or classify_content(m_row)[1]
            else:
                c_tier = classify_content({"media_type": pair[0], "title": getattr(d, "title", "")})[1]
            if c_tier == "satellite":
                satellite_dismissed_keys.add(pair)

    for d in dismissed_items:
        pair = (getattr(d, "media_type", "movie") or "movie", getattr(d, "tmdb_id", None))
        if pair in satellite_dismissed_keys:
            continue
        if d.embedding:
            d_emb = np.array(d.embedding, dtype=np.float32)
            if d_emb.shape == (settings.EMBEDDING_DIM,):
                norm_d = np.linalg.norm(d_emb)
                if norm_d > 0:
                    d_emb = d_emb / norm_d
                    d_weight = 0.5
                    if neg_emb_sum is None:
                        neg_emb_sum = d_weight * d_emb
                    else:
                        neg_emb_sum += d_weight * d_emb
                    neg_weight_total += d_weight

    # Escala Sublinear + Taxa Bayesiana de Satisfação (gêneros e temas) e teto em Top 800 features
    scaled_vector: Dict[str, float] = {}
    for k, raw_v in raw_scores.items():
        s_v = sublinear_scale(raw_v)
        if abs(s_v) > 0.001:
            scaled_vector[k] = s_v

    if global_rating_cnt > 0 and feat_rating_stats:
        global_rating_mean = global_rating_sum / global_rating_cnt
        scaled_vector = apply_bayesian_satisfaction_blend(
            scaled_vector,
            feat_rating_stats,
            global_mean=global_rating_mean,
            m0=3.0,
            volume_weight=0.55,
            satisfaction_weight=0.45,
        )

    max_abs = max((abs(v) for v in scaled_vector.values()), default=1.0)
    if max_abs > 100.0:
        scaled_vector = {k: (v / max_abs) * 100.0 for k, v in scaled_vector.items()}

    if len(scaled_vector) > 800:
        sorted_feats = sorted(scaled_vector.items(), key=lambda x: abs(x[1]), reverse=True)
        scaled_vector = dict(sorted_feats[:800])

    user.feature_vector = scaled_vector

    # Centroide Denso Exato via Rocchio (gamma = 0.25 para termos negativos)
    if pos_emb_sum is not None and pos_weight_total > 0:
        u_dense = pos_emb_sum / pos_weight_total
        if neg_emb_sum is not None and neg_weight_total > 0:
            gamma = 0.25
            u_dense = u_dense - (gamma / neg_weight_total) * neg_emb_sum
        u_norm = np.linalg.norm(u_dense)
        if u_norm > 0:
            user.embedding = (u_dense / u_norm).tolist()
        else:
            user.embedding = None
    else:
        user.embedding = None

    await db.commit()
    return user


async def update_user_profile(
    db: AsyncSession, 
    user_id: str, 
    list_item: Optional[UserListItem] = None, 
    media: Optional[Media] = None,
    explicit_scale: Optional[float] = None,
    media_vector: Optional[Dict[str, float]] = None,
    update_clusters: bool = False
):
    """
    Atualiza o perfil do usuário garantindo 100% de idempotência através do rebuild_user_profile.
    Gera embedding da obra se ausente, recalcula o vetor de forma vetorizada instantânea e
    agenda atualização assíncrona de recomendações.
    """
    if media and not getattr(media, "embedding", None):
        try:
            from app.recommendation.embeddings import build_text_for_embedding, generate_embedding
            text = build_text_for_embedding(media)
            media_emb = await generate_embedding(text)
            if media_emb:
                media.embedding = media_emb
                await db.commit()
                from app.recommendation.vector_search import invalidate_vector_cache
                invalidate_vector_cache()
        except Exception as e:
            logger.warning(f"Erro ao gerar embedding de media {getattr(media, 'id', None)}: {e}")

    user = await rebuild_user_profile(db, user_id)
    if not user:
        return

    # V2: Atualização assíncrona/segura dos clusters de gosto (Personas) apenas quando solicitado
    if update_clusters:
        try:
            from app.recommendation.cluster_manager import compute_user_taste_clusters
            await compute_user_taste_clusters(db, user.id)
        except Exception:
            pass
        
    # Marca como stale, ejeta a mídia imediatamente das recomendações e aciona debounce inteligente
    try:
        from app.recommendation.service import (
            mark_user_recommendations_stale,
            eject_media_from_user_recommendations,
            notify_user_media_action,
            schedule_recommendation_computation,
        )
        if media and getattr(media, "tmdb_id", None):
            await eject_media_from_user_recommendations(
                db, user.id, media.tmdb_id, media_type=getattr(media, "media_type", None)
            )
            notify_user_media_action(user.id, media.tmdb_id, debounce_seconds=35)
        else:
            await mark_user_recommendations_stale(db, user.id)
            schedule_recommendation_computation(user.id, force=False, cooldown_seconds=1200)
    except Exception as e:
        logger.warning(f"Erro ao agendar atualização de recomendações para {user.id}: {e}")


def _extract_item_activity_date(it: UserListItem) -> datetime:
    """Retorna o timestamp mais recente de consumo da obra (incluindo progresso de episódios)."""
    candidates: List[datetime] = []
    for dt in (getattr(it, "last_watched_at", None), getattr(it, "updated_at", None), getattr(it, "created_at", None)):
        if dt is not None:
            candidates.append(dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt)

    episodes = getattr(it, "episodes", None) or []
    for ep in episodes:
        ep_dt = getattr(ep, "watched_at", None)
        if ep_dt is not None:
            candidates.append(ep_dt.replace(tzinfo=timezone.utc) if ep_dt.tzinfo is None else ep_dt)

    return max(candidates) if candidates else datetime.fromtimestamp(0, tz=timezone.utc)


async def user_has_recent_vibe_activity(
    db: AsyncSession,
    user_id: Any,
    max_age_days: float = 30.0,
) -> bool:
    """
    Verifica rapidamente se o usuário possui pelo menos 1 obra com status
    'completed' ou 'watching' movimentada nos últimos `max_age_days` dias.
    """
    import uuid
    from datetime import timedelta

    try:
        target_uuid = user_id if isinstance(user_id, uuid.UUID) else uuid.UUID(str(user_id))
    except Exception:
        return False

    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    from sqlalchemy import or_
    from app.tracking.models import UserEpisodeProgress

    stmt = (
        select(UserListItem.id)
        .outerjoin(UserEpisodeProgress, UserEpisodeProgress.user_list_item_id == UserListItem.id)
        .where(
            UserListItem.user_id == target_uuid,
            UserListItem.status.in_(("completed", "watching")),
            or_(
                UserListItem.rating.is_(None),
                UserListItem.rating >= 2.5,
            ),
            or_(
                UserListItem.last_watched_at >= cutoff,
                UserListItem.updated_at >= cutoff,
                UserListItem.created_at >= cutoff,
                UserEpisodeProgress.watched_at >= cutoff,
            ),
        )
        .limit(1)
    )
    res = await db.execute(stmt)
    return res.scalar_one_or_none() is not None


def compute_recent_vibe_profile(
    list_items: List[UserListItem],
    half_life_days: float = 14.0,
    max_age_days: float = 30.0,
    max_items: int = 15,
) -> Tuple[Dict[str, float], Optional[List[float]], List[Tuple[str, int]]]:
    """
    Calcula o perfil Rocchio de memória curta restrito ESTRITAMENTE a obras
    com status 'completed' ou 'watching' nos últimos `max_age_days` (30 dias),
    limitando às `max_items` (15) obras mais recentes para evitar diluição por import em lote.
    Passando de 30 dias, a obra não entra na vibe recente (sem fallback antigo).
    Retorna (vibe_feature_vector, vibe_embedding, recent_seed_keys).
    """
    now = datetime.now(timezone.utc)
    sorted_items = sorted(list_items, key=_extract_item_activity_date, reverse=True)

    # Filtra estritamente status ('completed', 'watching') positivos com idade <= max_age_days (30 dias)
    recent_candidates: List[UserListItem] = []
    for it in sorted_items:
        if getattr(it, "status", None) not in ("completed", "watching"):
            continue
        media = getattr(it, "media", None)
        if not media or not getattr(media, "tmdb_id", None):
            continue
        scale = calculate_rating_scale(it.rating, it.status, rewatch_count=getattr(it, "rewatch_count", 0) or 0)
        if scale <= 0:
            continue
        dt = _extract_item_activity_date(it)
        age_days = (now - dt).total_seconds() / 86400.0
        if age_days <= max_age_days:
            recent_candidates.append(it)
            if max_items and len(recent_candidates) >= max_items:
                break

    if not recent_candidates:
        return {}, None, []

    raw_scores: Dict[str, float] = {}
    pos_emb_sum: Optional[np.ndarray] = None
    pos_weight_total: float = 0.0
    seed_keys: List[Tuple[str, int]] = []

    for item in recent_candidates:
        media = item.media
        m_type = getattr(media, "media_type", "movie") or "movie"
        t_id = getattr(media, "tmdb_id", None)
        if t_id:
            seed_keys.append((m_type, t_id))

        action_date = _extract_item_activity_date(item)
        time_decay = calculate_time_decay(action_date, half_life_days=half_life_days)
        rating_scale = calculate_rating_scale(item.rating, item.status, rewatch_count=getattr(item, "rewatch_count", 0) or 0)
        fav_mod = 2.0 if item.is_favorite else 1.0

        item_scale = time_decay * rating_scale * fav_mod

        # Acumulação Esparsa
        m_vec = build_sparse_vector(media)
        for k, v in m_vec.items():
            raw_scores[k] = raw_scores.get(k, 0.0) + (v * item_scale)

        # Acumulação Densa Rocchio
        if getattr(media, "embedding", None):
            m_emb = np.array(media.embedding, dtype=np.float32)
            if m_emb.shape == (settings.EMBEDDING_DIM,):
                norm_m = np.linalg.norm(m_emb)
                if norm_m > 0:
                    m_emb = m_emb / norm_m
                    if pos_emb_sum is None:
                        pos_emb_sum = item_scale * m_emb
                    else:
                        pos_emb_sum += item_scale * m_emb
                    pos_weight_total += item_scale

    # Escala Sublinear e teto em Top 300 features (vibe focada no momento)
    scaled_vector: Dict[str, float] = {}
    for k, raw_v in raw_scores.items():
        s_v = sublinear_scale(raw_v)
        if abs(s_v) > 0.001:
            scaled_vector[k] = s_v

    max_abs = max((abs(v) for v in scaled_vector.values()), default=1.0)
    if max_abs > 100.0:
        scaled_vector = {k: (v / max_abs) * 100.0 for k, v in scaled_vector.items()}

    if len(scaled_vector) > 300:
        sorted_feats = sorted(scaled_vector.items(), key=lambda x: abs(x[1]), reverse=True)
        scaled_vector = dict(sorted_feats[:300])

    vibe_embedding = None
    if pos_emb_sum is not None and pos_weight_total > 0:
        u_norm = np.linalg.norm(pos_emb_sum)
        if u_norm > 0:
            vibe_embedding = (pos_emb_sum / u_norm).tolist()

    return scaled_vector, vibe_embedding, seed_keys


def calculate_episode_rating_scale(rating: Optional[float]) -> float:
    """
    Escala de peso para nota explícita de episódio (reaproveita calculate_rating_scale
    com amortecimento proporcional para não sobrepor a nota da série inteira).
    """
    if rating is None:
        return 0.0
    return round(calculate_rating_scale(rating) * 0.5, 2)


def _compute_list_item_scale(item: Any) -> float:
    """
    Reproduz o peso exato (item_scale) de um UserListItem na construção de `rebuild_user_profile`,
    sem disparar lazy-load assíncrono em relacionamentos não carregados.
    """
    media = getattr(item, "media", None)
    action_date = (
        getattr(item, "last_watched_at", None)
        or getattr(item, "updated_at", None)
        or getattr(item, "created_at", None)
    )
    time_decay = calculate_time_decay(action_date)
    rewatch_count = int(getattr(item, "rewatch_count", 0) or 0)
    rating_scale = calculate_rating_scale(
        getattr(item, "rating", None),
        getattr(item, "status", None),
        rewatch_count=rewatch_count,
    )
    fav_mod = 2.0 if getattr(item, "is_favorite", False) else 1.0

    episodes_list = getattr(item, "__dict__", {}).get("episodes") or []
    ep_rewatches = sum((getattr(ep, "rewatch_count", 0) or 0) for ep in episodes_list)
    rewatch_mod = calculate_rewatch_modifier(rewatch_count, ep_rewatches)

    episode_mod = 1.0
    if media is not None and getattr(media, "media_type", None) == "tv":
        if getattr(item, "status", None) == "completed":
            episode_mod = 1.2
        else:
            ep_count = getattr(item, "episodes_watched_count", 0) or len(episodes_list)
            episode_mod = 1.0 + min(0.2, 0.2 * (ep_count / 10.0))

    return float(time_decay * rating_scale * fav_mod * rewatch_mod * episode_mod)


def build_leave_one_out_profile_context(
    user_vector: Optional[Dict[str, float]],
    user_embedding: Optional[List[float]],
    active_personas: Optional[List[Dict[str, Any]]],
    user_list: Optional[List[Any]],
    media_type: str,
    tmdb_id: int,
    cand_emb: Optional[List[float]] = None,
    candidate_vector: Optional[Dict[str, float]] = None,
) -> Tuple[
    Dict[str, float],
    Optional[List[float]],
    List[Dict[str, Any]],
    Optional[List[float]],
    Optional[Dict[str, Any]],
]:
    """
    Se (media_type, tmdb_id) já faz parte da biblioteca do usuário, remove analiticamente
    em O(D) a contribuição da própria obra do vetor esparso, do centroide denso e da persona
    correspondente (protocolo Leave-One-Out), evitando autoinflação de compatibilidade.
    """
    base_vec = dict(user_vector or {})
    base_personas = list(active_personas or [])

    if not user_list:
        return base_vec, user_embedding, base_personas, cand_emb, None

    target_tid = int(tmdb_id)
    matched_item = None
    for it in user_list:
        m = getattr(it, "media", None)
        if (
            m is not None
            and getattr(m, "tmdb_id", None) == target_tid
            and getattr(m, "media_type", None) == media_type
        ):
            matched_item = it
            break

    if matched_item is None:
        return base_vec, user_embedding, base_personas, cand_emb, None

    self_media = getattr(matched_item, "media", None)
    resolved_cand_emb = cand_emb or getattr(self_media, "embedding", None)
    raw_rating = getattr(matched_item, "rating", None)
    library_context: Dict[str, Any] = {
        "in_library": True,
        "status": str(getattr(matched_item, "status", "") or ""),
        "rating": round(float(raw_rating), 1) if raw_rating is not None and float(raw_rating) > 0 else None,
        "is_favorite": bool(getattr(matched_item, "is_favorite", False)),
        "rewatch_count": int(getattr(matched_item, "rewatch_count", 0) or 0),
        "is_leave_one_out": False,
    }

    if len(user_list) <= 1:
        return base_vec, user_embedding, base_personas, resolved_cand_emb, library_context

    try:
        self_sparse = (
            build_sparse_vector(self_media) if self_media is not None else {}
        ) or dict(candidate_vector or {})
        self_scale = _compute_list_item_scale(matched_item)

        # 1. Remoção analítica exata no vetor esparso (inversão da escala sublinear)
        eff_vec = dict(base_vec)
        for k, v in self_sparse.items():
            old_sv = eff_vec.get(k)
            if old_sv is None:
                continue
            old_raw = math.copysign(math.expm1(abs(float(old_sv))), float(old_sv))
            delta = float(v) * self_scale
            if old_raw >= 0.0 and delta > 0.0:
                new_raw = max(0.0, old_raw - delta)
            elif old_raw <= 0.0 and delta < 0.0:
                new_raw = min(0.0, old_raw - delta)
            else:
                new_raw = old_raw - delta

            new_sv = sublinear_scale(new_raw)
            if abs(new_sv) > 0.001:
                eff_vec[k] = new_sv
            else:
                eff_vec.pop(k, None)

        if not eff_vec:
            eff_vec = base_vec

        # 2. Remoção exata no centroide denso global (Rocchio sobre os demais itens da lista)
        eff_emb = user_embedding
        pos_embs: List[np.ndarray] = []
        pos_weights: List[float] = []
        neg_embs: List[np.ndarray] = []
        neg_weights: List[float] = []

        for it in user_list:
            if it is matched_item:
                continue
            m = getattr(it, "media", None)
            m_emb_raw = getattr(m, "embedding", None) if m is not None else None
            if not m_emb_raw:
                continue
            w_it = _compute_list_item_scale(it)
            if w_it == 0.0:
                continue
            arr = np.asarray(m_emb_raw, dtype=np.float32)
            norm_arr = float(np.linalg.norm(arr))
            if norm_arr <= 1e-6:
                continue
            unit_arr = arr / norm_arr
            if w_it > 0:
                pos_embs.append(unit_arr)
                pos_weights.append(w_it)
            else:
                neg_embs.append(unit_arr)
                neg_weights.append(abs(w_it))

        if pos_embs:
            pos_mat = np.stack(pos_embs, axis=0)
            w_arr = np.asarray(pos_weights, dtype=np.float32)
            u_dense = np.dot(w_arr, pos_mat) / float(np.sum(w_arr))
            if neg_embs:
                neg_mat = np.stack(neg_embs, axis=0)
                nw_arr = np.asarray(neg_weights, dtype=np.float32)
                u_dense = u_dense - 0.25 * (np.dot(nw_arr, neg_mat) / float(np.sum(nw_arr)))
            u_norm = float(np.linalg.norm(u_dense))
            eff_emb = (u_dense / u_norm).tolist() if u_norm > 1e-6 else None
        elif user_embedding and resolved_cand_emb and self_scale > 0:
            # Nenhum outro item positivo possui embedding: o centroide vinha 100% da própria obra
            eff_emb = None

        # 3. Remoção analítica na Persona (cluster) à qual a obra pertence
        eff_personas = base_personas
        eligible_for_cluster = (
            library_context["status"] in ("completed", "watching", "plan_to_watch")
            or (raw_rating is not None and float(raw_rating) >= 2.5)
        )
        if eligible_for_cluster and base_personas and self_sparse:
            from app.recommendation.cluster_manager import _get_cluster_item_weight
            from app.recommendation.embeddings import calculate_cosine_similarity

            w_self = _get_cluster_item_weight(matched_item)
            cluster_weights = [
                _get_cluster_item_weight(it)
                for it in user_list
                if getattr(it, "media", None) is not None
                and (
                    getattr(it, "status", "") in ("completed", "watching", "plan_to_watch")
                    or (getattr(it, "rating", None) is not None and float(it.rating) >= 2.5)
                )
            ]
            avg_cluster_w = (
                sum(cluster_weights) / len(cluster_weights) if cluster_weights else 1.15
            )
            self_title = (getattr(self_media, "title", "") or "").strip().lower()

            best_idx: Optional[int] = None
            best_affinity = -1.0
            for idx, p in enumerate(base_personas):
                n_k = int(p.get("item_count") or 0)
                p_vec = p.get("feature_vector") or {}
                if n_k <= 1 or not p_vec:
                    continue

                matched_keys = sum(1 for k in self_sparse if float(p_vec.get(k, 0.0)) > 0.0)
                overlap = matched_keys / max(1, len(self_sparse))
                in_samples = any(
                    str(t).strip().lower() == self_title
                    for t in (p.get("sample_titles") or [])
                    if self_title
                )
                if overlap < 0.85 and not in_samples:
                    continue

                p_cent = p.get("centroid_embedding")
                if p_cent and resolved_cand_emb:
                    aff = float(calculate_cosine_similarity(p_cent, resolved_cand_emb))
                else:
                    aff = overlap
                if aff > best_affinity:
                    best_affinity = aff
                    best_idx = idx

            if best_idx is not None:
                eff_personas = list(base_personas)
                target_p = dict(eff_personas[best_idx])
                n_k = int(target_p.get("item_count") or 2)
                p_vec = dict(target_p.get("feature_vector") or {})
                est_w_total = max(w_self + 0.5, (n_k - 1) * avg_cluster_w + w_self)

                type_sum_scaled = float(p_vec.get("type_movie", 0.0)) + float(
                    p_vec.get("type_tv", 0.0)
                )
                type_sublinear_est = math.log1p(0.8 * est_w_total)
                scale_30 = (
                    (type_sum_scaled / type_sublinear_est)
                    if (type_sum_scaled > 0 and type_sublinear_est > 0)
                    else (30.0 / max(math.log1p(1.5 * est_w_total * 0.75), 0.1))
                )

                for k, v in self_sparse.items():
                    cur_val = float(p_vec.get(k, 0.0))
                    if cur_val <= 0.0:
                        continue
                    old_sublinear = cur_val / scale_30
                    old_raw = math.expm1(max(0.0, old_sublinear))
                    new_raw = max(0.0, old_raw - (float(v) * w_self))
                    new_sublinear = math.log1p(new_raw)
                    if new_sublinear > 0.01:
                        p_vec[k] = new_sublinear * scale_30
                    else:
                        p_vec.pop(k, None)

                if p_vec:
                    max_p_val = max(p_vec.values())
                    if max_p_val > 0:
                        rescale = 30.0 / max_p_val
                        p_vec = {k: round(val * rescale, 2) for k, val in p_vec.items()}
                    target_p["feature_vector"] = p_vec

                p_cent = target_p.get("centroid_embedding")
                if p_cent and resolved_cand_emb:
                    p_arr = np.asarray(p_cent, dtype=np.float32)
                    c_arr = np.asarray(resolved_cand_emb, dtype=np.float32)
                    c_norm = float(np.linalg.norm(c_arr))
                    p_norm = float(np.linalg.norm(p_arr))
                    if p_arr.shape == c_arr.shape and c_norm > 1e-6 and p_norm > 1e-6:
                        p_unit = p_arr / p_norm
                        c_unit = c_arr / c_norm
                        unnorm_factor = max(0.5, float(np.dot(p_unit, c_unit)))
                        adj_p = (est_w_total * unnorm_factor * p_unit) - (w_self * c_unit)
                        adj_p_norm = float(np.linalg.norm(adj_p))
                        if adj_p_norm > 1e-5:
                            target_p["centroid_embedding"] = (adj_p / adj_p_norm).tolist()

                eff_personas[best_idx] = target_p

        library_context["is_leave_one_out"] = True
        return eff_vec, eff_emb, eff_personas, resolved_cand_emb, library_context
    except Exception as err:
        logger.debug(f"Fallback sem Leave-One-Out para {media_type}/{tmdb_id}: {err}")
        return base_vec, user_embedding, base_personas, resolved_cand_emb, library_context



