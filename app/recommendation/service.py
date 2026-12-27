import asyncio
import hashlib
import logging
import uuid
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
from sqlalchemy import and_, delete, or_
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.future import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.attributes import flag_modified

from app.core.config import settings
from app.core.database import AsyncSessionLocal
from app.core.cache import recommendations_seen_cache
from app.recommendation.content_tier import (
    _extract_base_franchise_title,
    classify_content,
    is_tv_recap_compilation,
)
from app.recommendation.decision_classifier import (
    resolve_editorial_classification,
    evaluate_user_candidate_eligibility,
)
from app.recommendation.models import UserRecommendation, UserDismissedRecommendation
from app.recommendation.orchestrator import (
    get_personalized_recommendations,
    get_upcoming_recommendations,
    get_persona_recommendations,
)

logger = logging.getLogger(__name__)

# Conjunto em memória para evitar recálculos concorrentes para o mesmo usuário
_active_generation_users: Set[str] = set()

# Rastreamento de obras distintas recentes e tarefas de debounce por usuário
_user_recent_media_ids: Dict[str, Set[int]] = {}
_user_debounce_tasks: Dict[str, asyncio.Task] = {}

DEFAULT_COOLDOWN_SECONDS = 1200  # 20 minutos de cooldown padrão
MAX_STALE_SECONDS = 86400        # 24 horas para expiração natural
CURRENT_RECS_ALGO_VERSION = 16   # v16: fix logger NameError e user_list UnboundLocalError + guarda de _algo_version em falha

# Limites alvo e mínimos de exibição por seção do Explorar (evita queda abaixo do mínimo ao adicionar/dispensar)
EXPLORE_TARGET_PER_TYPE = 25     # Alvo por formato (25 filmes + 25 séries = 50)
EXPLORE_MIN_PER_TYPE = 8         # Mínimo visual por formato (Bento: 1 hero + 2 pódio + 5 prateleira)
RECENT_VIBE_MIN_ITEMS = 8        # Mínimo visual para "Na Sua Vibe Recente"
PERSONA_MIN_ITEMS = 8            # Mínimo visual por persona
UPCOMING_MIN_PER_TYPE = 6        # Mínimo visual por formato em próximos lançamentos

# Rodízio orgânico por descanso temporário (preserva ordem estrita de maior % sem punição permanente)
IMPRESSION_TOP_WINDOW = 12       # Conta impressão apenas na 1ª dobra (Hero + Pódio + primeira prateleira)
IMPRESSION_REST_THRESHOLD = 3    # Após 3 aparições seguidas no Top 12, entra em descanso temporário
IMPRESSION_REST_CYCLES = 2       # Descansa por 2 ciclos de geração e retorna ao topo com contador zerado


def update_impressions_with_cooldown(
    current_impressions: Optional[Dict[str, Any]],
    explore_items: Optional[List[Dict[str, Any]]],
    top_window: int = IMPRESSION_TOP_WINDOW,
    rest_threshold: int = IMPRESSION_REST_THRESHOLD,
    rest_cycles: int = IMPRESSION_REST_CYCLES,
) -> Dict[str, Any]:
    """
    Atualiza o mapa de impressões com descanso temporário e retorno (cooldown cíclico):
    - Só contabiliza obras no Top `top_window` (1ª dobra), evitando fatigar cards pouco vistos.
    - Quando uma obra atinge `rest_threshold` aparições sem ação, entra em `_resting` por
      `rest_cycles` gerações (dando lugar a novidades no carrossel sem alterar sua % real).
    - A cada ciclo fora do Top `top_window`, o descanso/contador resfria até voltar a 0,
      permitindo que obras boas retornem naturalmente ao topo.
    """
    raw = dict(current_impressions or {})
    prev_resting_raw = raw.pop("_resting", {})
    prev_bandit_arms = raw.pop("_bandit_arms", None)
    raw.pop("_algo_version", None)

    counts: Dict[str, int] = {
        str(k): int(v)
        for k, v in raw.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and int(v) > 0
    }
    resting: Dict[str, int] = {
        str(k): int(v)
        for k, v in (prev_resting_raw.items() if isinstance(prev_resting_raw, dict) else [])
        if isinstance(v, (int, float)) and not isinstance(v, bool) and int(v) > 0
    }

    # 1. Resfria obras que já estavam em descanso
    next_resting: Dict[str, int] = {}
    just_woke_up: Set[str] = set()
    for key, rem_cycles in resting.items():
        if rem_cycles > 1:
            next_resting[key] = rem_cycles - 1
        else:
            just_woke_up.add(key)
            counts.pop(key, None)

    # 2. Identifica obras exibidas na 1ª dobra (Top `top_window`) nesta geração
    top_keys: Set[str] = set()
    for it in (explore_items or [])[:top_window]:
        if not isinstance(it, dict):
            continue
        it_type = it.get("media_type", "movie")
        it_id = it.get("id") or it.get("tmdb_id")
        if it_id:
            top_keys.add(f"{it_type}:{it_id}")

    # 3. Atualiza contadores das obras exibidas no Top `top_window`
    for key in top_keys:
        if key in next_resting:
            # Estava em descanso mas precisou preencher vaga (catálogo curto); mantém o descanso
            continue
        if key in just_woke_up:
            counts[key] = 1
            continue
        next_cnt = counts.get(key, 0) + 1
        if next_cnt >= rest_threshold:
            next_resting[key] = rest_cycles
            counts.pop(key, None)
        else:
            counts[key] = next_cnt

    # 4. Resfria gradualmente obras que ficaram fora do Top `top_window`
    for key in list(counts.keys()):
        if key not in top_keys:
            cooled = counts[key] - 1
            if cooled <= 0:
                counts.pop(key, None)
            else:
                counts[key] = cooled

    # 5. Limita tamanho do JSONB preservando sempre `_resting` e `_algo_version`
    if len(counts) > 250:
        sorted_imps = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        counts = dict(sorted_imps[:200])
    if len(next_resting) > 200:
        sorted_rest = sorted(next_resting.items(), key=lambda x: x[1], reverse=True)
        next_resting = dict(sorted_rest[:150])

    result: Dict[str, Any] = dict(counts)
    if next_resting:
        result["_resting"] = next_resting
    if isinstance(prev_bandit_arms, dict) and prev_bandit_arms:
        result["_bandit_arms"] = prev_bandit_arms
    result["_algo_version"] = CURRENT_RECS_ALGO_VERSION
    return result

def sanitize_recommendation_item(item: Any) -> Any:
    """
    Remove vetores de embedding e metadados internos pesados de uma obra candidata,
    garantindo complexidade O(1) por item e payload ultraleve (~1.5 KB em vez de ~90 KB).
    Elimina o vazamento de memória e sobrecarga de CPU do Samsung Galaxy A9 ao serializar JSON.
    """
    if not isinstance(item, dict):
        return item

    # Campos internos e volumosos que NUNCA devem ser persistidos no JSONB de exibição
    # nem serializados na resposta HTTP para o frontend:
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
    return item

def sanitize_recommendation_list(items: Optional[List[Any]]) -> List[Any]:
    """
    Sanitiza uma lista de obras em O(N) in-place com O(1) de espaço auxiliar.
    """
    if not items or not isinstance(items, list):
        return items or []
    for it in items:
        sanitize_recommendation_item(it)
    return items

def check_is_bloated(items: Any) -> bool:
    """
    Verificação O(1) por amostragem para detectar se o registro persistido contém embeddings legados.
    """
    if not isinstance(items, list) or not items:
        return False
    sample = items[:3]
    for it in sample:
        if isinstance(it, dict) and ("embedding" in it or "_candidate_vector" in it or "cast" in it or "crew" in it):
            return True
    return False

async def cleanup_bloated_user_record(user_id: str) -> None:
    """
    Higieniza registros legados no PostgreSQL que foram gravados com embeddings volumosos.
    Reduz a linha JSONB de ~15MB para ~200KB no banco de forma transparente e assíncrona,
    aliviando disco, I/O e conexões do PostgreSQL no Galaxy A9.
    """
    try:
        async with AsyncSessionLocal() as session:
            record = await get_user_recommendations_record(session, user_id)
            if not record:
                return
            modified = False
            if check_is_bloated(record.explore_items):
                sanitize_recommendation_list(record.explore_items)
                flag_modified(record, "explore_items")
                modified = True
            if check_is_bloated(record.recent_vibe_items):
                sanitize_recommendation_list(record.recent_vibe_items)
                flag_modified(record, "recent_vibe_items")
                modified = True
            if record.personas_items and isinstance(record.personas_items, list):
                p_mod = False
                for p in record.personas_items:
                    if isinstance(p, dict) and p.get("recommendations") and check_is_bloated(p["recommendations"]):
                        sanitize_recommendation_list(p["recommendations"])
                        p_mod = True
                if p_mod:
                    flag_modified(record, "personas_items")
                    modified = True
            if record.upcoming_items and isinstance(record.upcoming_items, dict):
                u_mod = False
                for k in ("movies", "tv", "series"):
                    if check_is_bloated(record.upcoming_items.get(k)):
                        sanitize_recommendation_list(record.upcoming_items[k])
                        u_mod = True
                if u_mod:
                    flag_modified(record, "upcoming_items")
                    modified = True
            if modified:
                await session.commit()
                logger.info(f"[RECS-SERVICE] Registro legado de {user_id} higienizado e reduzido no PostgreSQL com sucesso.")
    except Exception as e:
        logger.warning(f"[RECS-SERVICE] Falha não-bloqueante na higienização de registro legado: {e}")

def _parse_uuid(uid: Any) -> uuid.UUID:
    if isinstance(uid, uuid.UUID):
        return uid
    return uuid.UUID(str(uid))

def check_etag_match(client_etag: Optional[str], current_etag: str) -> bool:
    """
    Verifica se o cabeçalho If-None-Match enviado pelo cliente corresponde
    ao ETag atual do recurso em conformidade com a RFC 7232.
    Lida com tags fracas (W/), aspas duplas e listas separadas por vírgula.
    """
    if not client_etag or not current_etag:
        return False
    curr_clean = current_etag.strip().lstrip("W/").strip('"')
    client_tags = [t.strip().lstrip("W/").strip('"') for t in client_etag.split(",")]
    return curr_clean in client_tags or "*" in client_tags

def _normalize_seen_keys(seen_ids: Optional[Set[Any]]) -> Set[Tuple[str, int]]:
    """
    Converte `seen_ids` em chaves canônicas `(media_type, tmdb_id)`.
    - Se já for tupla `(media_type, tmdb_id)`, preserva apenas o tipo exato (zero colisão cross-mídia).
    - Compatibilidade retroativa: se for `int` puro legado, expande para ambos os tipos.
    """
    normalized: Set[Tuple[str, int]] = set()
    if not seen_ids:
        return normalized
    for entry in seen_ids:
        if isinstance(entry, tuple) and len(entry) == 2:
            mtype = str(entry[0] or "").strip().lower()
            try:
                tid_int = int(entry[1])
            except (TypeError, ValueError):
                continue
            if mtype in ("movie", "tv"):
                normalized.add((mtype, tid_int))
            else:
                normalized.add(("movie", tid_int))
                normalized.add(("tv", tid_int))
        else:
            try:
                tid_int = int(entry)
                normalized.add(("movie", tid_int))
                normalized.add(("tv", tid_int))
            except (TypeError, ValueError):
                continue
    return normalized


def generate_recommendations_etag(
    user_id: str,
    record: Optional[Any],
    seen_ids: Optional[Set[Any]] = None,
    section: str = "explore",
    extra: str = ""
) -> str:
    """
    Gera um ETag HTTP determinístico baseado no estado de geração das recomendações
    do usuário no PostgreSQL e em todas as chaves vistas `(media_type, tmdb_id)`.
    """
    if not record:
        return f'"{hashlib.md5(f"{user_id}:{section}:empty:{extra}".encode()).hexdigest()}"'

    last_gen = (
        record.last_generated_at.isoformat()
        if getattr(record, "last_generated_at", None)
        else "none"
    )
    updated = (
        record.updated_at.isoformat()
        if getattr(record, "updated_at", None)
        else "none"
    )
    is_stale = "1" if getattr(record, "is_stale", False) else "0"

    seen_count = len(seen_ids) if seen_ids else 0
    seen_sig = ""
    if seen_ids:
        tokens = sorted(
            f"{e[0]}:{e[1]}" if (isinstance(e, tuple) and len(e) == 2) else str(e)
            for e in seen_ids
        )
        seen_sig = hashlib.md5(",".join(tokens).encode("utf-8")).hexdigest()[:12]

    raw = f"{user_id}:{section}:{last_gen}:{updated}:{is_stale}:{seen_count}:{seen_sig}:{extra}"
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()
    return f'"{digest}"'

async def get_user_recommendations_record(
    db: AsyncSession, user_id: str
) -> Optional[UserRecommendation]:
    """Busca o registro de recomendações do usuário no banco de dados."""
    u_uuid = _parse_uuid(user_id)
    stmt = select(UserRecommendation).where(UserRecommendation.user_id == u_uuid)
    result = await db.execute(stmt)
    return result.scalars().first()

async def mark_user_recommendations_stale(
    db: AsyncSession, user_id: str
) -> None:
    """Marca o registro de recomendações do usuário como desatualizado (is_stale=True)."""
    try:
        record = await get_user_recommendations_record(db, user_id)
        if record:
            record.is_stale = True
            await db.commit()
        else:
            new_record = UserRecommendation(
                user_id=_parse_uuid(user_id),
                explore_items=[],
                upcoming_items={},
                personas_items=[],
                recent_vibe_items=[],
                impressions={},
                is_stale=True,
                last_generated_at=None,
            )
            db.add(new_record)
            await db.commit()
    except Exception as e:
        logger.error(f"[RECS-SERVICE] Erro ao marcar recomendações como stale para {user_id}: {e}")

async def eject_media_from_user_recommendations(
    db: AsyncSession,
    user_id: str,
    tmdb_id: int,
    media_type: Optional[str] = None
) -> bool:
    """
    Remove imediatamente a obra com chave canônica (media_type, tmdb_id)
    de todas as recomendações salvas do usuário (explore, upcoming e personas),
    garantindo que ela suma instantaneamente sem colidir filmes e séries com mesmo ID.
    Se media_type for None, remove por tmdb_id (compatibilidade retroativa).
    """
    try:
        record = await get_user_recommendations_record(db, user_id)
        if not record:
            return False

        modified = False

        def _matches(item: Dict[str, Any]) -> bool:
            it_id = item.get("id") or item.get("tmdb_id")
            if it_id != tmdb_id:
                return False
            if media_type is not None:
                it_mtype = item.get("media_type")
                if it_mtype and it_mtype != media_type:
                    return False
            return True

        # 1. Remove de explore_items e repõe imediatamente vagas faltantes (em < 25ms, sem chamadas TMDB)
        ejected_explore_types: Set[str] = set()
        if record.explore_items:
            orig_len = len(record.explore_items)
            filtered_explore = []
            for it in record.explore_items:
                if _matches(it):
                    it_mtype = it.get("media_type")
                    if it_mtype in ("movie", "tv"):
                        ejected_explore_types.add(it_mtype)
                else:
                    filtered_explore.append(it)
            if len(filtered_explore) != orig_len:
                record.explore_items = filtered_explore
                flag_modified(record, "explore_items")
                modified = True

        # 2. Remove de upcoming_items
        ejected_upcoming_types: Set[str] = set()
        if record.upcoming_items:
            up_movies = record.upcoming_items.get("movies", [])
            up_tv = record.upcoming_items.get("tv") or record.upcoming_items.get("series") or []
            new_movies = [
                it for it in up_movies
                if not (it.get("id") == tmdb_id or it.get("tmdb_id") == tmdb_id)
                or (media_type is not None and media_type != "movie")
            ]
            new_tv = [
                it for it in up_tv
                if not (it.get("id") == tmdb_id or it.get("tmdb_id") == tmdb_id)
                or (media_type is not None and media_type != "tv")
            ]
            if len(new_movies) != len(up_movies):
                ejected_upcoming_types.add("movie")
            if len(new_tv) != len(up_tv):
                ejected_upcoming_types.add("tv")
            if ejected_upcoming_types:
                record.upcoming_items = {"movies": new_movies, "tv": new_tv}
                flag_modified(record, "upcoming_items")
                modified = True

        # 3. Remove de personas_items
        ejected_persona_indices: List[int] = []
        if record.personas_items:
            new_personas = []
            personas_changed = False
            for idx_p, persona in enumerate(record.personas_items):
                recs = persona.get("recommendations", [])
                filtered_recs = [it for it in recs if not _matches(it)]
                if len(filtered_recs) != len(recs):
                    personas_changed = True
                    ejected_persona_indices.append(idx_p)
                p_copy = dict(persona)
                p_copy["recommendations"] = filtered_recs
                new_personas.append(p_copy)
            if personas_changed:
                record.personas_items = new_personas
                flag_modified(record, "personas_items")
                modified = True

        # 4. Remove de recent_vibe_items
        ejected_from_vibe = False
        if getattr(record, "recent_vibe_items", None):
            orig_len = len(record.recent_vibe_items)
            filtered_vibe = [it for it in record.recent_vibe_items if not _matches(it)]
            if len(filtered_vibe) != orig_len:
                record.recent_vibe_items = filtered_vibe
                flag_modified(record, "recent_vibe_items")
                modified = True
                ejected_from_vibe = True

        # 5. Remove de impressions se presente
        if getattr(record, "impressions", None):
            imp_copy = dict(record.impressions)
            keys_to_del = [k for k in imp_copy if (k == str(tmdb_id) or k.endswith(f":{tmdb_id}"))]
            if keys_to_del:
                for k in keys_to_del:
                    imp_copy.pop(k, None)
                record.impressions = imp_copy
                flag_modified(record, "impressions")
                modified = True

        # 6. Reposição automática rápida para evitar que qualquer seção do Explorar caia abaixo do mínimo
        extra_excluded: Set[Tuple[str, int]] = set()
        if media_type in ("movie", "tv"):
            extra_excluded.add((media_type, int(tmdb_id)))
        else:
            extra_excluded.add(("movie", int(tmdb_id)))
            extra_excluded.add(("tv", int(tmdb_id)))

        types_to_check = ejected_explore_types or ({media_type} if media_type in ("movie", "tv") else {"movie", "tv"})
        needs_full_recompute = False
        if record.explore_items is not None:
            current_explore = list(record.explore_items)
            replenished_any = False

            for mtype in types_to_check:
                type_items = [it for it in current_explore if it.get("media_type") == mtype]
                if len(type_items) < EXPLORE_TARGET_PER_TYPE:
                    replacements = await replenish_explore_media_items(
                        db=db,
                        user_id=user_id,
                        media_type=mtype,
                        current_items=type_items,
                        target_count=EXPLORE_TARGET_PER_TYPE,
                        extra_excluded_keys=extra_excluded,
                    )
                    if replacements:
                        current_explore.extend(replacements)
                        replenished_any = True
                    if len(type_items) + len(replacements) < EXPLORE_MIN_PER_TYPE:
                        needs_full_recompute = True

            if replenished_any:
                record.explore_items = current_explore
                flag_modified(record, "explore_items")
                modified = True

        # 6.1 Reposição de "Na Sua Vibe Recente" quando sofreu ejeção
        if ejected_from_vibe and getattr(record, "recent_vibe_items", None) is not None:
            current_vibe = list(record.recent_vibe_items or [])
            if len(current_vibe) < EXPLORE_TARGET_PER_TYPE:
                explore_keys = {
                    (it.get("media_type", "movie"), int(it.get("id") or it.get("tmdb_id")))
                    for it in (record.explore_items or [])
                    if isinstance(it, dict) and (it.get("id") or it.get("tmdb_id"))
                }
                vibe_replacements = await replenish_recent_vibe_items(
                    db=db,
                    user_id=user_id,
                    current_items=current_vibe,
                    target_count=EXPLORE_TARGET_PER_TYPE,
                    extra_excluded_keys=extra_excluded | explore_keys,
                )
                if vibe_replacements:
                    current_vibe.extend(vibe_replacements)
                    record.recent_vibe_items = current_vibe
                    flag_modified(record, "recent_vibe_items")
                    modified = True
                if len(current_vibe) < RECENT_VIBE_MIN_ITEMS:
                    needs_full_recompute = True

        # 6.2 Reposição de "Facetas de Gosto" (Personas) que sofreram ejeção
        if ejected_persona_indices and record.personas_items:
            updated_personas = list(record.personas_items)
            personas_replenished = False
            base_excl = set(extra_excluded)
            for it in (record.explore_items or []):
                if isinstance(it, dict) and (it.get("id") or it.get("tmdb_id")):
                    base_excl.add((it.get("media_type", "movie"), int(it.get("id") or it.get("tmdb_id"))))
            for it in (getattr(record, "recent_vibe_items", None) or []):
                if isinstance(it, dict) and (it.get("id") or it.get("tmdb_id")):
                    base_excl.add((it.get("media_type", "movie"), int(it.get("id") or it.get("tmdb_id"))))
            for p_item in updated_personas:
                for it in (p_item.get("recommendations") or []):
                    if isinstance(it, dict) and (it.get("id") or it.get("tmdb_id")):
                        base_excl.add((it.get("media_type", "movie"), int(it.get("id") or it.get("tmdb_id"))))

            for p_idx in ejected_persona_indices:
                persona_obj = dict(updated_personas[p_idx])
                p_recs = list(persona_obj.get("recommendations") or [])
                if len(p_recs) < EXPLORE_TARGET_PER_TYPE:
                    p_repl = await replenish_persona_items(
                        db=db,
                        user_id=user_id,
                        persona=persona_obj,
                        current_items=p_recs,
                        target_count=EXPLORE_TARGET_PER_TYPE,
                        extra_excluded_keys=base_excl,
                    )
                    if p_repl:
                        p_recs.extend(p_repl)
                        persona_obj["recommendations"] = p_recs
                        updated_personas[p_idx] = persona_obj
                        personas_replenished = True
                        for r_it in p_repl:
                            if r_it.get("id"):
                                base_excl.add((r_it.get("media_type", "movie"), int(r_it["id"])))
                    if len(p_recs) < PERSONA_MIN_ITEMS:
                        needs_full_recompute = True
            if personas_replenished:
                record.personas_items = updated_personas
                flag_modified(record, "personas_items")
                modified = True

        # 6.3 Reposição de "Próximos Lançamentos" (Upcoming) que sofreram ejeção
        if ejected_upcoming_types and isinstance(record.upcoming_items, dict):
            up_movies_cur = list(record.upcoming_items.get("movies") or [])
            up_tv_cur = list(record.upcoming_items.get("tv") or record.upcoming_items.get("series") or [])
            up_replenished = False
            for umtype in ejected_upcoming_types:
                cur_list = up_movies_cur if umtype == "movie" else up_tv_cur
                if len(cur_list) < EXPLORE_TARGET_PER_TYPE:
                    u_repl = await replenish_upcoming_media_items(
                        db=db,
                        user_id=user_id,
                        media_type=umtype,
                        current_items=cur_list,
                        target_count=EXPLORE_TARGET_PER_TYPE,
                        extra_excluded_keys=extra_excluded,
                    )
                    if u_repl:
                        cur_list.extend(u_repl)
                        up_replenished = True
                    if len(cur_list) < UPCOMING_MIN_PER_TYPE:
                        needs_full_recompute = True
            if up_replenished:
                record.upcoming_items = {"movies": up_movies_cur, "tv": up_tv_cur}
                flag_modified(record, "upcoming_items")
                modified = True

        if modified:
            record.is_stale = True
            record.updated_at = datetime.now(timezone.utc)
            await db.commit()
            recommendations_seen_cache.delete_prefix(str(user_id))
            type_info = f" ({media_type})" if media_type else ""
            logger.info(f"[RECS-SERVICE] Obra tmdb_id={tmdb_id}{type_info} ejetada das recomendações de {user_id} (com reposição automática).")

        if needs_full_recompute:
            logger.info(f"[RECS-SERVICE] Catálogo local insuficiente para manter mínimo em explore de {user_id}; agendando recálculo completo.")
            schedule_recommendation_computation(str(user_id), force=True)

        return modified
    except Exception as e:
        logger.error(f"[RECS-SERVICE] Erro ao ejetar obra {tmdb_id} das recomendações de {user_id}: {e}")
        return False

def notify_user_media_action(
    user_id: str, tmdb_id: int, debounce_seconds: int = 35
) -> None:
    """
    Rastreia ações do usuário por obra para detecção inteligente:
    - Se o usuário interagir com 2 ou mais obras DIFERENTES no intervalo recente:
      agenda um recálculo com debounce curto de 35 segundos (force=True),
      garantindo que se ele adicionar múltiplos filmes em sequência,
      o sistema espere 35s após o último clique e atualize tudo com o novo gosto!
    - Se for apenas 1 obra (ex.: marcando vários episódios da mesma série),
      apenas agenda com o cooldown padrão longo para não sobrecarregar TMDB/CPU.
    """
    user_id_str = str(user_id)
    recommendations_seen_cache.delete_prefix(user_id_str)
    try:
        from app.recommendation.collaborative import invalidate_als_cache
        invalidate_als_cache()
    except Exception:
        pass
    if user_id_str not in _user_recent_media_ids:
        _user_recent_media_ids[user_id_str] = set()

    _user_recent_media_ids[user_id_str].add(tmdb_id)
    distinct_count = len(_user_recent_media_ids[user_id_str])

    # Cancela debounce anterior se houver
    if user_id_str in _user_debounce_tasks:
        task = _user_debounce_tasks.pop(user_id_str)
        if not task.done():
            task.cancel()

    # Se atingiu 2 ou mais obras distintas adicionadas/alteradas
    if distinct_count >= 2:
        logger.info(
            f"[RECS-SERVICE] Usuário {user_id_str} adicionou {distinct_count} obras distintas. "
            f"Agendando recálculo com debounce inteligente de {debounce_seconds}s..."
        )

        async def _debounced_refresh():
            try:
                await asyncio.sleep(debounce_seconds)
                logger.info(f"[RECS-SERVICE] Debounce expirado para {user_id_str}. Executando recálculo com force=True...")
                _user_recent_media_ids.pop(user_id_str, None)
                await compute_and_save_user_recommendations(user_id_str, force=True)
            except asyncio.CancelledError:
                pass
            finally:
                _user_debounce_tasks.pop(user_id_str, None)

        try:
            loop = asyncio.get_running_loop()
            _user_debounce_tasks[user_id_str] = loop.create_task(_debounced_refresh())
        except RuntimeError:
            pass
    else:
        # Apenas 1 obra alterada até agora: agenda com cooldown padrão longo
        schedule_recommendation_computation(user_id_str, force=False, cooldown_seconds=DEFAULT_COOLDOWN_SECONDS)

_user_generation_events: Dict[str, asyncio.Event] = {}

async def compute_and_save_user_recommendations(
    user_id: str,
    force: bool = False,
    cooldown_seconds: int = DEFAULT_COOLDOWN_SECONDS,
) -> Optional[Dict[str, Any]]:
    """
    Executa o pipeline completo de recomendações (Explore, Upcoming e Personas)
    e persiste os resultados diretamente na tabela user_recommendations.
    
    Respeita controle de concorrência e cooldown para evitar sobrecarga de CPU e TMDB.
    """
    user_id_str = str(user_id)
    if user_id_str in _active_generation_users:
        logger.info(f"[RECS-SERVICE] Usuário {user_id_str} já possui recálculo em andamento. Aguardando conclusão...")
        event = _user_generation_events.get(user_id_str)
        if event:
            try:
                await asyncio.wait_for(event.wait(), timeout=10.0)
            except asyncio.TimeoutError:
                pass
        async with AsyncSessionLocal() as session:
            record = await get_user_recommendations_record(session, user_id_str)
            if record:
                return {
                    "explore_items": record.explore_items,
                    "upcoming_items": record.upcoming_items,
                    "personas_items": record.personas_items,
                    "recent_vibe_items": getattr(record, "recent_vibe_items", []) or [],
                }
        return None

    _active_generation_users.add(user_id_str)
    event = asyncio.Event()
    _user_generation_events[user_id_str] = event

    try:
        async with AsyncSessionLocal() as session:
            record = await get_user_recommendations_record(session, user_id_str)
            now = datetime.now(timezone.utc)

            # Verifica cooldown se não for forçado e se já houver dados válidos
            # (0 <= elapsed protege contra clock skew quando last_generated_at ficou no futuro)
            if not force and record and record.last_generated_at:
                elapsed = (now - record.last_generated_at).total_seconds()
                has_data = bool(record.explore_items or record.personas_items)
                if 0 <= elapsed < cooldown_seconds and has_data:
                    logger.info(
                        f"[RECS-SERVICE] Usuário {user_id_str} em cooldown ({elapsed:.0f}s / {cooldown_seconds}s). Mantendo is_stale=True."
                    )
                    record.is_stale = True
                    await session.commit()
                    return {
                        "explore_items": record.explore_items,
                        "upcoming_items": record.upcoming_items,
                        "personas_items": record.personas_items,
                        "recent_vibe_items": getattr(record, "recent_vibe_items", []) or [],
                    }

            logger.info(f"[RECS-SERVICE] Iniciando geração completa de recomendações para o usuário {user_id_str}...")

            # Captura snapshots em memória ANTES de qualquer commit() interno (evita MissingGreenlet em except/guards)
            prev_explore = list(record.explore_items or []) if record else []
            prev_upcoming = dict(record.upcoming_items) if (record and isinstance(record.upcoming_items, dict)) else {}
            prev_personas = list(record.personas_items or []) if record else []
            prev_recent_vibe = list(getattr(record, "recent_vibe_items", None) or []) if record else []
            current_impressions = dict(record.impressions or {}) if record else {}
            shared_ctx: Dict[str, Any] = {}

            # Evolução automática das Personas em sessão dedicada (evita expirar objetos de `session` em caso de rollback)
            try:
                from app.recommendation.cluster_manager import compute_user_taste_clusters
                async with AsyncSessionLocal() as cluster_db:
                    await compute_user_taste_clusters(cluster_db, user_id_str)
            except Exception as cluster_err:
                logger.warning(f"[RECS-SERVICE] Erro ao evoluir personas para {user_id_str}: {cluster_err}")

            _had_section_error = False
            try:
                explore_data = await get_personalized_recommendations(
                    session, user_id_str, top_k=50, impressions_map=current_impressions, shared_context=shared_ctx
                )
            except Exception as e:
                logger.error(f"[RECS-SERVICE] Erro ao gerar explore_recommendations para {user_id_str}: {e}")
                explore_data = prev_explore
                _had_section_error = True

            _explore_keys = {(it.get("media_type", "movie"), it.get("id")) for it in (explore_data or []) if isinstance(it, dict)}

            try:
                from app.recommendation.orchestrator import get_recent_vibe_recommendations
                recent_vibe_data = await get_recent_vibe_recommendations(session, user_id_str, top_k=25, exclude_keys=_explore_keys)
            except Exception as e:
                logger.error(f"[RECS-SERVICE] Erro ao gerar recent_vibe_recommendations para {user_id_str}: {e}")
                recent_vibe_data = prev_recent_vibe

            _vibe_keys = {(it.get("media_type", "movie"), it.get("id")) for it in (recent_vibe_data or []) if isinstance(it, dict)}
            _cascade_excluded_keys = _explore_keys | _vibe_keys

            try:
                upcoming_data = await get_upcoming_recommendations(session, user_id_str, top_k_per_type=25)
            except Exception as e:
                logger.error(f"[RECS-SERVICE] Erro ao gerar upcoming_recommendations para {user_id_str}: {e}")
                upcoming_data = prev_upcoming

            try:
                personas_data = await get_persona_recommendations(
                    session, user_id_str, top_k_per_persona=25, exclude_keys=_cascade_excluded_keys, shared_context=shared_ctx
                )
            except Exception as e:
                logger.error(f"[RECS-SERVICE] Erro ao gerar persona_recommendations para {user_id_str}: {e}")
                personas_data = prev_personas
                _had_section_error = True

            # Atualiza mapa de impressões com descanso temporário e retorno (Top 12, cooldown cíclico)
            new_impressions = update_impressions_with_cooldown(current_impressions, explore_data)
            if _had_section_error:
                # Nunca avança _algo_version quando Explore/Personas caíram em erro (permite cura no próximo boot)
                prev_ver = (current_impressions or {}).get("_algo_version")
                if prev_ver is not None:
                    new_impressions["_algo_version"] = prev_ver
                else:
                    new_impressions.pop("_algo_version", None)

            # Verifica elegibilidade real de Vibe Recente (completed/watching <= 30 dias)
            from app.recommendation.profile_manager import user_has_recent_vibe_activity
            has_recent_vibe_eligible = await user_has_recent_vibe_activity(session, user_id_str, max_age_days=30.0)

            # Sanitização defensiva em O(N) para garantir que NENHUM embedding seja gravado
            # na tabela user_recommendations (reduzindo a linha JSONB de ~15MB para ~200KB no PostgreSQL)
            # Protege contra sobrescrita por resultado vazio (ex.: falha transitoria do TMDB)
            if record is not None:
                if not explore_data and prev_explore:
                    logger.warning(f"[RECS-SERVICE] explore vazio para {user_id_str}; mantendo versao anterior.")
                    explore_data = prev_explore
                if has_recent_vibe_eligible and not recent_vibe_data and prev_recent_vibe:
                    recent_vibe_data = prev_recent_vibe
                if not personas_data and prev_personas:
                    personas_data = prev_personas
                _up_empty = not isinstance(upcoming_data, dict) or not (
                    upcoming_data.get("movies") or upcoming_data.get("series") or upcoming_data.get("tv")
                )
                if _up_empty and prev_upcoming and (prev_upcoming.get("movies") or prev_upcoming.get("series") or prev_upcoming.get("tv")):
                    logger.warning(f"[RECS-SERVICE] upcoming vazio para {user_id_str}; mantendo versao anterior.")
                    upcoming_data = prev_upcoming

            sanitize_recommendation_list(explore_data)
            sanitize_recommendation_list(recent_vibe_data)
            if isinstance(upcoming_data, dict):
                sanitize_recommendation_list(upcoming_data.get("movies"))
                sanitize_recommendation_list(upcoming_data.get("series") or upcoming_data.get("tv"))
            if isinstance(personas_data, list):
                for p in personas_data:
                    if isinstance(p, dict):
                        sanitize_recommendation_list(p.get("recommendations"))

            # Verifica se o usuário possui itens na biblioteca e se alguma seção crítica ficou vazia
            from app.tracking.models import UserListItem
            has_user_items = bool(
                (await session.execute(select(UserListItem.id).where(UserListItem.user_id == _parse_uuid(user_id_str)).limit(1))).scalar_one_or_none()
            )
            final_up_empty = not isinstance(upcoming_data, dict) or not (
                upcoming_data.get("movies") or upcoming_data.get("series") or upcoming_data.get("tv")
            )
            should_remain_stale = bool(
                has_user_items and (not explore_data or final_up_empty or (has_recent_vibe_eligible and not recent_vibe_data))
            )

            # Salva na tabela
            if record is None:
                record = UserRecommendation(
                    user_id=_parse_uuid(user_id_str),
                    explore_items=explore_data,
                    upcoming_items=upcoming_data,
                    personas_items=personas_data,
                    recent_vibe_items=recent_vibe_data,
                    impressions=new_impressions,
                    is_stale=should_remain_stale,
                    last_generated_at=now,
                )
                session.add(record)
            else:
                record.explore_items = explore_data
                record.upcoming_items = upcoming_data
                record.personas_items = personas_data
                record.recent_vibe_items = recent_vibe_data
                record.impressions = new_impressions
                record.is_stale = should_remain_stale
                record.last_generated_at = now
                flag_modified(record, "explore_items")
                flag_modified(record, "upcoming_items")
                flag_modified(record, "personas_items")
                flag_modified(record, "recent_vibe_items")
                flag_modified(record, "impressions")

            await session.commit()
            logger.info(f"[RECS-SERVICE] Recomendações atualizadas e persistidas com sucesso no banco para {user_id_str}.")

            return {
                "explore_items": record.explore_items,
                "upcoming_items": record.upcoming_items,
                "personas_items": record.personas_items,
                "recent_vibe_items": record.recent_vibe_items,
            }

    except Exception as e:
        logger.exception(f"[RECS-SERVICE] Erro crítico ao processar recomendações para {user_id_str}: {e}")
        return None
    finally:
        _active_generation_users.discard(user_id_str)
        evt = _user_generation_events.pop(user_id_str, None)
        if evt:
            evt.set()

def schedule_recommendation_computation(
    user_id: str,
    force: bool = False,
    cooldown_seconds: int = DEFAULT_COOLDOWN_SECONDS,
) -> None:
    """Dispara o recálculo em segundo plano via asyncio task de forma desacoplada."""
    user_id_str = str(user_id)
    if user_id_str in _active_generation_users:
        return
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(
            compute_and_save_user_recommendations(
                user_id=user_id_str,
                force=force,
                cooldown_seconds=cooldown_seconds,
            )
        )
    except RuntimeError:
        asyncio.run(
            compute_and_save_user_recommendations(
                user_id=user_id_str,
                force=force,
                cooldown_seconds=cooldown_seconds,
            )
        )

async def run_recommendations_daily_sync_loop(interval_hours: int = 24):
    """
    Loop periódico de 24 horas que atualiza as recomendações de todos os usuários
    no banco de dados em segundo plano, garantindo que mesmo usuários inativos
    tenham recomendações frescas com novidades do TMDB todos os dias.
    No boot inicial (t=6s), cura prioritariamente registros ausentes, stale ou incompletos.
    """
    from app.users.models import User
    from app.tracking.models import UserListItem
    logger.info(f"[RECS-CRON] Iniciando rotina diária de recomendações (intervalo: {interval_hours}h)...")
    
    await asyncio.sleep(6)
    first_boot_pass = True

    while True:
        try:
            now = datetime.now(timezone.utc)
            async with AsyncSessionLocal() as session:
                if first_boot_pass:
                    # No boot, foca apenas em usuários com itens na lista cujo cache está ausente, expirado, stale ou incompleto
                    active_res = await session.execute(select(UserListItem.user_id).distinct())
                    candidate_uids = [str(r[0]) for r in active_res.all() if r[0]]
                    recs_res = await session.execute(select(UserRecommendation))
                    recs_by_uid = {str(r.user_id): r for r in recs_res.scalars().all()}

                    from app.recommendation.profile_manager import user_has_recent_vibe_activity, rebuild_user_profile
                    user_ids = []
                    needs_profile_rebuild = set()
                    for uid in candidate_uids:
                        rec = recs_by_uid.get(uid)
                        if rec is None or rec.is_stale or not rec.explore_items:
                            user_ids.append(uid)
                            continue
                        if (rec.impressions or {}).get("_algo_version") != CURRENT_RECS_ALGO_VERSION:
                            user_ids.append(uid)
                            needs_profile_rebuild.add(uid)
                            continue
                        if not getattr(rec, "recent_vibe_items", None):
                            if await user_has_recent_vibe_activity(session, uid, max_age_days=30.0):
                                user_ids.append(uid)
                                continue
                        up = rec.upcoming_items if isinstance(rec.upcoming_items, dict) else {}
                        if not (up.get("movies") or up.get("tv") or up.get("series")):
                            user_ids.append(uid)
                            continue
                        if rec.last_generated_at is None:
                            user_ids.append(uid)
                            continue
                        elapsed = (now - rec.last_generated_at).total_seconds()
                        if elapsed > interval_hours * 3600 or elapsed < -60:
                            user_ids.append(uid)
                else:
                    result = await session.execute(select(User.id))
                    user_ids = [str(uid) for uid in result.scalars().all()]
                    needs_profile_rebuild = set()

            if user_ids:
                logger.info(
                    f"[RECS-CRON] {'Heal de boot' if first_boot_pass else 'Sincronização diária'} disparado para {len(user_ids)} usuários."
                )
                for uid in user_ids:
                    try:
                        if uid in needs_profile_rebuild:
                            async with AsyncSessionLocal() as prof_session:
                                await rebuild_user_profile(prof_session, _parse_uuid(uid))
                        await compute_and_save_user_recommendations(uid, force=True)
                        await asyncio.sleep(4)
                    except Exception as err:
                        logger.warning(f"[RECS-CRON] Erro ao sincronizar recomendações para usuário {uid}: {err}")
                logger.info("[RECS-CRON] Ciclo de recomendações finalizado com sucesso.")
            else:
                logger.info("[RECS-CRON] Todos os registros de recomendações já estão completos no boot.")

            first_boot_pass = False
        except asyncio.CancelledError:
            logger.info("[RECS-CRON] Loop de recomendações cancelado.")
            break
        except Exception as e:
            logger.error(f"[RECS-CRON] Erro inesperado na rotina diária de recomendações: {e}")

        # Aguarda 24 horas
        await asyncio.sleep(interval_hours * 3600)

async def dismiss_recommendation(
    db: AsyncSession,
    user_id: str,
    tmdb_id: int,
    media_type: str,
    title: str = "",
    poster_path: Optional[str] = None,
    days_snooze: int = 180,
) -> UserDismissedRecommendation:
    """
    Registra uma obra como dispensada ('Não tenho interesse') com Snooze de 6 a 12 meses.
    Tenta capturar o embedding da obra para proteção semântica fina, propaga a exclusão
    (write-through permanente com origin='recommendation') para universos seguidos que
    contenham a obra e ejeta a obra imediatamente do carrossel do usuário.
    """
    u_uuid = _parse_uuid(user_id)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(days=days_snooze)

    # 1. Tenta recuperar embedding da mídia se já estiver no banco
    embedding = None
    try:
        from app.media.models import Media
        stmt = select(Media.embedding, Media.title, Media.poster_path).where(
            Media.tmdb_id == tmdb_id,
            Media.media_type == media_type,
        )
        res = await db.execute(stmt)
        row = res.first()
        if row:
            embedding = row[0]
            if not title and row[1]:
                title = row[1]
            if not poster_path and row[2]:
                poster_path = row[2]
    except Exception as e:
        logger.warning(f"[RECS-SERVICE] Falha ao buscar embedding de mídia local {tmdb_id}: {e}")

    # 2. Busca se já existe registro de dispensa anterior para atualizar
    stmt = select(UserDismissedRecommendation).where(
        UserDismissedRecommendation.user_id == u_uuid,
        UserDismissedRecommendation.tmdb_id == tmdb_id,
        UserDismissedRecommendation.media_type == media_type,
    )
    res = await db.execute(stmt)
    dismissed = res.scalars().first()

    if dismissed:
        dismissed.expires_at = expires_at
        dismissed.created_at = now
        if embedding:
            dismissed.embedding = embedding
        if title:
            dismissed.title = title
        if poster_path:
            dismissed.poster_path = poster_path
    else:
        dismissed = UserDismissedRecommendation(
            user_id=u_uuid,
            tmdb_id=tmdb_id,
            media_type=media_type,
            title=title or "Sem título",
            poster_path=poster_path,
            embedding=embedding,
            expires_at=expires_at,
            created_at=now,
        )
        db.add(dismissed)

    # 2.1 Write-through para todos os universos conhecidos que contêm esta obra (seguidos ou não)
    #     Usa index_elements no ON CONFLICT para preservar origin='universe' sem depender do nome da constraint
    hidden_in_universes: List[str] = []
    removed_untouched_from_library = False
    if settings.HIDDEN_SYNC_ENABLED:
        try:
            from app.universes.models import Universe, UniverseItem, UserUniverse, UserUniverseIgnoredItem
            u_stmt = (
                select(Universe.id, Universe.name, UserUniverse.id)
                .join(UniverseItem, UniverseItem.universe_id == Universe.id)
                .outerjoin(
                    UserUniverse,
                    and_(UserUniverse.universe_id == Universe.id, UserUniverse.user_id == u_uuid),
                )
                .where(
                    UniverseItem.tmdb_id == tmdb_id,
                    UniverseItem.media_type == media_type,
                )
            )
            u_res = await db.execute(u_stmt)
            matched_rows = u_res.all()
            if matched_rows:
                matched_by_id: Dict[uuid.UUID, Tuple[str, bool]] = {}
                for row in matched_rows:
                    uid = row[0]
                    uname = row[1] or ""
                    is_fol = bool(row[2]) if len(row) > 2 else False
                    prev = matched_by_id.get(uid)
                    matched_by_id[uid] = (uname or (prev[0] if prev else ""), is_fol or (prev[1] if prev else False))

                values_to_insert = [
                    {
                        "id": uuid.uuid4(),
                        "user_id": u_uuid,
                        "universe_id": uid,
                        "tmdb_id": tmdb_id,
                        "media_type": media_type,
                        "origin": "recommendation",
                    }
                    for uid in matched_by_id.keys()
                ]
                ins_stmt = (
                    pg_insert(UserUniverseIgnoredItem)
                    .values(values_to_insert)
                    .on_conflict_do_nothing(
                        index_elements=["user_id", "universe_id", "tmdb_id", "media_type"]
                    )
                )
                await db.execute(ins_stmt)

                seen_names: Set[str] = set()
                any_followed = False
                for uname, is_fol in matched_by_id.values():
                    if is_fol:
                        any_followed = True
                    if uname and uname not in seen_names:
                        seen_names.add(uname)
                        hidden_in_universes.append(uname)

                # Se seguia algum universo e a obra estava apenas em plan_to_watch/upcoming sem progresso, remove da biblioteca
                if any_followed:
                    from sqlalchemy.orm import selectinload as _selectinload
                    from app.tracking.models import UserListItem
                    from app.media.models import Media as _Media
                    li_res = await db.execute(
                        select(UserListItem)
                        .join(_Media, UserListItem.media_id == _Media.id)
                        .options(_selectinload(UserListItem.episodes))
                        .where(
                            UserListItem.user_id == u_uuid,
                            _Media.tmdb_id == tmdb_id,
                            _Media.media_type == media_type,
                        )
                    )
                    li_obj = li_res.scalars().first()
                    if li_obj and li_obj.status in ("plan_to_watch", "upcoming"):
                        has_prog = (
                            bool(li_obj.rating and li_obj.rating > 0)
                            or bool(li_obj.is_favorite)
                            or bool(li_obj.rewatch_count and li_obj.rewatch_count > 0)
                            or bool(li_obj.episodes_watched_count and li_obj.episodes_watched_count > 0)
                            or bool(li_obj.episodes)
                        )
                        if not has_prog:
                            await db.delete(li_obj)
                            removed_untouched_from_library = True
        except Exception as e:
            logger.warning(f"[RECS-SERVICE] Falha ao propagar dismiss para universos de {user_id}: {e}")

    await db.commit()
    if removed_untouched_from_library:
        try:
            from app.tracking.services import invalidate_user_stats_cache
            invalidate_user_stats_cache(str(user_id))
        except Exception:
            pass
    await db.refresh(dismissed)
    setattr(dismissed, "_hidden_in_universes", hidden_in_universes)

    # 3. Ejetar imediatamente dos carrosséis salvos com chave canônica (media_type, tmdb_id)
    await eject_media_from_user_recommendations(db, user_id, tmdb_id, media_type=media_type)
    recommendations_seen_cache.delete_prefix(str(user_id))

    logger.info(f"[RECS-SERVICE] Obra {media_type} tmdb_id={tmdb_id} dispensada pelo usuário {user_id} com snooze até {expires_at}.")
    return dismissed

async def undismiss_recommendation_detailed(
    db: AsyncSession,
    user_id: str,
    tmdb_id: int,
    media_type: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Remove uma obra da lista de dispensadas, remove ignorados automáticos com
    origin='recommendation' (preservando origin='universe') e, se aplicável,
    re-adiciona a obra à biblioteca caso o universo seguido tenha auto_add=True.
    """
    u_uuid = _parse_uuid(user_id)
    stmt = select(UserDismissedRecommendation).where(
        UserDismissedRecommendation.user_id == u_uuid,
        UserDismissedRecommendation.tmdb_id == tmdb_id,
    )
    if media_type:
        stmt = stmt.where(UserDismissedRecommendation.media_type == media_type)

    res = await db.execute(stmt)
    records = res.scalars().all()
    if not records:
        return {"restored": False, "restored_universes": [], "added_to_library": False}

    restored_types = {getattr(r, "media_type", None) or (media_type or "movie") for r in records}
    for r in records:
        await db.delete(r)

    restored_universes: List[str] = []
    added_to_library = False

    if settings.HIDDEN_SYNC_ENABLED:
        try:
            from app.universes.models import Universe, UniverseItem, UserUniverse, UserUniverseIgnoredItem
            from app.media.models import Media
            from app.tracking.models import UserListItem
            from app.core.utils import is_date_released
            from app.tracking.services import invalidate_user_stats_cache

            ign_stmt = (
                select(UserUniverseIgnoredItem, Universe, UserUniverse)
                .join(Universe, Universe.id == UserUniverseIgnoredItem.universe_id)
                .outerjoin(
                    UserUniverse,
                    and_(UserUniverse.universe_id == Universe.id, UserUniverse.user_id == u_uuid),
                )
                .where(
                    UserUniverseIgnoredItem.user_id == u_uuid,
                    UserUniverseIgnoredItem.tmdb_id == tmdb_id,
                    UserUniverseIgnoredItem.origin == "recommendation",
                )
            )
            if media_type:
                ign_stmt = ign_stmt.where(UserUniverseIgnoredItem.media_type == media_type)

            ign_res = await db.execute(ign_stmt)
            ign_rows = ign_res.all()

            seen_univ_names: Set[str] = set()
            auto_add_types: Dict[str, uuid.UUID] = {}
            for ign_row, univ, user_univ in ign_rows:
                await db.delete(ign_row)
                if univ and univ.name and univ.name not in seen_univ_names:
                    seen_univ_names.add(univ.name)
                    restored_universes.append(univ.name)
                if user_univ is not None and user_univ.auto_add:
                    mtype_key = ign_row.media_type or media_type or "movie"
                    if mtype_key not in auto_add_types:
                        auto_add_types[mtype_key] = univ.id

            await db.flush()

            for mtype_key, univ_id in auto_add_types.items():
                # Não auto-adiciona se ainda restar algum ignore manual ('universe') em outro universo
                rem_stmt = select(UserUniverseIgnoredItem.id).where(
                    UserUniverseIgnoredItem.user_id == u_uuid,
                    UserUniverseIgnoredItem.tmdb_id == tmdb_id,
                    UserUniverseIgnoredItem.media_type == mtype_key,
                    UserUniverseIgnoredItem.origin == "universe",
                )
                rem_res = await db.execute(rem_stmt)
                if rem_res.scalars().first() is not None:
                    continue

                # Verifica se já existe na biblioteca do usuário
                existing_li_stmt = (
                    select(UserListItem.id)
                    .join(Media, UserListItem.media_id == Media.id)
                    .where(
                        UserListItem.user_id == u_uuid,
                        Media.tmdb_id == tmdb_id,
                        Media.media_type == mtype_key,
                    )
                )
                existing_li_res = await db.execute(existing_li_stmt)
                if existing_li_res.scalars().first() is not None:
                    continue

                # Busca Media existente ou cria a partir do UniverseItem
                m_stmt = select(Media).where(Media.tmdb_id == tmdb_id, Media.media_type == mtype_key)
                m_res = await db.execute(m_stmt)
                media_obj = m_res.scalars().first()
                if not media_obj:
                    ui_stmt = select(UniverseItem, Universe).join(Universe, Universe.id == UniverseItem.universe_id).where(
                        UniverseItem.universe_id == univ_id,
                        UniverseItem.tmdb_id == tmdb_id,
                        UniverseItem.media_type == mtype_key,
                    )
                    ui_res = await db.execute(ui_stmt)
                    ui_row = ui_res.first()
                    if ui_row:
                        ui_obj, u_obj = ui_row
                        media_obj = Media(
                            tmdb_id=ui_obj.tmdb_id,
                            media_type=ui_obj.media_type,
                            title=ui_obj.title,
                            poster_path=ui_obj.poster_path,
                            backdrop_path=ui_obj.backdrop_path,
                            release_date=ui_obj.release_date,
                            collection_name=ui_obj.collection_name,
                            universe_key=u_obj.universe_key,
                            universe_name=u_obj.name,
                        )
                        fmt, tier = classify_content(media_obj)
                        media_obj.content_format = fmt
                        media_obj.content_tier = tier
                        db.add(media_obj)
                        await db.flush()

                if media_obj:
                    is_rel = is_date_released(media_obj.release_date)
                    final_status = "plan_to_watch" if is_rel else "upcoming"
                    db.add(
                        UserListItem(
                            user_id=u_uuid,
                            media_id=media_obj.id,
                            status=final_status,
                        )
                    )
                    added_to_library = True
        except Exception as e:
            logger.warning(f"[RECS-SERVICE] Falha ao sincronizar restauração com universos de {user_id}: {e}")

    await db.commit()
    if added_to_library:
        try:
            from app.tracking.services import invalidate_user_stats_cache
            invalidate_user_stats_cache(str(user_id))
        except Exception:
            pass

    await mark_user_recommendations_stale(db, str(user_id))
    recommendations_seen_cache.delete_prefix(str(user_id))
    logger.info(
        f"[RECS-SERVICE] Obra {media_type or ','.join(sorted(restored_types))} tmdb_id={tmdb_id} "
        f"restaurada para usuário {user_id} (universos={restored_universes}, library={added_to_library})."
    )
    return {
        "restored": True,
        "restored_universes": restored_universes,
        "added_to_library": added_to_library,
    }


async def undismiss_recommendation(
    db: AsyncSession,
    user_id: str,
    tmdb_id: int,
    media_type: Optional[str] = None,
) -> bool:
    """Compatibilidade retroativa: restaura a recomendação e retorna True/False."""
    res = await undismiss_recommendation_detailed(db, user_id, tmdb_id, media_type=media_type)
    return bool(res.get("restored"))

async def get_active_dismissed_media_keys(
    db: AsyncSession,
    user_id: str,
) -> Set[Tuple[str, int]]:
    """
    Retorna o conjunto de chaves canônicas (media_type, tmdb_id) ativas com dispensa vigente
    (dentro do prazo de snooze), prevenindo colisão entre filmes e séries com mesmo id.
    """
    try:
        u_uuid = _parse_uuid(user_id)
        now = datetime.now(timezone.utc)
        stmt = select(UserDismissedRecommendation.media_type, UserDismissedRecommendation.tmdb_id).where(
            UserDismissedRecommendation.user_id == u_uuid,
            UserDismissedRecommendation.expires_at > now,
        )
        res = await db.execute(stmt)
        return {(row[0], row[1]) for row in res.all()}
    except Exception as e:
        logger.error(f"[RECS-SERVICE] Erro ao buscar chaves dispensadas para {user_id}: {e}")
        return set()

async def get_universe_ignored_media_keys(
    db: AsyncSession,
    user_id: str,
) -> Set[Tuple[str, int]]:
    """
    Retorna o conjunto de chaves canônicas (media_type, tmdb_id) ocultadas pelo usuário
    em qualquer universo (via índice ix_uuii_user_tmdb).
    """
    try:
        from app.universes.models import UserUniverseIgnoredItem
        u_uuid = _parse_uuid(user_id)
        stmt = (
            select(UserUniverseIgnoredItem.media_type, UserUniverseIgnoredItem.tmdb_id)
            .where(UserUniverseIgnoredItem.user_id == u_uuid)
            .distinct()
        )
        res = await db.execute(stmt)
        return {(row[0] or "movie", row[1]) for row in res.all()}
    except Exception as e:
        logger.error(f"[RECS-SERVICE] Erro ao buscar ocultos de universos para {user_id}: {e}")
        return set()


async def get_hidden_media_keys(
    db: AsyncSession,
    user_id: str,
) -> Set[Tuple[str, int]]:
    """
    Retorna a união (com cache TTL) de:
    - Recomendações dispensadas ativas (snooze vigente)
    - Obras ocultadas em qualquer universo (quando HIDDEN_SYNC_ENABLED=True)
    Usa prefixo '{user_id}:hidden_keys' para invalidação automática via delete_prefix(str(user_id)).
    """
    cache_key = f"{str(user_id)}:hidden_keys"
    cached_val, is_stale = recommendations_seen_cache.get_with_status(cache_key)
    if not is_stale and cached_val is not None:
        return set(cached_val)

    active_dismissed = await get_active_dismissed_media_keys(db, user_id)
    if settings.HIDDEN_SYNC_ENABLED:
        univ_ignored = await get_universe_ignored_media_keys(db, user_id)
        hidden = active_dismissed | univ_ignored
    else:
        hidden = active_dismissed

    recommendations_seen_cache.set(cache_key, hidden)
    return set(hidden)


async def get_hidden_tmdb_ids(
    db: AsyncSession,
    user_id: str,
) -> Set[int]:
    """Retorna os tmdb_ids ocultos (união de recomendações dispensadas e universos)."""
    keys = await get_hidden_media_keys(db, user_id)
    return {k[1] for k in keys}


async def get_active_dismissed_tmdb_ids(
    db: AsyncSession,
    user_id: str,
) -> Set[int]:
    """Retorna o conjunto de tmdb_ids ativos com dispensa vigente (dentro do prazo de snooze)."""
    keys = await get_active_dismissed_media_keys(db, user_id)
    return {k[1] for k in keys}

async def get_user_dismissed_records(
    db: AsyncSession,
    user_id: str,
    limit: int = 100,
) -> List[UserDismissedRecommendation]:
    """Retorna todos os registros de dispensas ativas do usuário para a tela de configurações/perfil."""
    u_uuid = _parse_uuid(user_id)
    now = datetime.now(timezone.utc)
    stmt = (
        select(UserDismissedRecommendation)
        .where(
            UserDismissedRecommendation.user_id == u_uuid,
            UserDismissedRecommendation.expires_at > now,
        )
        .order_by(UserDismissedRecommendation.created_at.desc())
        .limit(limit)
    )
    res = await db.execute(stmt)
    return list(res.scalars().all())


MAX_PENALTY_SNAPSHOTS = 200


async def build_enriched_dismissed_snapshots(
    db: AsyncSession,
    dismissed_records: List[UserDismissedRecommendation],
    user_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Constrói snapshots em memória dos itens dispensados (e core ocultos em universos)
    enriquecidos com metadados, content_format e content_tier da tabela Media em 1 query batch.
    """
    recs_list = list(dismissed_records or [])[:MAX_PENALTY_SNAPSHOTS]
    rec_pairs: Set[Tuple[str, int]] = {
        ((getattr(r, "media_type", "movie") or "movie"), getattr(r, "tmdb_id", None))
        for r in recs_list
        if getattr(r, "tmdb_id", None)
    }

    univ_ignored_rows: List[Tuple[str, int, Any]] = []
    if user_id and settings.TIER_AWARE_PENALTY_ENABLED and len(recs_list) < MAX_PENALTY_SNAPSHOTS:
        try:
            from app.universes.models import UserUniverseIgnoredItem
            u_uuid = _parse_uuid(user_id)
            remaining_cap = MAX_PENALTY_SNAPSHOTS - len(recs_list)
            ign_res = await db.execute(
                select(
                    UserUniverseIgnoredItem.media_type,
                    UserUniverseIgnoredItem.tmdb_id,
                    UserUniverseIgnoredItem.created_at,
                )
                .where(
                    UserUniverseIgnoredItem.user_id == u_uuid,
                    UserUniverseIgnoredItem.origin == "universe",
                )
                .order_by(UserUniverseIgnoredItem.created_at.desc())
                .limit(remaining_cap * 2)
            )
            seen_u_pairs: Set[Tuple[str, int]] = set(rec_pairs)
            for mtype, tid, created_at in ign_res.all():
                pair = (mtype or "movie", tid)
                if tid and pair not in seen_u_pairs:
                    seen_u_pairs.add(pair)
                    univ_ignored_rows.append((pair[0], tid, created_at))
                    if len(univ_ignored_rows) >= remaining_cap:
                        break
        except Exception as e:
            logger.warning(f"[RECS-SERVICE] Falha ao carregar ocultos de universo para snapshot de {user_id}: {e}")

    if not recs_list and not univ_ignored_rows:
        return []

    media_meta_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    try:
        from app.media.models import Media as MediaModel
        tids = list(
            {
                *(getattr(r, "tmdb_id", None) for r in recs_list if getattr(r, "tmdb_id", None)),
                *(tid for _, tid, _ in univ_ignored_rows),
            }
        )
        if tids:
            res = await db.execute(
                select(
                    MediaModel.media_type,
                    MediaModel.tmdb_id,
                    MediaModel.title,
                    MediaModel.keywords,
                    MediaModel.genres,
                    MediaModel.runtime,
                    MediaModel.content_tier,
                    MediaModel.content_format,
                    MediaModel.universe_key,
                    MediaModel.collection_tmdb_id,
                    MediaModel.embedding,
                    MediaModel.decision_metadata,
                ).where(MediaModel.tmdb_id.in_(tids))
            )
            for (
                mtype,
                tid,
                mtitle,
                mkws,
                mgenres,
                mruntime,
                mtier,
                mfmt,
                muniv,
                mcol,
                memb,
                m_dm,
            ) in res.all():
                resolved_info = resolve_editorial_classification(
                    {
                        "media_type": mtype or "movie",
                        "title": mtitle,
                        "keywords_list": mkws or [],
                        "genres": mgenres or [],
                        "runtime": mruntime or 0,
                        "universe_key": muniv,
                        "collection_tmdb_id": mcol,
                        "decision_metadata": m_dm,
                    }
                )
                if m_dm:
                    resolved_fmt = resolved_info["content_format"]
                    resolved_tier = resolved_info["content_tier"]
                elif mfmt and mtier:
                    resolved_fmt, resolved_tier = mfmt, mtier
                else:
                    resolved_fmt = resolved_info["content_format"]
                    resolved_tier = resolved_info["content_tier"]
                media_meta_map[(mtype or "movie", tid)] = {
                    "title": mtitle,
                    "keywords_list": mkws or [],
                    "genres": mgenres or [],
                    "runtime": mruntime or 0,
                    "content_tier": resolved_tier,
                    "content_format": resolved_fmt,
                    "universe_key": muniv,
                    "collection_tmdb_id": mcol,
                    "embedding": memb,
                    "decision_metadata": m_dm,
                }
    except Exception:
        pass

    snapshots: List[Dict[str, Any]] = []
    for r in recs_list:
        mtype = getattr(r, "media_type", "movie") or "movie"
        tid = getattr(r, "tmdb_id", None)
        meta = media_meta_map.get((mtype, tid), {})
        item_title = getattr(r, "title", None) or meta.get("title") or ""
        if meta.get("content_tier") and meta.get("content_format"):
            c_fmt, c_tier = meta["content_format"], meta["content_tier"]
        else:
            r_info = resolve_editorial_classification(
                {
                    "media_type": mtype,
                    "title": item_title,
                    "keywords_list": meta.get("keywords_list", []),
                    "genres": meta.get("genres", []),
                    "runtime": meta.get("runtime", 0),
                    "universe_key": meta.get("universe_key"),
                    "collection_tmdb_id": meta.get("collection_tmdb_id"),
                    "decision_metadata": meta.get("decision_metadata"),
                }
            )
            c_fmt, c_tier = r_info["content_format"], r_info["content_tier"]
        snapshots.append({
            "tmdb_id": tid,
            "media_type": mtype,
            "title": item_title,
            "keywords_list": meta.get("keywords_list", []),
            "genres": meta.get("genres", []),
            "runtime": meta.get("runtime", 0),
            "embedding": getattr(r, "embedding", None) or meta.get("embedding"),
            "expires_at": getattr(r, "expires_at", None),
            "created_at": getattr(r, "created_at", None),
            "source": "recs",
            "content_tier": c_tier,
            "content_format": c_fmt,
            "decision_metadata": meta.get("decision_metadata"),
        })

    for mtype, tid, created_at in univ_ignored_rows:
        meta = media_meta_map.get((mtype, tid))
        if not meta:
            continue
        c_tier = meta.get("content_tier") or "core"
        c_fmt = meta.get("content_format") or ("series" if mtype == "tv" else "feature")
        # Oculto no universo só afeta gosto quando é 'core' e possui embedding/título
        if c_tier != "core":
            continue
        snapshots.append({
            "tmdb_id": tid,
            "media_type": mtype,
            "title": meta.get("title") or "",
            "keywords_list": meta.get("keywords_list", []),
            "genres": meta.get("genres", []),
            "runtime": meta.get("runtime", 0),
            "embedding": meta.get("embedding"),
            "expires_at": None,
            "created_at": created_at,
            "source": "universe",
            "content_tier": c_tier,
            "content_format": c_fmt,
            "decision_metadata": meta.get("decision_metadata"),
        })

    return snapshots[:MAX_PENALTY_SNAPSHOTS]


def _compute_time_factor(expires_at: Any, created_at: Any, now: datetime) -> float:
    if expires_at and created_at:
        try:
            total_duration = (expires_at - created_at).total_seconds() or 1.0
            remaining = (expires_at - now).total_seconds()
            return max(0.2, min(1.0, remaining / total_duration))
        except Exception:
            return 1.0
    return 1.0


def _normalize_emb_f32(vec: Any) -> Optional[np.ndarray]:
    if not vec:
        return None
    try:
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            return None
        norm = float(np.linalg.norm(arr))
        if norm <= 0.0:
            return None
        return arr / norm
    except Exception:
        return None


class DismissPenaltyContext:
    """
    Contexto pré-computado de penalidades de dismiss para um usuário (O(U + D*A) 1x por rodada),
    permitindo avaliar cada candidato em O(1) de franquia + matvec BLAS vetorizado (O(D)).
    """

    def __init__(
        self,
        dismissed_records: Optional[List[Any]],
        user_items: Optional[List[Dict[str, Any]]] = None,
        now: Optional[datetime] = None,
    ):
        self.now = now or datetime.now(timezone.utc)
        self.tier_aware = bool(settings.TIER_AWARE_PENALTY_ENABLED)
        self.seen_series_titles: Set[str] = set()
        self.franchise_lookup: Dict[str, List[Tuple[bool, float, float]]] = {}
        self.format_penalty: Dict[str, float] = {}
        self.semantic_matrix: Optional[np.ndarray] = None
        self.semantic_time_factors: Optional[np.ndarray] = None
        self.semantic_source_mults: Optional[np.ndarray] = None
        self.semantic_base_titles: Optional[np.ndarray] = None
        self._has_any_penalty_rules: bool = False

        records = list(dismissed_records or [])[:MAX_PENALTY_SNAPSHOTS]
        if not records:
            return

        # 1. Pré-processa âncoras positivas e positivos por formato satélite (O(U))
        loved_base_titles: Set[str] = set()
        loved_tv_base_titles: Set[str] = set()
        anchor_vecs: List[np.ndarray] = []
        anchor_dim: Optional[int] = None
        positives_by_format: Dict[str, int] = {}

        for u_it in (user_items or []):
            u_title = str(u_it.get("title") or "")
            u_base = _extract_base_franchise_title(u_title)
            u_mtype = u_it.get("media_type", "movie")
            if u_mtype == "tv" and u_base:
                self.seen_series_titles.add(u_base)

            rating_val = float(u_it.get("rating") or 0.0)
            is_fav = bool(u_it.get("is_favorite"))
            is_pos = (
                is_fav
                or rating_val >= 4.0
                or int(u_it.get("rewatch_count") or 0) >= 1
                or int(u_it.get("ep_rewatches") or 0) >= 1
            )
            if is_pos:
                if u_base:
                    loved_base_titles.add(u_base)
                    if u_mtype == "tv":
                        loved_tv_base_titles.add(u_base)
                a_vec = _normalize_emb_f32(u_it.get("embedding"))
                if a_vec is not None:
                    if anchor_dim is None:
                        anchor_dim = int(a_vec.shape[0])
                    if a_vec.shape[0] == anchor_dim:
                        anchor_vecs.append(a_vec)

            if self.tier_aware and (is_fav or rating_val >= 3.5):
                u_fmt = u_it.get("content_format")
                u_tier = u_it.get("content_tier")
                u_dm = u_it.get("decision_metadata")
                if u_dm or not u_fmt or not u_tier:
                    m_obj = u_it.get("media_obj")
                    u_info = resolve_editorial_classification(m_obj or u_it, self.seen_series_titles)
                    u_fmt = u_info["content_format"]
                    u_tier = u_info["content_tier"]
                if (u_tier == "satellite" or u_fmt == "prestige_short") and u_fmt:
                    positives_by_format[u_fmt] = positives_by_format.get(u_fmt, 0) + 1

        anchor_matrix: Optional[np.ndarray] = (
            np.vstack(anchor_vecs) if anchor_vecs else None
        )

        # 2. Pré-processa snapshots de dismiss (O(D))
        format_dismiss_tfs: Dict[str, List[float]] = {}
        sem_vecs: List[np.ndarray] = []
        sem_tfs: List[float] = []
        sem_mults: List[float] = []
        sem_bases: List[str] = []
        sem_dim: Optional[int] = None

        for item in records:
            if isinstance(item, dict):
                item_emb = item.get("embedding")
                expires_at = item.get("expires_at")
                created_at = item.get("created_at")
                item_title = str(item.get("title") or "")
                item_mtype = item.get("media_type", "movie") or "movie"
                item_kws = item.get("keywords_list") or item.get("keywords") or []
                item_source = item.get("source") or "recs"
                item_tier = item.get("content_tier")
                item_fmt = item.get("content_format")
                item_genres = item.get("genres") or []
                item_runtime = item.get("runtime") or 0
                item_univ = item.get("universe_key")
                item_col = item.get("collection_tmdb_id")
                item_dm = item.get("decision_metadata")
            else:
                try:
                    item_emb = getattr(item, "embedding", None)
                    expires_at = getattr(item, "expires_at", None)
                    created_at = getattr(item, "created_at", None)
                    item_title = str(getattr(item, "title", "") or "")
                    item_mtype = getattr(item, "media_type", "movie") or "movie"
                    item_kws = getattr(item, "keywords_list", None) or []
                    item_source = getattr(item, "source", None) or "recs"
                    item_tier = getattr(item, "content_tier", None)
                    item_fmt = getattr(item, "content_format", None)
                    item_genres = getattr(item, "genres", None) or []
                    item_runtime = getattr(item, "runtime", None) or 0
                    item_univ = getattr(item, "universe_key", None)
                    item_col = getattr(item, "collection_tmdb_id", None)
                    item_dm = getattr(item, "decision_metadata", None)
                except Exception:
                    continue

            if not self.tier_aware and item_source == "universe":
                continue

            item_dict = {
                "media_type": item_mtype,
                "title": item_title,
                "keywords_list": item_kws,
                "genres": item_genres,
                "runtime": item_runtime,
                "universe_key": item_univ,
                "collection_tmdb_id": item_col,
                "decision_metadata": item_dm,
            }

            if is_tv_recap_compilation(item_dict, self.seen_series_titles):
                continue

            time_factor = _compute_time_factor(expires_at, created_at, self.now)

            if self.tier_aware:
                if item_dm or not item_tier or not item_fmt:
                    r_info = resolve_editorial_classification(item_dict, self.seen_series_titles)
                    item_fmt = r_info["content_format"]
                    item_tier = r_info["content_tier"]
                if item_fmt == "prestige_short":
                    if item_source == "recs":
                        format_dismiss_tfs.setdefault("prestige_short", []).append(time_factor)
                    continue
                if item_tier == "satellite":
                    if item_source == "recs" and item_fmt:
                        format_dismiss_tfs.setdefault(item_fmt, []).append(time_factor)
                    continue

            source_mult = 0.5 if (self.tier_aware and item_source == "universe") else 1.0
            dismissed_base_title = _extract_base_franchise_title(item_title)

            has_positive_anchor = False
            has_loved_same_franchise_tv = False
            if dismissed_base_title and dismissed_base_title in loved_base_titles:
                has_positive_anchor = True
                has_loved_same_franchise_tv = dismissed_base_title in loved_tv_base_titles

            norm_item_vec = _normalize_emb_f32(item_emb)
            if not has_positive_anchor and norm_item_vec is not None and anchor_matrix is not None:
                if norm_item_vec.shape[0] == anchor_matrix.shape[1]:
                    sims = np.clip(anchor_matrix @ norm_item_vec, 0.0, 1.0)
                    if bool(np.any(sims >= 0.70)):
                        has_positive_anchor = True

            if dismissed_base_title:
                self.franchise_lookup.setdefault(dismissed_base_title, []).append(
                    (has_loved_same_franchise_tv, time_factor, source_mult)
                )
                self._has_any_penalty_rules = True

            if not has_positive_anchor and norm_item_vec is not None:
                if sem_dim is None:
                    sem_dim = int(norm_item_vec.shape[0])
                if norm_item_vec.shape[0] == sem_dim:
                    sem_vecs.append(norm_item_vec)
                    sem_tfs.append(time_factor)
                    sem_mults.append(source_mult)
                    sem_bases.append(dismissed_base_title)
                    self._has_any_penalty_rules = True

        if sem_vecs:
            self.semantic_matrix = np.vstack(sem_vecs).astype(np.float32)
            self.semantic_time_factors = np.asarray(sem_tfs, dtype=np.float32)
            self.semantic_source_mults = np.asarray(sem_mults, dtype=np.float32)
            self.semantic_base_titles = np.asarray(sem_bases, dtype=object)

        if self.tier_aware and format_dismiss_tfs:
            min_count = max(1, int(settings.FORMAT_AVERSION_MIN_COUNT))
            base_pen = float(settings.FORMAT_AVERSION_PENALTY)
            for fmt, tfs in format_dismiss_tfs.items():
                net_count = len(tfs) - positives_by_format.get(fmt, 0)
                if net_count >= min_count:
                    avg_tf = sum(tfs) / len(tfs)
                    self.format_penalty[fmt] = round(base_pen * avg_tf, 2)
                    self._has_any_penalty_rules = True

    def score_penalty(
        self,
        candidate_embedding: Optional[List[float]],
        candidate: Optional[Dict[str, Any]] = None,
    ) -> float:
        if not self._has_any_penalty_rules or (not candidate_embedding and not candidate):
            return 0.0

        cand_title = str((candidate or {}).get("title") or (candidate or {}).get("name") or "")
        cand_base_title = _extract_base_franchise_title(cand_title)
        cand_mtype = (candidate or {}).get("media_type", "movie")
        max_penalty = 0.0

        # 2A. Escopo de Franquia (O(1))
        if cand_base_title and cand_base_title in self.franchise_lookup:
            for has_loved_tv, time_factor, source_mult in self.franchise_lookup[cand_base_title]:
                if has_loved_tv:
                    pen = ((6.0 * time_factor) if cand_mtype == "movie" else 0.0) * source_mult
                else:
                    pen = 12.0 * time_factor * source_mult
                if pen > max_penalty:
                    max_penalty = pen

        # 2B. Escopo Semântico vetorizado (1 matvec BLAS)
        if self.semantic_matrix is not None and candidate_embedding:
            cand_vec = _normalize_emb_f32(candidate_embedding)
            if cand_vec is not None and cand_vec.shape[0] == self.semantic_matrix.shape[1]:
                sims = np.clip(self.semantic_matrix @ cand_vec, 0.0, 1.0)
                mask = sims >= 0.75
                if cand_base_title and self.semantic_base_titles is not None:
                    mask = mask & (self.semantic_base_titles != cand_base_title)
                if bool(np.any(mask)):
                    norm_sims = (sims[mask] - 0.75) / 0.25
                    pens = (
                        (15.0 + norm_sims * 10.0)
                        * self.semantic_time_factors[mask]
                        * self.semantic_source_mults[mask]
                    )
                    sem_max = float(np.max(pens))
                    if sem_max > max_penalty:
                        max_penalty = sem_max

        # 3. Aversão aprendida a formato satélite ou prestige_short (somente candidatos do mesmo formato, sem bleed)
        if self.tier_aware and self.format_penalty and candidate:
            cand_fmt = candidate.get("content_format")
            cand_tier = candidate.get("content_tier")
            if candidate.get("decision_metadata") or not cand_fmt or not cand_tier:
                cand_info = resolve_editorial_classification(candidate, self.seen_series_titles)
                cand_fmt = cand_info["content_format"]
                cand_tier = cand_info["content_tier"]
            if (cand_tier == "satellite" or cand_fmt == "prestige_short") and cand_fmt in self.format_penalty:
                fmt_pen = self.format_penalty[cand_fmt]
                if fmt_pen > max_penalty:
                    max_penalty = fmt_pen

        return round(float(max_penalty), 1)


def calculate_semantic_dismiss_penalty(
    candidate_embedding: Optional[List[float]],
    dismissed_records: List[Any],
    candidate: Optional[Dict[str, Any]] = None,
    user_items: Optional[List[Dict[str, Any]]] = None,
    penalty_ctx: Optional[DismissPenaltyContext] = None,
) -> float:
    """
    Camada 2 (Penalidade Inteligente com Tier-Awareness, Escudo de Recap/Favoritos e Aversão a Formato).
    Se penalty_ctx for fornecido (recomendado em loops), avalia em O(1)/BLAS sem recomputar âncoras.
    """
    if penalty_ctx is not None:
        return penalty_ctx.score_penalty(candidate_embedding, candidate=candidate)
    if not dismissed_records or (not candidate_embedding and not candidate):
        return 0.0
    ctx = DismissPenaltyContext(dismissed_records, user_items=user_items)
    return ctx.score_penalty(candidate_embedding, candidate=candidate)


async def refresh_explore_media_batch(
    db: AsyncSession,
    user_id: str,
    media_type: str = "movie",
    exclude_ids: Optional[List[int]] = None,
    limit: int = 24,
) -> Dict[str, Any]:
    """
    Renova de forma síncrona, ultraleve (< 25ms) e sem chamadas externas ao TMDB
    o pool de recomendações de um formato ('movie' ou 'tv') após o usuário fechar
    o ciclo de lotes na tela Explorar.

    Complexidade:
    - O(U + E) para montar conjuntos hash de exclusão (vistos, dispensados e ciclo atual)
    - O(M + K log K) na projeção vetorial SIMD em memória (_CACHED_MATRIX, K <= 48)
    - O(K) constante no reranqueamento OmniMatch v3 + LightGBM + MMR
    """
    from app.users.models import User
    from app.tracking.services import get_user_list
    from app.recommendation.vector_search import search_semantic_candidates
    from app.recommendation.collaborative import fetch_collaborative_candidates
    from app.recommendation.orchestrator import (
        build_candidate_vector,
        apply_mmr_reranking,
        reciprocal_rank_fusion,
        _extract_base_franchise_title,
        is_tv_recap_compilation,
    )
    from app.recommendation.matcher import compute_omnimatch_score
    from app.recommendation.ranker import LightGBMRanker

    u_uuid = _parse_uuid(user_id)
    user_res = await db.execute(select(User).where(User.id == u_uuid))
    user = user_res.scalars().first()

    record = await get_user_recommendations_record(db, user_id)
    existing_explore = list(record.explore_items or []) if record else []
    other_type_items = [it for it in existing_explore if it.get("media_type") != media_type]
    current_type_items = [it for it in existing_explore if it.get("media_type") == media_type]

    if not user or not user.feature_vector:
        return {"items": sanitize_recommendation_list(current_type_items[:limit]), "refreshed": False}

    user_list = await get_user_list(db, user_id)
    seen_media_keys: Set[Tuple[str, int]] = {
        (it.media.media_type, it.media.tmdb_id) for it in user_list if getattr(it, "media", None)
    }
    seen_series_titles: Set[str] = {
        _extract_base_franchise_title(getattr(it.media, "title", None))
        for it in user_list
        if getattr(it, "media", None) and getattr(it.media, "media_type", "") == "tv" and getattr(it.media, "title", None)
    }
    seen_series_titles.discard("")
    dismissed_keys = await get_hidden_media_keys(db, user_id)
    dismissed_records = await get_user_dismissed_records(db, user_id)
    dismissed_snapshots = await build_enriched_dismissed_snapshots(db, dismissed_records, user_id=user_id)

    exclude_set: Set[int] = {int(x) for x in (exclude_ids or []) if x}
    cycle_excluded_keys: Set[Tuple[str, int]] = {(media_type, tid) for tid in exclude_set}
    all_excluded = seen_media_keys | dismissed_keys | cycle_excluded_keys

    # Snapshots leves do histórico para tags explicativas ("Porque você favoritou...")
    user_item_snapshots = []
    for it in user_list:
        m = getattr(it, "media", None)
        if not m:
            continue
        ep_list = getattr(it, "__dict__", {}).get("episodes") or []
        ep_rewatches = sum((getattr(ep, "rewatch_count", 0) or 0) for ep in ep_list)
        user_item_snapshots.append({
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

    penalty_ctx = DismissPenaltyContext(dismissed_snapshots, user_items=user_item_snapshots) if dismissed_snapshots else None

    # 1. Busca semântica ANN em memória filtrada por media_type (zero chamadas HTTP)
    fetch_k = max(36, limit * 2)
    sem_cands = await search_semantic_candidates(
        db=db,
        query_embedding=user.embedding,
        excluded_keys=all_excluded,
        limit=fetch_k,
        media_type_filter=media_type,
    )

    collab_cands: List[Dict[str, Any]] = []
    try:
        collab_cands = await fetch_collaborative_candidates(
            db=db,
            target_user_id=str(user_id),
            seen_media_keys=all_excluded,
            limit=36,
            media_type_filter=media_type,
        )
    except Exception:
        collab_cands = []

    channels = []
    if sem_cands:
        channels.append(("semantic", sem_cands, 1.0))
    if collab_cands:
        channels.append(("collaborative", collab_cands, 1.15))

    candidates = reciprocal_rank_fusion(channels, k_constant=60, top_n=48) if channels else []

    user_taste_clusters = user.taste_clusters or []
    active_personas = user_taste_clusters if len(user_taste_clusters) > 1 else None
    lgbm_ranker = LightGBMRanker()
    current_impressions = dict(record.impressions or {}) if record else {}

    # Registra impressão nos itens que o usuário acabou de rotacionar (sem distorcer a % exibida)
    for tid in exclude_set:
        imp_k = f"{media_type}:{tid}"
        raw_v = current_impressions.get(imp_k, 0)
        if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool):
            current_impressions[imp_k] = int(raw_v) + 1
        else:
            current_impressions[imp_k] = 1

    scored: List[Dict[str, Any]] = []
    for c in candidates:
        should_allow, dec_delta, dec_badge = evaluate_user_candidate_eligibility(
            c,
            user_items=user_item_snapshots,
            seen_series_titles=seen_series_titles,
            dismissed_records=dismissed_snapshots,
        )
        if not should_allow:
            continue
        c_vec = build_candidate_vector(c)
        c["_candidate_vector"] = c_vec
        cand_emb = c.get("embedding")

        omni = compute_omnimatch_score(
            user_vector=user.feature_vector,
            candidate_vector=c_vec,
            user_embedding=user.embedding,
            candidate_embedding=cand_emb,
            active_personas=active_personas,
            vote_average=float(c.get("vote_average") or 0.0),
            vote_count=int(c.get("vote_count") or 0),
            user_item_count=len(user_list),
            candidate=c,
            user_items=user_item_snapshots,
        )
        score = omni["match_score"]
        tags = omni["match_tags"]

        if lgbm_ranker.is_ready():
            try:
                score = lgbm_ranker.predict_score(
                    user=user,
                    candidate=c,
                    cand_emb=cand_emb,
                    base_omnimatch=score,
                    user_items=user_item_snapshots,
                    active_personas=active_personas,
                )
            except Exception:
                pass

        if penalty_ctx is not None:
            pen = penalty_ctx.score_penalty(cand_emb, candidate=c)
            if pen > 0:
                score = max(0.0, round(score - pen, 1))

        if dec_delta:
            score = max(0.0, min(98.5, round(score + dec_delta, 1)))
        if dec_badge and dec_badge not in tags:
            if len(tags) >= 3:
                tags = [tags[0], dec_badge, tags[1]]
            else:
                tags.append(dec_badge)

        c["match_score"] = score
        c["match_tags"] = tags
        c["is_preliminary"] = omni.get("is_preliminary", False)
        scored.append(c)

    selected = apply_mmr_reranking(scored, lambda_param=0.62, top_k=limit) if scored else []
    fresh_count = len(selected)

    # Fallback gracioso caso o catálogo local ainda tenha poucos itens inéditos fora de exclude_set:
    # completa até `limit` rotacionando itens anteriores não vistos e agenda descoberta TMDB assíncrona
    if len(selected) < min(8, len(current_type_items)):
        selected_ids = {it.get("id") for it in selected}
        base_seen_ids = {k[1] for k in (seen_media_keys | dismissed_keys) if k[0] == media_type}
        rotated_prev = [
            it for it in reversed(current_type_items)
            if it.get("id") not in selected_ids and it.get("id") not in base_seen_ids
        ]
        selected.extend(rotated_prev[: max(0, limit - len(selected))])
        schedule_recommendation_computation(str(user_id), force=False)

    sanitize_recommendation_list(selected)

    if record is not None:
        if len(current_impressions) > 250:
            saved_algo_ver = current_impressions.get("_algo_version", CURRENT_RECS_ALGO_VERSION)
            saved_resting = current_impressions.get("_resting")
            saved_bandit = current_impressions.get("_bandit_arms")
            sorted_imps = sorted(
                ((k, v) for k, v in current_impressions.items() if k not in ("_algo_version", "_resting", "_bandit_arms") and isinstance(v, (int, float))),
                key=lambda x: x[1],
                reverse=True,
            )
            current_impressions = dict(sorted_imps[:200])
            if isinstance(saved_resting, dict) and saved_resting:
                current_impressions["_resting"] = saved_resting
            if isinstance(saved_bandit, dict) and saved_bandit:
                current_impressions["_bandit_arms"] = saved_bandit
            current_impressions["_algo_version"] = saved_algo_ver

        merged_explore = selected + other_type_items if media_type == "movie" else other_type_items + selected
        record.explore_items = merged_explore
        record.impressions = current_impressions
        record.updated_at = datetime.now(timezone.utc)
        flag_modified(record, "explore_items")
        flag_modified(record, "impressions")
        await db.commit()

    return {
        "items": selected,
        "refreshed": fresh_count >= 4,
        "fresh_count": fresh_count,
    }


async def replenish_explore_media_items(
    db: AsyncSession,
    user_id: str,
    media_type: str,
    current_items: List[Dict[str, Any]],
    target_count: int = EXPLORE_TARGET_PER_TYPE,
    extra_excluded_keys: Optional[Set[Tuple[str, int]]] = None,
) -> List[Dict[str, Any]]:
    """
    Repõe rapidamente (< 25ms, sem chamadas externas ao TMDB) apenas as vagas faltantes
    de um formato ('movie' ou 'tv') na vitrine Explorar, preservando os itens já exibidos.
    """
    needed = target_count - len(current_items)
    if needed <= 0:
        return []

    try:
        from app.users.models import User
        from app.tracking.services import get_user_list
        from app.recommendation.vector_search import search_semantic_candidates
        from app.recommendation.collaborative import fetch_collaborative_candidates
        from app.recommendation.orchestrator import (
            build_candidate_vector,
            apply_mmr_reranking,
            reciprocal_rank_fusion,
            _extract_base_franchise_title,
            is_tv_recap_compilation,
        )
        from app.recommendation.matcher import compute_omnimatch_score
        from app.recommendation.ranker import LightGBMRanker

        u_uuid = _parse_uuid(user_id)
        user_res = await db.execute(select(User).where(User.id == u_uuid))
        user = user_res.scalars().first()
        if not user or not user.feature_vector:
            return []

        user_list = await get_user_list(db, user_id)
        seen_media_keys: Set[Tuple[str, int]] = {
            (it.media.media_type, it.media.tmdb_id)
            for it in user_list
            if getattr(it, "media", None)
        }
        seen_series_titles: Set[str] = {
            _extract_base_franchise_title(getattr(it.media, "title", None))
            for it in user_list
            if getattr(it, "media", None)
            and getattr(it.media, "media_type", "") == "tv"
            and getattr(it.media, "title", None)
        }
        seen_series_titles.discard("")

        dismissed_keys = await get_hidden_media_keys(db, user_id)
        dismissed_records = await get_user_dismissed_records(db, user_id)
        dismissed_snapshots = await build_enriched_dismissed_snapshots(db, dismissed_records, user_id=user_id)

        existing_keys: Set[Tuple[str, int]] = set()
        for it in current_items:
            raw_id = it.get("id") or it.get("tmdb_id")
            if raw_id:
                try:
                    existing_keys.add((media_type, int(raw_id)))
                except (TypeError, ValueError):
                    pass

        all_excluded = seen_media_keys | dismissed_keys | existing_keys | (extra_excluded_keys or set())

        user_item_snapshots = []
        for it in user_list:
            m = getattr(it, "media", None)
            if not m:
                continue
            ep_list = getattr(it, "__dict__", {}).get("episodes") or []
            ep_rewatches = sum((getattr(ep, "rewatch_count", 0) or 0) for ep in ep_list)
            user_item_snapshots.append({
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

        penalty_ctx = DismissPenaltyContext(dismissed_snapshots, user_items=user_item_snapshots) if dismissed_snapshots else None

        fetch_k = max(24, needed * 4)
        sem_cands = await search_semantic_candidates(
            db=db,
            query_embedding=user.embedding,
            excluded_keys=all_excluded,
            limit=fetch_k,
            media_type_filter=media_type,
        )

        collab_cands: List[Dict[str, Any]] = []
        try:
            collab_cands = await fetch_collaborative_candidates(
                db=db,
                target_user_id=str(user_id),
                seen_media_keys=all_excluded,
                limit=fetch_k,
                media_type_filter=media_type,
            )
        except Exception:
            collab_cands = []

        channels = []
        if sem_cands:
            channels.append(("semantic", sem_cands, 1.0))
        if collab_cands:
            channels.append(("collaborative", collab_cands, 1.15))

        candidates = reciprocal_rank_fusion(channels, k_constant=60, top_n=max(24, needed * 3)) if channels else []
        if not candidates:
            return []

        user_taste_clusters = user.taste_clusters or []
        active_personas = user_taste_clusters if len(user_taste_clusters) > 1 else None
        lgbm_ranker = LightGBMRanker()
        record = await get_user_recommendations_record(db, user_id)
        current_impressions = dict(record.impressions or {}) if record else {}

        scored: List[Dict[str, Any]] = []
        for c in candidates:
            cid = c.get("id")
            if not cid or (media_type, int(cid)) in all_excluded:
                continue
            should_allow, dec_delta, dec_badge = evaluate_user_candidate_eligibility(
                c,
                user_items=user_item_snapshots,
                seen_series_titles=seen_series_titles,
                dismissed_records=dismissed_snapshots,
            )
            if not should_allow:
                continue

            c_vec = build_candidate_vector(c)
            c["_candidate_vector"] = c_vec
            cand_emb = c.get("embedding")

            omni = compute_omnimatch_score(
                user_vector=user.feature_vector,
                candidate_vector=c_vec,
                user_embedding=user.embedding,
                candidate_embedding=cand_emb,
                active_personas=active_personas,
                vote_average=float(c.get("vote_average") or 0.0),
                vote_count=int(c.get("vote_count") or 0),
                user_item_count=len(user_list),
                candidate=c,
                user_items=user_item_snapshots,
            )
            score = omni["match_score"]
            tags = omni["match_tags"]

            if lgbm_ranker.is_ready():
                try:
                    score = lgbm_ranker.predict_score(
                        user=user,
                        candidate=c,
                        cand_emb=cand_emb,
                        base_omnimatch=score,
                        user_items=user_item_snapshots,
                        active_personas=active_personas,
                    )
                except Exception:
                    pass

            if penalty_ctx is not None:
                pen = penalty_ctx.score_penalty(cand_emb, candidate=c)
                if pen > 0:
                    score = max(0.0, round(score - pen, 1))

            if dec_delta:
                score = max(0.0, min(98.5, round(score + dec_delta, 1)))
            if dec_badge and dec_badge not in tags:
                if len(tags) >= 3:
                    tags = [tags[0], dec_badge, tags[1]]
                else:
                    tags.append(dec_badge)

            c["match_score"] = score
            c["match_tags"] = tags
            c["is_preliminary"] = omni.get("is_preliminary", False)
            scored.append(c)

        if not scored:
            return []

        selected = apply_mmr_reranking(scored, lambda_param=0.62, top_k=needed)
        sanitize_recommendation_list(selected)
        return selected[:needed]
    except Exception as e:
        logger.warning(f"[RECS-SERVICE] Falha não-bloqueante ao repor {media_type} para {user_id}: {e}")
        return []


async def ensure_explore_minimum_items(
    db: AsyncSession,
    user_id: str,
    record: Optional[UserRecommendation],
    explore_items: List[Dict[str, Any]],
    seen_ids: Optional[Set[Any]] = None,
    target_per_type: int = EXPLORE_TARGET_PER_TYPE,
    min_per_type: int = EXPLORE_MIN_PER_TYPE,
) -> Tuple[List[Dict[str, Any]], bool]:
    """
    Garante que Filmes e Séries recomendados no Explorar não fiquem abaixo do alvo/mínimo
    após a filtragem dinâmica de obras adicionadas ou dispensadas.
    Retorna (lista_atualizada, ainda_abaixo_do_minimo).
    """
    items = list(explore_items or [])
    if not items and record is None:
        return items, False

    extra_excluded = _normalize_seen_keys(seen_ids)

    replenished_any = False
    still_below_min = False

    for mtype in ("movie", "tv"):
        type_items = [it for it in items if it.get("media_type") == mtype]
        if len(type_items) < target_per_type:
            replacements = await replenish_explore_media_items(
                db=db,
                user_id=user_id,
                media_type=mtype,
                current_items=type_items,
                target_count=target_per_type,
                extra_excluded_keys=extra_excluded,
            )
            if replacements:
                items.extend(replacements)
                replenished_any = True
            if len(type_items) + len(replacements) < min_per_type:
                still_below_min = True

    if replenished_any and record is not None:
        try:
            record.explore_items = items
            record.updated_at = datetime.now(timezone.utc)
            flag_modified(record, "explore_items")
            await db.commit()
        except Exception as e:
            logger.warning(f"[RECS-SERVICE] Falha ao persistir reposição de explore para {user_id}: {e}")

    return items, still_below_min


async def _load_replenishment_context(
    db: AsyncSession,
    user_id: str,
) -> Optional[Dict[str, Any]]:
    """
    Carrega em lote único o usuário, itens da lista, ocultos e contexto de penalidade
    para alimentar a reposição local (< 20ms) das seções auxiliares do Explorar.
    """
    try:
        from app.users.models import User
        from app.tracking.services import get_user_list

        u_uuid = _parse_uuid(user_id)
        user_res = await db.execute(select(User).where(User.id == u_uuid))
        user = user_res.scalars().first()
        if not user or not user.feature_vector:
            return None

        user_list = await get_user_list(db, user_id)
        seen_media_keys: Set[Tuple[str, int]] = {
            (it.media.media_type, it.media.tmdb_id)
            for it in user_list
            if getattr(it, "media", None)
        }
        seen_series_titles: Set[str] = {
            _extract_base_franchise_title(getattr(it.media, "title", None))
            for it in user_list
            if getattr(it, "media", None)
            and getattr(it.media, "media_type", "") == "tv"
            and getattr(it.media, "title", None)
        }
        seen_series_titles.discard("")

        dismissed_keys = await get_hidden_media_keys(db, user_id)
        dismissed_records = await get_user_dismissed_records(db, user_id)
        dismissed_snapshots = await build_enriched_dismissed_snapshots(db, dismissed_records, user_id=user_id)

        user_item_snapshots = []
        for it in user_list:
            m = getattr(it, "media", None)
            if not m:
                continue
            ep_list = getattr(it, "__dict__", {}).get("episodes") or []
            ep_rewatches = sum((getattr(ep, "rewatch_count", 0) or 0) for ep in ep_list)
            user_item_snapshots.append({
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

        penalty_ctx = (
            DismissPenaltyContext(dismissed_snapshots, user_items=user_item_snapshots)
            if dismissed_snapshots
            else None
        )

        return {
            "user": user,
            "user_list": user_list,
            "seen_media_keys": seen_media_keys,
            "seen_series_titles": seen_series_titles,
            "dismissed_keys": dismissed_keys,
            "user_item_snapshots": user_item_snapshots,
            "dismissed_snapshots": dismissed_snapshots,
            "penalty_ctx": penalty_ctx,
        }
    except Exception as e:
        logger.warning(f"[RECS-SERVICE] Falha ao carregar contexto de reposição para {user_id}: {e}")
        return None


async def replenish_recent_vibe_items(
    db: AsyncSession,
    user_id: str,
    current_items: List[Dict[str, Any]],
    target_count: int = EXPLORE_TARGET_PER_TYPE,
    extra_excluded_keys: Optional[Set[Tuple[str, int]]] = None,
) -> List[Dict[str, Any]]:
    """
    Repõe rapidamente a seção 'Na Sua Vibe Recente' usando o perfil Rocchio de curto prazo
    contra o índice semântico em memória (< 15ms, sem chamadas externas ao TMDB).
    """
    needed = target_count - len(current_items)
    if needed <= 0:
        return []

    try:
        from app.recommendation.profile_manager import compute_recent_vibe_profile
        from app.recommendation.vector_search import search_semantic_candidates
        from app.recommendation.orchestrator import build_candidate_vector, apply_mmr_reranking
        from app.recommendation.matcher import compute_omnimatch_score

        ctx = await _load_replenishment_context(db, user_id)
        if not ctx:
            return []

        vibe_vector, vibe_embedding, seed_keys = compute_recent_vibe_profile(
            ctx["user_list"], half_life_days=14.0, max_age_days=30.0
        )
        if not vibe_vector or not seed_keys:
            return []

        existing_keys: Set[Tuple[str, int]] = set()
        for it in current_items:
            raw_id = it.get("id") or it.get("tmdb_id")
            if raw_id:
                try:
                    existing_keys.add((it.get("media_type", "movie"), int(raw_id)))
                except (TypeError, ValueError):
                    pass

        all_excluded = (
            ctx["seen_media_keys"]
            | ctx["dismissed_keys"]
            | existing_keys
            | (extra_excluded_keys or set())
        )

        query_emb = vibe_embedding or ctx["user"].embedding
        sem_cands = await search_semantic_candidates(
            db=db,
            query_embedding=query_emb,
            excluded_keys=all_excluded,
            limit=max(30, needed * 4),
        )
        if not sem_cands:
            return []

        scored: List[Dict[str, Any]] = []
        for c in sem_cands:
            cid = c.get("id")
            mtype = c.get("media_type", "movie")
            if not cid or (mtype, int(cid)) in all_excluded:
                continue
            should_allow, dec_delta, dec_badge = evaluate_user_candidate_eligibility(
                c,
                user_items=ctx["user_item_snapshots"],
                seen_series_titles=ctx["seen_series_titles"],
                dismissed_records=ctx.get("dismissed_snapshots"),
            )
            if not should_allow:
                continue

            c_vec = build_candidate_vector(c)
            c["_candidate_vector"] = c_vec
            cand_emb = c.get("embedding")
            omni = compute_omnimatch_score(
                user_vector=vibe_vector,
                candidate_vector=c_vec,
                user_embedding=query_emb,
                candidate_embedding=cand_emb,
                vote_average=float(c.get("vote_average") or 0.0),
                vote_count=int(c.get("vote_count") or 0),
                user_item_count=len(ctx["user_list"]),
                candidate=c,
                user_items=ctx["user_item_snapshots"],
            )
            score = omni["match_score"]
            if ctx["penalty_ctx"] is not None:
                pen = ctx["penalty_ctx"].score_penalty(cand_emb, candidate=c)
                if pen > 0:
                    score = max(0.0, round(score - pen, 1))
            if dec_delta:
                score = max(0.0, min(98.5, round(score + dec_delta, 1)))

            tags = list(omni["match_tags"] or [])
            if "✨ Na Sua Vibe" not in tags:
                tags.insert(0, "✨ Na Sua Vibe")
            if dec_badge and dec_badge not in tags:
                if len(tags) >= 3:
                    tags = [tags[0], dec_badge, tags[1]]
                else:
                    tags.append(dec_badge)

            c["match_score"] = score
            c["match_tags"] = tags[:3]
            c["is_preliminary"] = omni.get("is_preliminary", False)
            scored.append(c)

        if not scored:
            return []

        selected = apply_mmr_reranking(scored, lambda_param=0.65, top_k=needed)
        sanitize_recommendation_list(selected)
        return selected[:needed]
    except Exception as e:
        logger.warning(f"[RECS-SERVICE] Falha não-bloqueante ao repor recent_vibe para {user_id}: {e}")
        return []


async def replenish_persona_items(
    db: AsyncSession,
    user_id: str,
    persona: Dict[str, Any],
    current_items: List[Dict[str, Any]],
    target_count: int = EXPLORE_TARGET_PER_TYPE,
    extra_excluded_keys: Optional[Set[Tuple[str, int]]] = None,
) -> List[Dict[str, Any]]:
    """
    Repõe rapidamente as sugestões de uma Faceta de Gosto (Persona) a partir do catálogo local,
    respeitando a coerência temática dos gêneros da faceta.
    """
    needed = target_count - len(current_items)
    if needed <= 0:
        return []

    try:
        from app.recommendation.vector_search import search_semantic_candidates
        from app.recommendation.orchestrator import build_candidate_vector, apply_mmr_reranking
        from app.recommendation.matcher import compute_omnimatch_score
        from app.recommendation.vector_builder import normalize_genre_to_canonical

        ctx = await _load_replenishment_context(db, user_id)
        if not ctx:
            return []

        user = ctx["user"]
        clusters = user.taste_clusters or []
        persona_id = persona.get("id")
        cluster_match = next((c for c in clusters if str(c.get("id")) == str(persona_id)), None)

        p_vector = (cluster_match.get("feature_vector") if cluster_match else None) or user.feature_vector
        p_emb = (cluster_match.get("centroid_embedding") if cluster_match else None) or user.embedding

        target_genres: Set[str] = set()
        for g in (persona.get("top_genres") or []):
            target_genres.update(normalize_genre_to_canonical(g))

        existing_keys: Set[Tuple[str, int]] = set()
        for it in current_items:
            raw_id = it.get("id") or it.get("tmdb_id")
            if raw_id:
                try:
                    existing_keys.add((it.get("media_type", "movie"), int(raw_id)))
                except (TypeError, ValueError):
                    pass

        all_excluded = (
            ctx["seen_media_keys"]
            | ctx["dismissed_keys"]
            | existing_keys
            | (extra_excluded_keys or set())
        )

        sem_cands = await search_semantic_candidates(
            db=db,
            query_embedding=p_emb,
            excluded_keys=all_excluded,
            limit=max(40, needed * 5),
        )
        if not sem_cands:
            return []

        scored: List[Dict[str, Any]] = []
        for c in sem_cands:
            cid = c.get("id")
            mtype = c.get("media_type", "movie")
            if not cid or (mtype, int(cid)) in all_excluded:
                continue
            should_allow, dec_delta, dec_badge = evaluate_user_candidate_eligibility(
                c,
                user_items=ctx["user_item_snapshots"],
                seen_series_titles=ctx["seen_series_titles"],
                dismissed_records=ctx.get("dismissed_snapshots"),
            )
            if not should_allow:
                continue

            if target_genres:
                cand_genres: Set[str] = set()
                for g in list(c.get("genre_ids") or []) + list(c.get("genres") or []):
                    cand_genres.update(normalize_genre_to_canonical(g))
                if not (cand_genres & target_genres):
                    continue

            c_vec = build_candidate_vector(c)
            c["_candidate_vector"] = c_vec
            cand_emb = c.get("embedding")
            omni = compute_omnimatch_score(
                user_vector=p_vector,
                candidate_vector=c_vec,
                user_embedding=p_emb,
                candidate_embedding=cand_emb,
                vote_average=float(c.get("vote_average") or 0.0),
                vote_count=int(c.get("vote_count") or 0),
                user_item_count=len(ctx["user_list"]),
                candidate=c,
                user_items=ctx["user_item_snapshots"],
            )
            score = omni["match_score"]
            if ctx["penalty_ctx"] is not None:
                pen = ctx["penalty_ctx"].score_penalty(cand_emb, candidate=c)
                if pen > 0:
                    score = max(0.0, round(score - pen, 1))
            if dec_delta:
                score = max(0.0, min(98.5, round(score + dec_delta, 1)))
            p_tags = list(omni["match_tags"] or [])
            if dec_badge and dec_badge not in p_tags:
                if len(p_tags) >= 3:
                    p_tags = [p_tags[0], dec_badge, p_tags[1]]
                else:
                    p_tags.append(dec_badge)

            c["match_score"] = score
            c["match_tags"] = p_tags[:3]
            c["is_preliminary"] = omni.get("is_preliminary", False)
            scored.append(c)

        if not scored:
            return []

        selected = apply_mmr_reranking(scored, lambda_param=0.68, top_k=needed)
        sanitize_recommendation_list(selected)
        return selected[:needed]
    except Exception as e:
        logger.warning(f"[RECS-SERVICE] Falha não-bloqueante ao repor persona {persona.get('id')} para {user_id}: {e}")
        return []


async def replenish_upcoming_media_items(
    db: AsyncSession,
    user_id: str,
    media_type: str,
    current_items: List[Dict[str, Any]],
    target_count: int = EXPLORE_TARGET_PER_TYPE,
    extra_excluded_keys: Optional[Set[Tuple[str, int]]] = None,
) -> List[Dict[str, Any]]:
    """
    Repõe rapidamente lançamentos futuros ('movie' ou 'tv') a partir de obras futuras
    já presentes no catálogo local, sem chamadas externas síncronas ao TMDB.
    """
    needed = target_count - len(current_items)
    if needed <= 0:
        return []

    try:
        from app.recommendation.vector_search import search_semantic_candidates
        from app.recommendation.orchestrator import build_candidate_vector
        from app.recommendation.matcher import compute_omnimatch_score

        ctx = await _load_replenishment_context(db, user_id)
        if not ctx:
            return []

        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        existing_keys: Set[Tuple[str, int]] = set()
        for it in current_items:
            raw_id = it.get("id") or it.get("tmdb_id")
            if raw_id:
                try:
                    existing_keys.add((media_type, int(raw_id)))
                except (TypeError, ValueError):
                    pass

        all_excluded = (
            ctx["seen_media_keys"]
            | ctx["dismissed_keys"]
            | existing_keys
            | (extra_excluded_keys or set())
        )

        sem_cands = await search_semantic_candidates(
            db=db,
            query_embedding=ctx["user"].embedding,
            excluded_keys=all_excluded,
            limit=120,
            media_type_filter=media_type,
        )
        if not sem_cands:
            return []

        user = ctx["user"]
        active_personas = user.taste_clusters if (user.taste_clusters and len(user.taste_clusters) > 1) else None
        scored: List[Dict[str, Any]] = []
        for c in sem_cands:
            cid = c.get("id")
            if not cid or (media_type, int(cid)) in all_excluded:
                continue
            rel_date = str(c.get("release_date") or c.get("first_air_date") or "").strip()
            if not rel_date or rel_date < today_str:
                continue
            should_allow, dec_delta, dec_badge = evaluate_user_candidate_eligibility(
                c,
                user_items=ctx["user_item_snapshots"],
                seen_series_titles=ctx["seen_series_titles"],
                dismissed_records=ctx.get("dismissed_snapshots"),
            )
            if not should_allow:
                continue

            c_vec = build_candidate_vector(c)
            cand_emb = c.get("embedding")
            omni = compute_omnimatch_score(
                user_vector=user.feature_vector,
                candidate_vector=c_vec,
                user_embedding=user.embedding,
                candidate_embedding=cand_emb,
                active_personas=active_personas,
                vote_average=float(c.get("vote_average") or 0.0),
                vote_count=int(c.get("vote_count") or 0),
                user_item_count=len(ctx["user_list"]),
                candidate=c,
                user_items=ctx["user_item_snapshots"],
            )
            score = omni["match_score"]
            if ctx["penalty_ctx"] is not None:
                pen = ctx["penalty_ctx"].score_penalty(cand_emb, candidate=c)
                if pen > 0:
                    score = max(0.0, round(score - pen, 1))
            if dec_delta:
                score = max(0.0, min(98.5, round(score + dec_delta, 1)))
            u_tags = list(omni["match_tags"] or [])
            if dec_badge and dec_badge not in u_tags:
                if len(u_tags) >= 3:
                    u_tags = [u_tags[0], dec_badge, u_tags[1]]
                else:
                    u_tags.append(dec_badge)

            c["match_score"] = score
            c["match_tags"] = u_tags[:3]
            c["is_preliminary"] = omni.get("is_preliminary", False)
            scored.append(c)

        if not scored:
            return []

        scored.sort(key=lambda x: x.get("match_score", 0), reverse=True)
        selected = scored[:needed]
        sanitize_recommendation_list(selected)
        return selected
    except Exception as e:
        logger.warning(f"[RECS-SERVICE] Falha não-bloqueante ao repor upcoming {media_type} para {user_id}: {e}")
        return []


async def ensure_auxiliary_sections_minimum(
    db: AsyncSession,
    user_id: str,
    record: Optional[UserRecommendation],
    explore_items: List[Dict[str, Any]],
    recent_vibe_items: List[Dict[str, Any]],
    personas_items: List[Dict[str, Any]],
    upcoming_movies: List[Dict[str, Any]],
    upcoming_tv: List[Dict[str, Any]],
    seen_ids: Optional[Set[Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], bool]:
    """
    Garante que 'Na Sua Vibe Recente', 'Facetas de Gosto' e 'Próximos Lançamentos'
    sejam repostos automaticamente caso fiquem abaixo do mínimo após filtragem de obras vistas.
    Retorna (recent_vibe, personas, up_movies, up_tv, ainda_abaixo_do_minimo).
    """
    vibe_list = list(recent_vibe_items or [])
    personas_list = [dict(p) for p in (personas_items or [])]
    up_m_list = list(upcoming_movies or [])
    up_t_list = list(upcoming_tv or [])

    if record is None:
        return vibe_list, personas_list, up_m_list, up_t_list, False

    extra_excluded = _normalize_seen_keys(seen_ids)

    explore_keys = {
        (it.get("media_type", "movie"), int(it.get("id") or it.get("tmdb_id")))
        for it in (explore_items or [])
        if isinstance(it, dict) and (it.get("id") or it.get("tmdb_id"))
    }

    still_below_min = False
    dirty_fields: Set[str] = set()

    # 1. Vibe Recente (apenas se já existia na base ou caiu abaixo de RECENT_VIBE_MIN_ITEMS)
    had_saved_vibe = bool(getattr(record, "recent_vibe_items", None))
    if had_saved_vibe and len(vibe_list) < RECENT_VIBE_MIN_ITEMS:
        v_repl = await replenish_recent_vibe_items(
            db=db,
            user_id=user_id,
            current_items=vibe_list,
            target_count=EXPLORE_TARGET_PER_TYPE,
            extra_excluded_keys=extra_excluded | explore_keys,
        )
        if v_repl:
            vibe_list.extend(v_repl)
            record.recent_vibe_items = vibe_list
            dirty_fields.add("recent_vibe_items")
        if len(vibe_list) < RECENT_VIBE_MIN_ITEMS:
            still_below_min = True

    # 2. Personas (apenas facetas que tinham itens e caíram abaixo de PERSONA_MIN_ITEMS)
    if personas_list:
        persona_excl = set(extra_excluded) | explore_keys
        for it in vibe_list:
            if isinstance(it, dict) and (it.get("id") or it.get("tmdb_id")):
                persona_excl.add((it.get("media_type", "movie"), int(it.get("id") or it.get("tmdb_id"))))
        for p_obj in personas_list:
            for it in (p_obj.get("recommendations") or []):
                if isinstance(it, dict) and (it.get("id") or it.get("tmdb_id")):
                    persona_excl.add((it.get("media_type", "movie"), int(it.get("id") or it.get("tmdb_id"))))

        saved_personas = record.personas_items or []
        for idx_p, p_obj in enumerate(personas_list):
            p_recs = list(p_obj.get("recommendations") or [])
            orig_had_recs = idx_p < len(saved_personas) and bool((saved_personas[idx_p] or {}).get("recommendations"))
            if orig_had_recs and len(p_recs) < PERSONA_MIN_ITEMS:
                p_repl = await replenish_persona_items(
                    db=db,
                    user_id=user_id,
                    persona=p_obj,
                    current_items=p_recs,
                    target_count=EXPLORE_TARGET_PER_TYPE,
                    extra_excluded_keys=persona_excl,
                )
                if p_repl:
                    p_recs.extend(p_repl)
                    p_obj["recommendations"] = p_recs
                    dirty_fields.add("personas_items")
                    for r_it in p_repl:
                        if r_it.get("id"):
                            persona_excl.add((r_it.get("media_type", "movie"), int(r_it["id"])))
                if len(p_recs) < PERSONA_MIN_ITEMS:
                    still_below_min = True

        if "personas_items" in dirty_fields:
            record.personas_items = personas_list

    # 3. Próximos Lançamentos (apenas formatos que tinham itens salvos e caíram abaixo de UPCOMING_MIN_PER_TYPE)
    saved_up = record.upcoming_items if isinstance(record.upcoming_items, dict) else {}
    had_up_movies = bool(saved_up.get("movies"))
    had_up_tv = bool(saved_up.get("tv") or saved_up.get("series"))
    up_changed = False

    if had_up_movies and len(up_m_list) < UPCOMING_MIN_PER_TYPE:
        m_repl = await replenish_upcoming_media_items(
            db=db,
            user_id=user_id,
            media_type="movie",
            current_items=up_m_list,
            target_count=EXPLORE_TARGET_PER_TYPE,
            extra_excluded_keys=extra_excluded,
        )
        if m_repl:
            up_m_list.extend(m_repl)
            up_changed = True
        if len(up_m_list) < UPCOMING_MIN_PER_TYPE:
            still_below_min = True

    if had_up_tv and len(up_t_list) < UPCOMING_MIN_PER_TYPE:
        t_repl = await replenish_upcoming_media_items(
            db=db,
            user_id=user_id,
            media_type="tv",
            current_items=up_t_list,
            target_count=EXPLORE_TARGET_PER_TYPE,
            extra_excluded_keys=extra_excluded,
        )
        if t_repl:
            up_t_list.extend(t_repl)
            up_changed = True
        if len(up_t_list) < UPCOMING_MIN_PER_TYPE:
            still_below_min = True

    if up_changed:
        record.upcoming_items = {"movies": up_m_list, "tv": up_t_list}
        dirty_fields.add("upcoming_items")

    if dirty_fields:
        try:
            record.updated_at = datetime.now(timezone.utc)
            for field in dirty_fields:
                flag_modified(record, field)
            await db.commit()
        except Exception as e:
            logger.warning(f"[RECS-SERVICE] Falha ao persistir reposição auxiliar de {user_id}: {e}")

    return vibe_list, personas_list, up_m_list, up_t_list, still_below_min




