"""
Classificador editorial e de mood via OpenRouter Decisions API (/api/v1/decisions).

Fornece classificação probabilística estruturada (choice + noul) para distinguir:
- core: filmes/séries principais e canônicos (inclusive longas de anime canônicos)
- prestige_short: curtas autorais/independentes com valor próprio (tier='core')
- franchise_short: curtas/one-shots/extras de franquia (tier='satellite')
- pure_recap: compilações/resumos puros de episódios já exibidos (tier='satellite')
- hybrid_recap: recap + estreia de nova temporada/arco (tier='satellite')
- making_of_promo: bastidores, making of, especiais promocionais, talk shows (tier='satellite')

Também gera uma assinatura de humor 5D (`mood_signature`) para compensar obras
com poucas keywords no TMDB, mantendo fallback determinístico para `content_tier.py`.
"""

import asyncio
import logging
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx

from app.core.config import settings
from app.recommendation.content_tier import (
    _extract_base_franchise_title,
    _extract_genres,
    _normalize_keywords,
    classify_content,
)
from app.recommendation.vector_builder import NOISE_KEYWORDS

logger = logging.getLogger(__name__)

EDITORIAL_FORMATS: Tuple[str, ...] = (
    "core",
    "prestige_short",
    "franchise_short",
    "pure_recap",
    "hybrid_recap",
    "making_of_promo",
)

MOOD_KEYS: Tuple[str, ...] = (
    "tense",
    "emotional",
    "cerebral",
    "comfort",
    "adrenaline",
)

_RECAP_OR_SPECIAL_MARKERS = (
    "recap",
    "compilation",
    "compilação",
    "edited from tv series",
    "tv compilation",
    "omnibus",
    "resumo",
    "crônicas",
    "chronicles",
    "one-shot",
    "one shot",
    "curta",
    "short film",
    "short",
    "making of",
    "behind the scenes",
    "assembled",
    "bastidores",
    "por trás",
    "special presentation",
    "apresentação especial",
    "holiday special",
    "especial de natal",
    "especial de festas",
    "tv special",
    "podcast",
)

_ANIME_KEYWORDS = {"anime", "based on manga", "shounen", "shonen", "seinen", "isekai"}


def _get_field(item: Any, key: str, default: Any = None) -> Any:
    if item is None:
        return default
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _get_title(item: Any) -> str:
    return str(_get_field(item, "title") or _get_field(item, "name") or "").strip()


def _get_runtime(item: Any) -> int:
    raw = _get_field(item, "runtime")
    try:
        val = int(raw or 0)
        return val if val > 0 else 0
    except (TypeError, ValueError):
        return 0


def _get_clean_keywords(item: Any) -> List[str]:
    raw_kws = _get_field(item, "keywords_list") or _get_field(item, "keywords") or []
    clean: List[str] = []
    seen: Set[str] = set()
    for kw in raw_kws:
        name = (kw.get("name") if isinstance(kw, dict) else str(kw)).strip()
        low = name.lower()
        if not low or low in NOISE_KEYWORDS or low in seen:
            continue
        seen.add(low)
        clean.append(name)
    return clean


def _has_franchise_signal(item: Any) -> bool:
    if _get_field(item, "universe_key"):
        return True
    if _get_field(item, "collection_tmdb_id"):
        return True
    if _get_field(item, "belongs_to_collection"):
        return True
    if _get_field(item, "collection_name"):
        return True
    return False


def _get_year(item: Any) -> str:
    r_date = str(_get_field(item, "release_date") or _get_field(item, "first_air_date") or "").strip()
    if len(r_date) >= 4 and r_date[:4].isdigit():
        return r_date[:4]
    return ""


def _get_collection_label(item: Any) -> str:
    cname = _get_field(item, "collection_name") or _get_field(item, "universe_name")
    if cname:
        return str(cname).strip()
    btc = _get_field(item, "belongs_to_collection")
    if isinstance(btc, dict) and btc.get("name"):
        return str(btc["name"]).strip()
    if isinstance(btc, str) and btc.strip():
        return btc.strip()
    return ""


def should_inspect_with_decisions(item: Any, prioritize_ambiguous: bool = False) -> bool:
    """
    Indica se um item (dict ou ORM Media) deve ser enviado para /api/v1/decisions.
    Ignora itens nulos, sem título ou que já possuam `decision_metadata` não vazio.
    """
    if item is None:
        return False

    existing_dm = _get_field(item, "decision_metadata")
    if isinstance(existing_dm, dict) and existing_dm:
        return False

    title = _get_title(item)
    if not title:
        return False

    overview = str(_get_field(item, "overview") or "").strip()
    clean_kws = _get_clean_keywords(item)
    runtime = _get_runtime(item)

    if not prioritize_ambiguous:
        return len(overview) >= 20 or len(clean_kws) > 0 or runtime > 0

    # Prioriza itens ambíguos ou pobres em keywords para enriquecimento de mood
    if 0 < runtime < 55:
        return True

    if _has_franchise_signal(item):
        return True

    raw_kws = _get_field(item, "keywords_list") or _get_field(item, "keywords") or []
    kw_set = _normalize_keywords(raw_kws)
    if kw_set & _ANIME_KEYWORDS:
        return True

    text_blob = f"{title.lower()} {overview.lower()}"
    if any(marker in text_blob for marker in _RECAP_OR_SPECIAL_MARKERS) or any(
        marker in kw_set for marker in _RECAP_OR_SPECIAL_MARKERS
    ):
        return True

    genre_ids, genre_names = _extract_genres(item)
    if 99 in genre_ids or "documentário" in genre_names or "documentary" in genre_names:
        return True

    # Obras pobres em keywords recebem assinatura de mood 5D
    if len(clean_kws) < 2:
        return True

    return False


def _build_decision_state(item: Any) -> str:
    title = _get_title(item)
    media_type = _get_field(item, "media_type") or "movie"
    mtype_label = "Série" if media_type == "tv" else "Filme"
    runtime = _get_runtime(item)
    year = _get_year(item)
    _, genre_names = _extract_genres(item)
    collection = _get_collection_label(item)
    clean_kws = _get_clean_keywords(item)[:12]
    overview = str(_get_field(item, "overview") or "").strip()
    if len(overview) > 400:
        overview = overview[:400].rsplit(" ", 1)[0] + "..."

    parts = [f"Título: {title}", f"Tipo: {mtype_label}"]
    if runtime > 0:
        parts.append(f"Duração: {runtime} min")
    if year:
        parts.append(f"Ano: {year}")
    if genre_names:
        parts.append(f"Gêneros: {', '.join(sorted(genre_names)[:5])}")
    if collection:
        parts.append(f"Franquia/Coleção: {collection}")
    if clean_kws:
        parts.append(f"Keywords: {', '.join(clean_kws)}")
    if overview:
        parts.append(f"Sinopse: {overview}")

    return "\n".join(parts)


def _build_decision_questions() -> Dict[str, Any]:
    return {
        "editorial_format": {
            "type": "choice",
            "instructions": (
                "Classifique o formato editorial desta obra audiovisual considerando título, "
                "duração, franquia, keywords e sinopse. Filmes de anime canônicos (ex.: arcos "
                "inéditos nos cinemas) devem ser 'core', mesmo se tiverem tag 'compilation'."
            ),
            "criteria": {
                "core": "Longa-metragem ou série principal e canônica (não é curta, recap nem bastidores).",
                "prestige_short": "Curta-metragem autoral, premiado ou independente com valor artístico próprio.",
                "franchise_short": "Curta-metragem, one-shot ou extra derivado de uma franquia maior.",
                "pure_recap": "Filme/especial que apenas recompila ou resume episódios já exibidos de uma série.",
                "hybrid_recap": "Compilação de episódios anteriores combinada com a estreia de novo arco/temporada.",
                "making_of_promo": "Making of, bastidores, podcast oficial, talk show ou especial promocional.",
            },
        },
        "is_standalone_entry": {
            "type": "noul",
            "instructions": (
                "Esta obra funciona como porta de entrada independente para quem nunca viu a franquia ou série?"
            ),
            "criteria": {
                "true": "Pode ser assistida de forma independente sem exigir conhecimento prévio da série/franquia.",
                "false": "Exige ter assistido previamente à série ou a outros títulos da mesma franquia.",
            },
        },
        "mood_tense": {
            "type": "noul",
            "instructions": "Esta obra transmite forte tensão, suspense, mistério ou urgência psicológica?",
        },
        "mood_emotional": {
            "type": "noul",
            "instructions": "Esta obra é fortemente emocional, dramática, comovente ou melancólica?",
        },
        "mood_cerebral": {
            "type": "noul",
            "instructions": "Esta obra é cerebral, reflexiva, complexa ou instigante intelectualmente?",
        },
        "mood_comfort": {
            "type": "noul",
            "instructions": "Esta obra tem tom acolhedor, leve, reconfortante ou bem-humorado?",
        },
        "mood_adrenaline": {
            "type": "noul",
            "instructions": "Esta obra entrega alta adrenalina, ação intensa, ritmo acelerado ou espetáculo?",
        },
    }


def _clamp_prob(value: Any, default: float = 0.0) -> float:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(val) or math.isinf(val):
        return default
    return max(0.0, min(1.0, val))


def _extract_noul_prob(entry: Any) -> Optional[float]:
    if entry is None:
        return None
    if isinstance(entry, (int, float)):
        return _clamp_prob(entry)
    if isinstance(entry, bool):
        return 1.0 if entry else 0.0
    if isinstance(entry, dict):
        for key in ("noul", "probability", "p_true", "score", "value"):
            if key in entry and isinstance(entry[key], (int, float)):
                return _clamp_prob(entry[key])
        probs = entry.get("probabilities")
        if isinstance(probs, dict):
            if "true" in probs and isinstance(probs["true"], (int, float)):
                return _clamp_prob(probs["true"])
            if True in probs and isinstance(probs[True], (int, float)):
                return _clamp_prob(probs[True])
    return None


def _parse_decision_response(body: Any, model_slug: str) -> Optional[Dict[str, Any]]:
    if not isinstance(body, dict):
        return None

    answers = body.get("answers") or body.get("decisions") or body
    if not isinstance(answers, dict):
        return None

    raw_ef = answers.get("editorial_format")
    chosen_format: Optional[str] = None
    probabilities: Dict[str, float] = {}
    format_confidence: float = 0.8

    if isinstance(raw_ef, str) and raw_ef in EDITORIAL_FORMATS:
        chosen_format = raw_ef
    elif isinstance(raw_ef, dict):
        raw_choice = raw_ef.get("choice") or raw_ef.get("value") or raw_ef.get("answer")
        raw_probs = raw_ef.get("probabilities")
        if isinstance(raw_probs, dict):
            for k, v in raw_probs.items():
                if k in EDITORIAL_FORMATS and isinstance(v, (int, float)):
                    probabilities[k] = round(_clamp_prob(v), 4)
        if isinstance(raw_choice, str) and raw_choice in EDITORIAL_FORMATS:
            chosen_format = raw_choice
        elif probabilities:
            chosen_format = max(probabilities, key=probabilities.get)

        if "confidence" in raw_ef and isinstance(raw_ef["confidence"], (int, float)):
            format_confidence = _clamp_prob(raw_ef["confidence"], default=0.8)
        elif probabilities:
            if chosen_format and chosen_format in probabilities:
                format_confidence = probabilities[chosen_format]
            else:
                format_confidence = max(probabilities.values())
        else:
            format_confidence = 0.8

    if chosen_format not in EDITORIAL_FORMATS:
        return None

    if not probabilities:
        probabilities = {chosen_format: round(format_confidence, 4)}

    standalone_prob = _extract_noul_prob(answers.get("is_standalone_entry"))
    if standalone_prob is None:
        standalone_prob = 0.5

    mood_signature: Dict[str, float] = {}
    for mk in MOOD_KEYS:
        m_val = _extract_noul_prob(answers.get(f"mood_{mk}"))
        mood_signature[mk] = round(m_val if m_val is not None else 0.0, 4)

    return {
        "editorial_format": chosen_format,
        "format_confidence": round(_clamp_prob(format_confidence, 0.8), 4),
        "probabilities": probabilities,
        "is_standalone_entry": round(standalone_prob, 4),
        "mood_signature": mood_signature,
        "model": model_slug,
    }


async def classify_media_with_decisions(
    item: Any,
    timeout: float = 3.5,
) -> Optional[Dict[str, Any]]:
    """
    Chama POST {OPENAI_BASE_URL}/decisions percorrendo `settings.decision_models`
    em caso de erro transitório. Retorna `decision_metadata` estruturado ou `None`.
    """
    if not settings.DECISIONS_ENABLED:
        return None
    api_key = (settings.OPENAI_API_KEY or "").strip()
    if not api_key or item is None:
        return None

    models_chain = settings.decision_models
    if not models_chain:
        return None

    title = _get_title(item)
    if not title:
        return None

    url = f"{settings.OPENAI_BASE_URL.rstrip('/')}/decisions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://omniwatch.app",
        "X-Title": "OmniWatch",
    }
    state = _build_decision_state(item)
    questions = _build_decision_questions()

    async with httpx.AsyncClient(timeout=timeout) as client:
        for idx_m, model_slug in enumerate(models_chain):
            payload = {
                "model": model_slug,
                "state": state,
                "questions": questions,
            }
            try:
                resp = await client.post(url, json=payload, headers=headers, timeout=timeout)
                if resp.status_code == 200:
                    parsed = _parse_decision_response(resp.json(), model_slug)
                    if parsed is not None:
                        return parsed
                    logger.warning(f"[Decisions] Resposta inválida/incompleta do modelo {model_slug} para '{title}'.")
                else:
                    logger.warning(
                        f"[Decisions] Modelo {model_slug} retornou HTTP {resp.status_code}"
                        + (f"; tentando fallback {models_chain[idx_m + 1]}..." if idx_m + 1 < len(models_chain) else ".")
                    )
            except Exception as exc:
                logger.warning(
                    f"[Decisions] Falha em {model_slug} ({type(exc).__name__}: {exc})"
                    + (f"; tentando fallback {models_chain[idx_m + 1]}..." if idx_m + 1 < len(models_chain) else ".")
                )

    return None


async def classify_media_batch_with_decisions(
    items: List[Any],
    max_items: int = 20,
    concurrency: int = 6,
    prioritize_ambiguous: bool = True,
    timeout: float = 3.5,
) -> Dict[int, Dict[str, Any]]:
    """
    Classifica em lote os itens elegíveis (até `max_items`) usando semáforo de concorrência.
    Retorna `{orig_index: decision_metadata}` apenas para as classificações bem-sucedidas.
    """
    if not items or not settings.DECISIONS_ENABLED or not settings.OPENAI_API_KEY:
        return {}

    target_indices: List[int] = []
    for idx, it in enumerate(items):
        if should_inspect_with_decisions(it, prioritize_ambiguous=prioritize_ambiguous):
            target_indices.append(idx)
            if len(target_indices) >= max_items:
                break

    if not target_indices:
        return {}

    sem = asyncio.Semaphore(max(1, concurrency))

    async def _run_one(idx: int) -> Tuple[int, Optional[Dict[str, Any]]]:
        async with sem:
            res = await classify_media_with_decisions(items[idx], timeout=timeout)
            return idx, res

    pairs = await asyncio.gather(*[_run_one(i) for i in target_indices], return_exceptions=True)
    results: Dict[int, Dict[str, Any]] = {}
    for pair in pairs:
        if isinstance(pair, Exception):
            continue
        idx, dm = pair
        if dm is not None:
            results[idx] = dm
    return results


def _map_editorial_to_format_tier(editorial_format: str, media_type: str) -> Tuple[str, str]:
    if editorial_format == "core":
        return ("series" if media_type == "tv" else "feature", "core")
    if editorial_format == "prestige_short":
        return ("prestige_short", "core")
    if editorial_format == "franchise_short":
        return ("franchise_short", "satellite")
    if editorial_format == "pure_recap":
        return ("recap", "satellite")
    if editorial_format == "hybrid_recap":
        return ("hybrid_recap", "satellite")
    if editorial_format == "making_of_promo":
        return ("making_of", "satellite")
    return ("series" if media_type == "tv" else "feature", "core")


def resolve_editorial_classification(
    item: Any,
    seen_series_titles: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """
    Resolve a classificação editorial final de um item (zero I/O):
    1. Usa `decision_metadata` se `editorial_format` for válido e `format_confidence >= 0.55`.
    2. Caso contrário, faz fallback determinístico para `classify_content`.
    """
    media_type = str(_get_field(item, "media_type") or "movie")
    dm = _get_field(item, "decision_metadata")

    if isinstance(dm, dict):
        ef = dm.get("editorial_format")
        try:
            conf = float(dm.get("format_confidence", 1.0))
        except (TypeError, ValueError):
            conf = 0.0
        if ef in EDITORIAL_FORMATS and conf >= 0.55:
            c_fmt, c_tier = _map_editorial_to_format_tier(ef, media_type)
            return {
                "editorial_format": ef,
                "content_format": c_fmt,
                "content_tier": c_tier,
                "format_confidence": conf,
                "is_standalone_entry": dm.get("is_standalone_entry"),
                "mood_signature": dm.get("mood_signature") or {},
                "source": "decisions",
            }

    # Fallback heurístico via content_tier.py
    h_fmt, _ = classify_content(item, seen_series_titles)
    if h_fmt in ("feature", "series"):
        ef = "core"
    elif h_fmt == "recap":
        ef = "pure_recap"
    elif h_fmt == "short":
        if _has_franchise_signal(item):
            ef = "franchise_short"
        else:
            try:
                vote_avg = float(_get_field(item, "vote_average") or 0.0)
            except (TypeError, ValueError):
                vote_avg = 0.0
            ef = "prestige_short" if vote_avg >= 6.8 else "franchise_short"
    else:
        # making_of, talk, special
        ef = "making_of_promo"

    c_fmt, c_tier = _map_editorial_to_format_tier(ef, media_type)
    return {
        "editorial_format": ef,
        "content_format": c_fmt,
        "content_tier": c_tier,
        "format_confidence": 0.5,
        "is_standalone_entry": None,
        "mood_signature": (dm.get("mood_signature") or {}) if isinstance(dm, dict) else {},
        "source": "heuristic",
    }


def evaluate_user_candidate_eligibility(
    candidate: Dict[str, Any],
    user_items: Optional[List[Any]] = None,
    seen_series_titles: Optional[Set[str]] = None,
    dismissed_records: Optional[List[Any]] = None,
) -> Tuple[bool, float, Optional[str]]:
    """
    Avalia elegibilidade adaptativa por usuário para um candidato.
    Retorna `(should_allow, score_delta, badge_tag)`.
    """
    info = resolve_editorial_classification(candidate, seen_series_titles)
    ef = info["editorial_format"]
    title = _get_title(candidate)
    base_title = _extract_base_franchise_title(title)

    u_items = list(user_items or [])
    d_records = list(dismissed_records or [])

    if ef == "making_of_promo":
        return (False, 0.0, None)

    if ef == "core":
        # Mesmo se Decisions retornar 'core', títulos explicitamente rotulados como compilação/recap
        # (ex.: "Chainsaw Man: A Compilação" com keywords 'compilation' + 'recap' em TV)
        # devem passar pelo filtro adaptativo de recap.
        title_l = title.lower()
        kws_set = {
            (str(k.get("name", "")) if isinstance(k, dict) else str(k)).strip().lower()
            for k in (_get_field(candidate, "keywords_list") or _get_field(candidate, "keywords") or [])
        }
        explicit_comp_title = any(
            tok in title_l for tok in ("a compilação", "compilação", ": compilation", "recap", "resumo")
        )
        both_comp_and_recap_kws = "compilation" in kws_set and "recap" in kws_set
        if explicit_comp_title or both_comp_and_recap_kws:
            ef = "pure_recap"

    if ef == "core":
        # Mesmo se o TMDB tiver tag suja 'compilation', se Decisions classificar como 'core'
        # com confiança >= 0.70, o filme canônico (ex.: Mugen Train) é resgatado/permitido.
        is_standalone = info.get("is_standalone_entry")
        if (
            is_standalone is not None
            and float(is_standalone) < 0.25
            and not candidate.get("_collection_redirect")
        ):
            user_positive_or_watched_bases: Set[str] = set(seen_series_titles or set())
            for ui in u_items:
                ui_base = _extract_base_franchise_title(_get_title(ui))
                if ui_base:
                    ui_status = str(_get_field(ui, "status") or "")
                    ui_fav = bool(_get_field(ui, "is_favorite"))
                    ui_rating = float(_get_field(ui, "rating") or 0.0)
                    if ui_fav or ui_rating >= 3.5 or ui_status in ("completed", "watching"):
                        user_positive_or_watched_bases.add(ui_base)
            if base_title and base_title not in user_positive_or_watched_bases:
                return (True, -5.0, None)
        return (True, 0.0, None)

    if ef == "prestige_short":
        rt = _get_runtime(candidate)
        badge = f"🎞️ Curta · {rt} min" if rt > 0 else "🎞️ Curta Autoral"

        pos_prestige = 0
        for ui in u_items:
            ui_info = resolve_editorial_classification(ui, seen_series_titles)
            if ui_info["editorial_format"] == "prestige_short":
                ui_fav = bool(_get_field(ui, "is_favorite"))
                ui_rating = float(_get_field(ui, "rating") or 0.0)
                if ui_fav or ui_rating >= 4.0:
                    pos_prestige += 1

        dis_prestige = 0
        for dr in d_records:
            dr_info = resolve_editorial_classification(dr, seen_series_titles)
            if dr_info["editorial_format"] == "prestige_short":
                dis_prestige += 1

        net_dis = dis_prestige - pos_prestige
        if net_dis >= 3:
            return (True, -10.0, badge)
        if pos_prestige >= 1:
            return (True, 2.5, badge)
        return (True, 0.0, badge)

    if ef == "franchise_short":
        matches_loved_franchise = False
        if base_title:
            for ui in u_items:
                ui_base = _extract_base_franchise_title(_get_title(ui))
                if ui_base and ui_base == base_title:
                    ui_fav = bool(_get_field(ui, "is_favorite"))
                    ui_rating = float(_get_field(ui, "rating") or 0.0)
                    if ui_fav or ui_rating >= 4.0:
                        matches_loved_franchise = True
                        break
        if matches_loved_franchise:
            return (True, 0.0, "🎬 Curta de Franquia")
        return (True, -6.0, "🎬 Extra de Franquia")

    if ef in ("pure_recap", "hybrid_recap"):
        seen_titles = set(seen_series_titles or set())
        series_status: Optional[str] = None
        if base_title:
            for ui in u_items:
                ui_mtype = str(_get_field(ui, "media_type") or "movie")
                ui_status = str(_get_field(ui, "status") or "")
                if ui_mtype == "tv" and ui_status in ("completed", "watching"):
                    ui_base = _extract_base_franchise_title(_get_title(ui))
                    if ui_base and ui_base == base_title:
                        series_status = ui_status
                        break

        watched_or_watching = bool(
            series_status in ("completed", "watching")
            or (base_title and base_title in seen_titles)
        )

        if watched_or_watching:
            if ef == "pure_recap":
                return (False, 0.0, None)
            # hybrid_recap
            if series_status == "watching":
                return (True, -4.0, "⏩ Recap + Estreia")
            # completed ou status desconhecido em seen_series_titles
            return (False, 0.0, None)

        # Série ainda não vista: verifica se usuário gosta de recaps
        liked_recaps = 0
        for ui in u_items:
            ui_info = resolve_editorial_classification(ui, seen_series_titles)
            if ui_info["editorial_format"] in ("pure_recap", "hybrid_recap"):
                ui_fav = bool(_get_field(ui, "is_favorite"))
                ui_rating = float(_get_field(ui, "rating") or 0.0)
                ui_status = str(_get_field(ui, "status") or "")
                if ui_fav or ui_rating >= 3.5 or ui_status == "completed":
                    liked_recaps += 1

        dismissed_recaps = 0
        for dr in d_records:
            dr_info = resolve_editorial_classification(dr, seen_series_titles)
            if dr_info["editorial_format"] in ("pure_recap", "hybrid_recap"):
                dismissed_recaps += 1

        user_likes_recaps = liked_recaps >= 1 and dismissed_recaps < 2
        if not user_likes_recaps:
            return (False, 0.0, None)
        return (True, 2.0, "⏩ Filme-Resumo")

    return (True, 0.0, None)


def _extract_mood_vector(item: Any) -> Optional[List[float]]:
    dm = _get_field(item, "decision_metadata")
    if not isinstance(dm, dict):
        return None
    mood = dm.get("mood_signature")
    if not isinstance(mood, dict):
        return None
    vec: List[float] = []
    for k in MOOD_KEYS:
        if k not in mood:
            return None
        try:
            vec.append(max(0.0, min(1.0, float(mood[k]))))
        except (TypeError, ValueError):
            return None
    if not any(v > 0.0 for v in vec):
        return None
    return vec


def compute_mood_alignment_bonus(
    candidate: Dict[str, Any],
    user_items: Optional[List[Any]] = None,
) -> float:
    """
    Compensa candidatos pobres em keywords (< 2 keywords limpas) usando similaridade
    cosseno sobre a assinatura de mood 5D das obras positivas do usuário.
    """
    if not candidate or not user_items:
        return 0.0

    if len(_get_clean_keywords(candidate)) >= 2:
        return 0.0

    cand_vec = _extract_mood_vector(candidate)
    if cand_vec is None:
        return 0.0

    pos_vecs: List[List[float]] = []
    for ui in user_items:
        ui_fav = bool(_get_field(ui, "is_favorite"))
        ui_rating = float(_get_field(ui, "rating") or 0.0)
        ui_status = str(_get_field(ui, "status") or "")
        if not (ui_fav or ui_rating >= 4.0 or ui_status == "completed"):
            continue
        m_vec = _extract_mood_vector(ui)
        if m_vec is not None:
            pos_vecs.append(m_vec)

    if not pos_vecs:
        return 0.0

    n = float(len(pos_vecs))
    avg_vec = [sum(v[i] for v in pos_vecs) / n for i in range(len(MOOD_KEYS))]

    dot = sum(cand_vec[i] * avg_vec[i] for i in range(len(MOOD_KEYS)))
    norm_c = math.sqrt(sum(c * c for c in cand_vec))
    norm_u = math.sqrt(sum(u * u for u in avg_vec))
    if norm_c <= 0.0 or norm_u <= 0.0:
        return 0.0

    sim = dot / (norm_c * norm_u)
    if sim < 0.70:
        return 0.0

    return round(min(4.5, max(0.0, ((sim - 0.65) / 0.35) * 4.5)), 1)
