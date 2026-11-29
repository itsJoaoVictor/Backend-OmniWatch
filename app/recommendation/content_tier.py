"""
Classificador puro e sem I/O de formato e tier de conteúdo (core vs. satellite).

Permite diferenciar obras centrais ('feature', 'series') de itens satélites
('talk', 'short', 'making_of', 'special', 'recap') usando apenas metadados já
disponíveis no objeto Media ou em dicionários de candidatos do TMDB.
"""

import re
from typing import Any, Dict, Optional, Set, Tuple


def _extract_base_franchise_title(title: Optional[str]) -> str:
    """Extrai o prefixo canônico de uma obra para agrupamento de franquia."""
    if not title:
        return ""
    base = str(title).strip().split(":")[0].split(" - ")[0].split(" – ")[0].strip()
    base = re.sub(
        r"\s+(?:[2-9]|ii|iii|iv|v|vi|vii|terceiro|para sempre|o filme|the movie|parte\s+\w+)$",
        "",
        base,
        flags=re.IGNORECASE,
    ).strip().lower()
    return base


def _normalize_keywords(raw_kws: Any) -> Set[str]:
    kw_set: Set[str] = set()
    for k in (raw_kws or []):
        if isinstance(k, dict):
            name = str(k.get("name", "")).strip().lower()
        else:
            name = str(k).strip().lower()
        if name:
            kw_set.add(name)
    return kw_set


def _extract_genres(item: Any) -> Tuple[Set[int], Set[str]]:
    genre_ids: Set[int] = set()
    genre_names: Set[str] = set()

    if isinstance(item, dict):
        raw_genres = item.get("genres") or []
        raw_genre_ids = item.get("genre_ids") or []
    else:
        raw_genres = getattr(item, "genres", None) or []
        raw_genre_ids = getattr(item, "genre_ids", None) or []

    for gid in raw_genre_ids:
        try:
            genre_ids.add(int(gid))
        except (TypeError, ValueError):
            pass

    for g in raw_genres:
        if isinstance(g, dict):
            gid = g.get("id")
            if gid is not None:
                try:
                    genre_ids.add(int(gid))
                except (TypeError, ValueError):
                    pass
            gname = str(g.get("name") or "").strip().lower()
            if gname:
                genre_names.add(gname)
        elif isinstance(g, int):
            genre_ids.add(g)
        elif isinstance(g, str):
            gname = g.strip().lower()
            if gname:
                genre_names.add(gname)

    return genre_ids, genre_names


def is_tv_recap_compilation(
    candidate: Dict[str, Any],
    seen_series_titles: Optional[Set[str]] = None,
) -> bool:
    """
    Camada 1 (Filtro Preventivo de Recaps/Compilações):
    Identifica filmes que são compilações/recaps de episódios de séries de TV
    (ex.: 'Demon Slayer: Vínculo de Irmãos', 'Attack on Titan: O Último Ataque'),
    preservando filmes canônicos/originais de franquia.
    """
    if candidate.get("media_type", "movie") != "movie":
        return False

    raw_kws = candidate.get("keywords_list") or candidate.get("keywords") or []
    kw_set = _normalize_keywords(raw_kws)

    if "edited from tv series" in kw_set or "tv compilation" in kw_set or "recap" in kw_set:
        return True

    title = str(candidate.get("title") or candidate.get("name") or "")
    overview = str(candidate.get("overview") or "").lower()
    base_title = _extract_base_franchise_title(title)

    if "compilation" in kw_set:
        if kw_set & {"anime", "based on manga", "shounen", "shonen", "seinen"}:
            return True
        if seen_series_titles and base_title and base_title in seen_series_titles:
            return True

    if seen_series_titles and base_title and base_title in seen_series_titles:
        recap_markers = (
            "reconta os primeiros episódios",
            "filme de compilação",
            "compilação dos episódios",
            "episódios compilados",
            "resumo da temporada",
            "recap",
            "omnibus",
        )
        text_blob = f"{title.lower()} {overview}"
        if any(marker in text_blob for marker in recap_markers):
            return True

    return False


def classify_content(
    item: Any,
    seen_series_titles: Optional[Set[str]] = None,
) -> Tuple[str, str]:
    """
    Classifica uma obra (Media ORM ou dict candidato) em (content_format, content_tier).

    - content_tier: 'core' | 'satellite'
    - content_format: 'feature' | 'series' | 'short' | 'talk' | 'making_of' | 'special' | 'recap'
    Documentários independentes sem vínculo de bastidores/franquia permanecem 'core'.
    """
    if item is None:
        return ("feature", "core")

    is_dict = isinstance(item, dict)
    media_type = (item.get("media_type") if is_dict else getattr(item, "media_type", None)) or "movie"
    title = str(
        (item.get("title") or item.get("name") or "")
        if is_dict
        else (getattr(item, "title", None) or getattr(item, "name", None) or "")
    )
    overview = str((item.get("overview") if is_dict else getattr(item, "overview", None)) or "")
    raw_kws = (
        (item.get("keywords_list") or item.get("keywords"))
        if is_dict
        else (getattr(item, "keywords_list", None) or getattr(item, "keywords", None))
    )
    kw_set = _normalize_keywords(raw_kws)
    genre_ids, genre_names = _extract_genres(item)

    raw_runtime = item.get("runtime") if is_dict else getattr(item, "runtime", None)
    try:
        runtime = int(raw_runtime or 0)
    except (TypeError, ValueError):
        runtime = 0

    universe_key = item.get("universe_key") if is_dict else getattr(item, "universe_key", None)
    collection_tmdb_id = item.get("collection_tmdb_id") if is_dict else getattr(item, "collection_tmdb_id", None)
    belongs_to_collection = item.get("belongs_to_collection") if is_dict else getattr(item, "belongs_to_collection", None)
    has_franchise_link = bool(universe_key or collection_tmdb_id or belongs_to_collection)

    title_lower = title.lower()

    # 1. Recaps/compilações de TV
    recap_dict = {
        "media_type": media_type,
        "title": title,
        "overview": overview,
        "keywords_list": list(kw_set),
    }
    if is_tv_recap_compilation(recap_dict, seen_series_titles):
        return ("recap", "satellite")

    # 2. Talk shows, podcasts e notícias
    if (
        (media_type == "tv" and bool({10767, 10763} & genre_ids or {"talk", "talk show", "news", "notícias"} & genre_names))
        or "podcast" in kw_set
        or "podcast" in title_lower
    ):
        return ("talk", "satellite")

    # 3. Bastidores / Making of de franquias (documentário independente continua 'core')
    is_doc = 99 in genre_ids or bool({"documentary", "documentário"} & genre_names)
    has_making_of_marker = bool({"making of", "behind the scenes"} & kw_set) or any(
        marker in title_lower for marker in ("making of", "assembled", "por trás", "bastidores")
    )
    if is_doc and (has_making_of_marker or has_franchise_link):
        return ("making_of", "satellite")

    # 4. Curtas e One-Shots (apenas quando há runtime válido < 40 ou marcador explícito)
    if media_type == "movie":
        has_short_kw = bool({"short film", "short", "one-shot", "one shot", "marvel one-shot"} & kw_set)
        has_short_title = any(
            marker in title_lower
            for marker in ("one-shot", "one shot", "curta-metragem", "curta metragem")
        )
        if (0 < runtime < 40) or has_short_kw or has_short_title:
            return ("short", "satellite")

    # 5. Especiais de TV / apresentações especiais
    has_special_kw = bool({"tv special", "holiday special", "special presentation"} & kw_set)
    has_special_title = any(
        marker in title_lower
        for marker in (
            "special presentation",
            "apresentação especial",
            "especial de natal",
            "especial de festas",
            "holiday special",
        )
    )
    if has_special_kw or has_special_title:
        return ("special", "satellite")

    # 6. Reality ligada a universo/franquia
    if media_type == "tv" and (10764 in genre_ids or "reality" in genre_names) and has_franchise_link:
        return ("talk", "satellite")

    # 7-8. Obras principais (core)
    if media_type == "tv":
        return ("series", "core")
    return ("feature", "core")
