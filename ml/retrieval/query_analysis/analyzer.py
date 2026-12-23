"""Deterministic query intent detection, term extraction, and FTS5 escaping."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from ml.retrieval.spatial import COCO_LABEL_ALIASES, ParsedSpatialQuery, parse_spatial_query

QueryIntentType = Literal[
    "exact_keyword",
    "spatial_relational",
    "object_centric",
    "compositional_multimodal",
    "visual_similarity",
    "video_scene",
    "semantic_natural_language",
    "hybrid_general",
]

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "which",
        "with",
    }
)

_ATTRIBUTE_MODIFIERS: frozenset[str] = frozenset(
    {
        "red",
        "blue",
        "green",
        "yellow",
        "black",
        "white",
        "dark",
        "light",
        "bright",
        "silver",
        "gray",
        "grey",
        "orange",
        "purple",
        "brown",
        "wooden",
        "metal",
        "glass",
        "outdoor",
        "indoor",
        "small",
        "large",
        "modern",
        "vintage",
        "clean",
        "minimal",
    }
)

_VIDEO_CUE_TERMS: frozenset[str] = frozenset(
    {"video", "videos", "clip", "clips", "frame", "frames", "scene", "segment", "timestamp"}
)

_FILENAME_HINT_RE = re.compile(
    r"\b[a-z0-9][a-z0-9._-]{1,}\.(?:jpg|jpeg|png|webp|mp4|mov|webm|mkv)\b",
    re.IGNORECASE,
)
_SLUG_IDENTIFIER_RE = re.compile(r"\b[a-z0-9]+(?:[-_][a-z0-9]+)+\b", re.IGNORECASE)
_QUOTED_PHRASE_RE = re.compile(r'"([^"]+)"')
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


@dataclass(frozen=True)
class QueryAnalysisResult:
    """Transparent deterministic breakdown of query signals and applicable channels."""

    raw_query_text: str | None
    normalized_query: str | None
    detected_intent: QueryIntentType
    recommended_profile: str
    lexical_terms: tuple[str, ...]
    lexical_phrases: tuple[str, ...]
    exact_filename_tokens: tuple[str, ...]
    object_class_hints: tuple[str, ...]
    attribute_terms: tuple[str, ...]
    multi_object_detected: bool
    has_video_cues: bool
    spatial_parse: ParsedSpatialQuery | None
    applicable_channels: tuple[str, ...]
    explicit_constraints: dict[str, object]
    parsing_limitations: tuple[str, ...] = field(default_factory=tuple)


def tokenize_lexical_terms(text: str, *, include_stop_words: bool = False) -> list[str]:
    """Extract normalized alphanumeric tokens preserving first-appearance order."""
    seen: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        tok = match.group(0)
        if not tok:
            continue
        if not include_stop_words and tok in _STOP_WORDS and len(tok) <= 4:
            continue
        if tok not in seen:
            seen.append(tok)
    return seen


def build_safe_fts5_query(
    text: str,
    *,
    phrases: Sequence[str] = (),
) -> tuple[str | None, list[str]]:
    """Construct a syntax-safe SQLite FTS5 MATCH expression without operator injection.

    Individual keywords are wrapped in double quotes to neutralize FTS5 reserved operators
    (``AND``, ``OR``, ``NOT``, ``NEAR``) and punctuation such as hyphens or colons.
    Returns ``(match_expression_or_None, extracted_tokens)``.
    """
    cleaned_phrases: list[str] = []
    for raw_p in phrases:
        p_toks = tokenize_lexical_terms(raw_p, include_stop_words=True)
        if p_toks:
            phrase_str = " ".join(p_toks)
            if phrase_str not in cleaned_phrases:
                cleaned_phrases.append(phrase_str)

    tokens = tokenize_lexical_terms(text, include_stop_words=False)
    if not tokens:
        tokens = tokenize_lexical_terms(text, include_stop_words=True)

    clauses: list[str] = [f'"{p}"' for p in cleaned_phrases]
    for tok in tokens:
        # Use prefix match only on >= 3 char tokens so partial stems still match identifiers.
        escaped = tok.replace('"', "")
        if len(escaped) >= 3:
            clauses.append(f'"{escaped}" OR "{escaped}"*')
        else:
            clauses.append(f'"{escaped}"')

    if not clauses:
        return None, []
    return " OR ".join(clauses), tokens


def analyze_query(
    *,
    query_text: str | None = None,
    has_reference_image: bool = False,
    has_reference_region: bool = False,
    has_reference_frame: bool = False,
    positive_concepts: Sequence[str] = (),
    negative_concepts: Sequence[str] = (),
    explicit_spatial_constraints_count: int = 0,
    media_type_filter: str | None = None,
    dataset_id: str | None = None,
    has_time_range_filter: bool = False,
    profile_override: str | None = None,
    target_domains: Sequence[str] | None = None,
) -> QueryAnalysisResult:
    """Analyze multimodal query signals deterministically without LLM assumptions."""
    cleaned_text = " ".join(query_text.strip().split()) if query_text else None
    limitations: list[str] = []

    raw_phrases = _QUOTED_PHRASE_RE.findall(cleaned_text) if cleaned_text else []
    tokens = tokenize_lexical_terms(cleaned_text, include_stop_words=False) if cleaned_text else []
    if cleaned_text and not tokens:
        tokens = tokenize_lexical_terms(cleaned_text, include_stop_words=True)

    filename_tokens: list[str] = []
    if cleaned_text:
        for pat in (_FILENAME_HINT_RE, _SLUG_IDENTIFIER_RE):
            for match in pat.finditer(cleaned_text):
                val = match.group(0).lower()
                if val not in filename_tokens:
                    filename_tokens.append(val)

    # Detect canonical COCO object hints from aliases in tokens and bigrams
    object_hints: list[str] = []
    if cleaned_text:
        lower_q = cleaned_text.lower()
        for alias, coco_label in sorted(COCO_LABEL_ALIASES.items(), key=lambda kv: -len(kv[0])):
            if re.search(rf"\b{re.escape(alias)}\b", lower_q) and coco_label not in object_hints:
                object_hints.append(coco_label)

    attr_terms = tuple(tok for tok in tokens if tok in _ATTRIBUTE_MODIFIERS)
    has_video_cues = (
        media_type_filter == "video"
        or has_reference_frame
        or has_time_range_filter
        or any(tok in _VIDEO_CUE_TERMS for tok in tokens)
        or (
            target_domains is not None
            and any(d in {"video_frame", "video_segment"} for d in target_domains)
        )
    )

    spatial_parse: ParsedSpatialQuery | None = None
    if cleaned_text and explicit_spatial_constraints_count == 0:
        spatial_parse = parse_spatial_query(cleaned_text)
        if (
            not spatial_parse.constraints
            and spatial_parse.limitations
            and "multiple" in spatial_parse.limitations.lower()
        ):
            limitations.append(spatial_parse.limitations)

    has_spatial = explicit_spatial_constraints_count > 0 or bool(
        spatial_parse and spatial_parse.constraints
    )
    has_reference = has_reference_image or has_reference_region or has_reference_frame
    has_concepts = bool(positive_concepts) or bool(negative_concepts)
    multi_object = len(object_hints) >= 2

    explicit_video_mode = (
        media_type_filter == "video"
        or has_reference_frame
        or has_time_range_filter
        or (
            target_domains is not None
            and all(d in {"video_frame", "video_segment"} for d in target_domains)
        )
    )

    # Deterministic intent classification & profile recommendation
    if has_spatial:
        intent: QueryIntentType = "spatial_relational"
        rec_profile = "spatial"
    elif explicit_video_mode:
        intent = "video_scene"
        rec_profile = "video_scene"
    elif has_reference and (cleaned_text or has_concepts):
        intent = "compositional_multimodal"
        rec_profile = "compositional"
    elif has_reference:
        intent = "visual_similarity"
        rec_profile = "visual_similarity"
    elif filename_tokens or len(raw_phrases) > 0:
        intent = "exact_keyword"
        rec_profile = "exact_keyword"
    elif has_video_cues:
        intent = "video_scene"
        rec_profile = "video_scene"
    elif object_hints and (multi_object or len(tokens) <= 4) and not has_concepts:
        intent = "object_centric"
        rec_profile = "object_centric"
    elif has_concepts:
        intent = "compositional_multimodal"
        rec_profile = "compositional"
    elif cleaned_text:
        intent = "semantic_natural_language"
        rec_profile = "balanced_hybrid"
    else:
        intent = "hybrid_general"
        rec_profile = "balanced_hybrid"

    if profile_override:
        rec_profile = profile_override

    channels: list[str] = []
    domains_set = set(target_domains) if target_domains else None
    if domains_set is None or "image" in domains_set:
        channels.append("dense_image")
    if (domains_set is None or "region" in domains_set) and (
        object_hints or has_spatial or has_reference_region or multi_object or cleaned_text
    ):
        channels.append("dense_region")
    if (domains_set is None or "video_frame" in domains_set) and (
        has_video_cues or domains_set is not None or has_reference_frame
    ):
        channels.append("dense_video_frame")
    if (domains_set is None or "video_segment" in domains_set) and (
        has_video_cues or domains_set is not None
    ):
        channels.append("dense_video_segment")
    if cleaned_text or object_hints or filename_tokens or positive_concepts:
        channels.append("sparse_lexical")

    limitations.append(
        "Rule-based query analyzer classifies explicit lexical and geometric patterns "
        "without LLM reasoning and does not emit calibrated intent probabilities."
    )
    if spatial_parse and spatial_parse.constraints and explicit_spatial_constraints_count == 0:
        limitations.append(
            "Detected NL spatial phrasing serves as soft re-ranking evidence unless "
            "explicit spatial constraints are supplied."
        )

    explicit_constraints: dict[str, object] = {
        "media_type": media_type_filter,
        "dataset_id": dataset_id,
        "has_time_range_filter": has_time_range_filter,
        "explicit_spatial_constraints_count": explicit_spatial_constraints_count,
    }

    return QueryAnalysisResult(
        raw_query_text=query_text,
        normalized_query=cleaned_text,
        detected_intent=intent,
        recommended_profile=rec_profile,
        lexical_terms=tuple(tokens),
        lexical_phrases=tuple(raw_phrases),
        exact_filename_tokens=tuple(filename_tokens),
        object_class_hints=tuple(object_hints),
        attribute_terms=attr_terms,
        multi_object_detected=multi_object,
        has_video_cues=has_video_cues,
        spatial_parse=spatial_parse,
        applicable_channels=tuple(channels),
        explicit_constraints=explicit_constraints,
        parsing_limitations=tuple(dict.fromkeys(limitations)),
    )
