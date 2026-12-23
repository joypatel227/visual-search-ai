# Deterministic Query Analysis & Profile Routing

## 1. Purpose

Visual search requests arrive with dramatically different signal signatures: raw filenames (`hero-tablet-video.mp4`), multi-object layouts (`"a computer mouse next to a keyboard"`), attribute-heavy nouns (`"red backpack"`), video scene requests (`"person walking in video"`), or image-anchored modifications. Phase 08 adds [`analyzer.py`](file:///D:/Shriyu/visual-search-ai/ml/retrieval/query_analysis/analyzer.py) to inspect queries deterministically **without an LLM**, routing each query to a transparent heuristic retrieval profile while preserving explicit user overrides.

## 2. Extracted Query Features

`analyze_query(...)` emits a structured `QueryAnalysisResult`:
- `normalized_query`: whitespace-normalized query string
- `lexical_terms`: ordered lowercase alphanumeric tokens filtering short English stop words cleanly (while falling back to full tokenization if stop-word removal empties short queries)
- `lexical_phrases`: exact quoted phrases extracted cleanly from double-quoted substrings
- `exact_filename_tokens`: image/video filename patterns (`*.webp`, `*.png`, `*.jpg`, `*.mp4`, etc.) and hyphen/underscore identifiers (e.g., `hero-tablet-video.mp4`, `case-fintech-ledger`)
- `object_class_hints`: mapped COCO category hints via `COCO_LABEL_ALIASES` (word-boundary matched, longer phrases checked first)
- `attribute_terms`: known visual modifiers (`red`, `black`, `wooden`, `outdoor`, `modern`, etc.)
- `multi_object_detected` & `has_video_cues` (`media_type == "video"`, time bounds, video frame ref, or explicit keywords like `video`/`scene`/`timestamp`)
- `spatial_parse`: optional 2D relationship extraction via `parse_spatial_query` (strictly ambiguous-safe; ambiguous clauses emit an explicit parsing limitation instead of guessing constraints)

## 3. Routing Precedence & Honest Boundaries

1. Explicit spatial constraint or unambiguous NL spatial relation → `spatial` (`spatial_relational`)
2. Explicit video filter/frame ref/time range/video domains → `video_scene` (`video_scene`)
3. Multimodal reference + text/concepts → `compositional` (`compositional_multimodal`)
4. Pure visual reference without text → `visual_similarity` (`visual_similarity`)
5. Exact filename token or quoted phrase → `exact_keyword` (`exact_keyword`)
6. Video keyword cues (`clip`, `frame`, `timestamp`, `scene`) → `video_scene` (`video_scene`)
7. Object alias hints (`len(tokens) <= 4` or multiple objects) → `object_centric` (`object_centric`)
8. General natural-language description → `balanced_hybrid` (`semantic_natural_language`)

**Design Guarantees**:
- Never emits fabricated intent probability scores (`confidence: 0.94`).
- Never silently elevates heuristic NL parses into hard SQL exclusion filters; parsed NL spatial pairs contribute soft evidence unless structured `spatial_constraints` + `require_spatial_satisfaction=true` are supplied explicitly.
- Query-analyzer routing priority handles filenames containing `"video"` (such as `"hero-tablet-video.mp4"`) as `exact_keyword` first rather than misclassifying filename lookups as pure visual video queries.

