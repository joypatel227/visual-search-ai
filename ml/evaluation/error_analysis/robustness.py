"""Controlled query-text and synthetic image-perturbation robustness evaluation."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance


@dataclass(frozen=True)
class QueryPerturbationCase:
    """Single deterministic textual perturbation derived from a canonical query."""

    variant_name: str
    perturbed_query: str


def generate_query_perturbations(query_text: str) -> list[QueryPerturbationCase]:
    """Generate controlled lexical, casing, order, typo, & length variations."""
    cleaned = " ".join(query_text.strip().split())
    words = cleaned.split()
    variants: list[QueryPerturbationCase] = [
        QueryPerturbationCase("uppercase", cleaned.upper()),
        QueryPerturbationCase("punctuation", f"{cleaned}?!"),
    ]
    if len(words) >= 2:
        variants.append(QueryPerturbationCase("reordered_words", " ".join(reversed(words))))
        # Minor plural/singular tweak on last alphabetic word
        last = words[-1]
        if re.fullmatch(r"[a-zA-Z]{4,}", last):
            toggled = last[:-1] if last.lower().endswith("s") else f"{last}s"
            variants.append(
                QueryPerturbationCase("singular_plural_toggle", " ".join([*words[:-1], toggled]))
            )
    # Deterministic minor 1-char swap typo inside first long word (>= 5 chars)
    typo_words = list(words)
    for idx, w in enumerate(typo_words):
        if len(w) >= 5 and w.isalpha():
            typo_words[idx] = f"{w[0]}{w[2]}{w[1]}{w[3:]}"
            variants.append(QueryPerturbationCase("minor_spelling_typo", " ".join(typo_words)))
            break

    variants.append(QueryPerturbationCase("expanded_description", f"clear photo showing {cleaned}"))
    if len(words) >= 3:
        variants.append(QueryPerturbationCase("shortened_keywords", " ".join(words[:2])))
    return variants


def compute_topk_jaccard(baseline_ids: Sequence[str], variant_ids: Sequence[str]) -> float:
    """Compute Jaccard set overlap over ranked Top-K IDs."""
    a, b = set(baseline_ids), set(variant_ids)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return round(len(a & b) / float(len(a | b)), 6)


def evaluate_query_robustness(
    base_queries: Sequence[tuple[str, str]],
    search_fn: Callable[[str], tuple[list[str], list[float]]],
) -> dict[str, Any]:
    """Evaluate ranking stability and score drift across textual perturbations."""
    per_variant_jaccards: dict[str, list[float]] = {}
    top1_agreements: dict[str, list[float]] = {}
    score_drifts: dict[str, list[float]] = {}
    details: list[dict[str, Any]] = []

    for qid, qtext in base_queries:
        base_ids, base_scores = search_fn(qtext)
        base_top1_id = base_ids[0] if base_ids else None
        base_top1_sc = base_scores[0] if base_scores else None
        for case in generate_query_perturbations(qtext):
            var_ids, var_scores = search_fn(case.perturbed_query)
            jac = compute_topk_jaccard(base_ids, var_ids)
            top1_ok = 1.0 if (var_ids and var_ids[0] == base_top1_id) else 0.0
            drift = (
                round(abs(float(var_scores[0]) - float(base_top1_sc)), 6)
                if (var_scores and base_top1_sc is not None)
                else None
            )
            per_variant_jaccards.setdefault(case.variant_name, []).append(jac)
            top1_agreements.setdefault(case.variant_name, []).append(top1_ok)
            if drift is not None:
                score_drifts.setdefault(case.variant_name, []).append(drift)
            details.append(
                {
                    "query_id": qid,
                    "variant_name": case.variant_name,
                    "perturbed_query": case.perturbed_query,
                    "jaccard_at_k": jac,
                    "top1_preserved": bool(top1_ok),
                    "top1_score_abs_delta": drift,
                }
            )

    summary_by_variant = {
        vname: {
            "count": len(vals),
            "mean_jaccard_at_k": round(sum(vals) / len(vals), 6),
            "top1_preservation_rate": round(
                sum(top1_agreements[vname]) / len(top1_agreements[vname]), 6
            ),
            "mean_top1_score_abs_delta": (
                round(sum(score_drifts[vname]) / len(score_drifts[vname]), 6)
                if score_drifts.get(vname)
                else None
            ),
        }
        for vname, vals in sorted(per_variant_jaccards.items())
    }
    return {
        "base_query_count": len(base_queries),
        "total_perturbation_runs": len(details),
        "summary_by_variant": summary_by_variant,
        "details": details[:60],
    }


def generate_synthetic_image_perturbations(
    source_image_path: Path,
    output_dir: Path,
    *,
    prefix: str = "img",
) -> list[dict[str, Any]]:
    """Create non-destructive synthetic image variants strictly labeled as synthetic fixtures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, Any]] = []
    with Image.open(source_image_path) as src:
        rgb = src.convert("RGB")
        w, h = rgb.size

        # 1. Downscaled 0.75x resize
        rw, rh = max(32, int(w * 0.75)), max(32, int(h * 0.75))
        p_res = output_dir / f"{prefix}_resize75.png"
        rgb.resize((rw, rh), Image.Resampling.BILINEAR).save(p_res, format="PNG")
        generated.append(
            {"transform": "resize_0.75x", "origin": "synthetic_robustness_fixture", "path": p_res}
        )

        # 2. JPEG recompression quality=55
        p_jpg = output_dir / f"{prefix}_jpeg55.jpg"
        rgb.save(p_jpg, format="JPEG", quality=55)
        generated.append(
            {"transform": "jpeg_q55", "origin": "synthetic_robustness_fixture", "path": p_jpg}
        )

        # 3. Brightness boost 1.25x & darken 0.75x
        p_bri = output_dir / f"{prefix}_bright125.png"
        ImageEnhance.Brightness(rgb).enhance(1.25).save(p_bri, format="PNG")
        generated.append(
            {
                "transform": "brightness_1.25",
                "origin": "synthetic_robustness_fixture",
                "path": p_bri,
            }
        )

        p_drk = output_dir / f"{prefix}_dark075.png"
        ImageEnhance.Brightness(rgb).enhance(0.75).save(p_drk, format="PNG")
        generated.append(
            {
                "transform": "brightness_0.75",
                "origin": "synthetic_robustness_fixture",
                "path": p_drk,
            }
        )

        # 4. Mild center crop 85%
        mx, my = int(w * 0.075), int(h * 0.075)
        p_crop = output_dir / f"{prefix}_crop85.png"
        rgb.crop((mx, my, max(mx + 16, w - mx), max(my + 16, h - my))).save(p_crop, format="PNG")
        generated.append(
            {
                "transform": "center_crop_85pct",
                "origin": "synthetic_robustness_fixture",
                "path": p_crop,
            }
        )

        # 5. Mild rotation 8 deg
        p_rot = output_dir / f"{prefix}_rot8.png"
        rgb.rotate(8, expand=False, fillcolor=(128, 128, 128)).save(p_rot, format="PNG")
        generated.append(
            {"transform": "rotate_8deg", "origin": "synthetic_robustness_fixture", "path": p_rot}
        )

        # 6. Partial corner occlusion patch
        occ = rgb.copy()
        draw = ImageDraw.Draw(occ)
        draw.rectangle((0, 0, max(16, int(w * 0.25)), max(16, int(h * 0.25))), fill=(0, 0, 0))
        p_occ = output_dir / f"{prefix}_occlude_tl25.png"
        occ.save(p_occ, format="PNG")
        generated.append(
            {
                "transform": "partial_occlusion_tl25",
                "origin": "synthetic_robustness_fixture",
                "path": p_occ,
            }
        )

    return generated


def evaluate_image_embedding_stability(
    base_embedding: np.ndarray,
    variant_embeddings: Sequence[tuple[str, np.ndarray]],
    *,
    retrieval_fn: Callable[[np.ndarray], tuple[list[str], list[float]]] | None = None,
    expected_media_id: str | None = None,
) -> dict[str, Any]:
    """Measure cosine retention and optional top-K self-retrieval stability under perturbations."""
    per_transform: list[dict[str, Any]] = []
    cosines: list[float] = []
    for t_name, v_vec in variant_embeddings:
        cos_sim = round(float(np.clip(np.dot(base_embedding, v_vec), -1.0, 1.0)), 6)
        cosines.append(cos_sim)
        rec: dict[str, Any] = {
            "transform": t_name,
            "origin": "synthetic_robustness_fixture",
            "cosine_to_original": cos_sim,
        }
        if retrieval_fn is not None and expected_media_id is not None:
            r_ids, _ = retrieval_fn(v_vec)
            rec["top1_matched"] = bool(r_ids and r_ids[0] == expected_media_id)
            rec["topk_matched"] = bool(expected_media_id in r_ids)
        per_transform.append(rec)
    return {
        "variant_count": len(per_transform),
        "mean_cosine_to_original": round(sum(cosines) / len(cosines), 6) if cosines else None,
        "min_cosine_to_original": min(cosines) if cosines else None,
        "per_transform": per_transform,
    }
