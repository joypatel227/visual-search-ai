"""Resource-gated multimodal model inventory, comparison specs, & Pareto decision matrix."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ml.detection.model_manager import APPROVED_DETECTORS, inspect_local_detector_artifacts
from ml.encoders.model_manager import APPROVED_MODELS, inspect_local_artifacts


@dataclass(frozen=True)
class ModelComparisonSpec:
    """Verified documented specification separated from measured runtime status."""

    role: str  # "multimodal_encoder" | "object_detector"
    model_identifier: str
    model_family: str
    architecture: str
    pinned_revision: str
    training_objective: str
    parameter_count_approx: str
    embedding_dimension: int | None
    input_resolution: str
    artifact_size_approx_mb: float
    license_name: str
    cpu_suitability: str
    gpu_recommendation: str
    dependency_compatibility: str
    expected_strengths: str
    expected_limitations: str
    integration_complexity: str
    runtime_status: str  # "available_offline" | "blocked_uncached_resource_gate"
    measured_artifact_bytes: int | None
    provenance_fingerprint: str | None


def build_model_inventory_matrix(
    *,
    models_dir: Path,
    storage_root: Path | None = None,
) -> dict[str, Any]:
    """Audit cached offline models vs theoretical uncached alternatives truthfully."""
    rows: list[ModelComparisonSpec] = []

    encoder_docs = {
        "openai/clip-vit-base-patch32": {
            "family": "CLIP",
            "objective": "Symmetric InfoNCE contrastive loss over 400M web image-text pairs (WIT)",
            "params": "~151M (ViT-B/32 vision + 12-layer text Transformer)",
            "res": "224x224 (32x32 patches), 77 text tokens",
            "size_mb": 605.0,
            "cpu": "High (~80-110 ms/image, ~11-17 ms/text on i5-13420H CPU)",
            "gpu": "Optional (< 1.5 GB VRAM)",
            "deps": "Compatible offline (transformers 5.14.1, torch 2.13.0+cpu)",
            "strengths": "Fastest CPU CLIP baseline; 512-d shared space; zero extra dependencies.",
            "limits": "Coarse 32x32 patches miss tiny objects; 77-token cap; English-biased.",
            "complexity": "Integrated & verified offline (Phase 03 baseline)",
        },
        "openai/clip-vit-base-patch16": {
            "family": "CLIP",
            "objective": "Symmetric InfoNCE contrastive loss (OpenAI WIT-400M)",
            "params": "~150M (ViT-B/16 vision has 197 vs 50 tokens -> ~4x vision FLOPs)",
            "res": "224x224 (16x16 patches), 77 text tokens",
            "size_mb": 599.0,
            "cpu": "Moderate (~3.5-4x slower vision forward pass than ViT-B/32 on CPU)",
            "gpu": "Recommended (~1.8 GB VRAM)",
            "deps": "Transformers CLIPModel compatible; artifacts NOT cached locally",
            "strengths": "Finer 16x16 spatial patch detail for dense UI text & small objects.",
            "limits": "Roughly 4x slower CPU image encoding; still limited to 77 tokens.",
            "complexity": "Adapter ready via CLIPMultimodalEncoder; blocked by download/RAM gate",
        },
        "laion/CLIP-ViT-B-32-laion2B-s34B-b79K": {
            "family": "OpenCLIP",
            "objective": "Contrastive image-text pretraining on LAION-2B (public web scale)",
            "params": "~151M (ViT-B/32 architecture compatible with Transformers CLIPModel)",
            "res": "224x224 (32x32 patches), 77 text tokens",
            "size_mb": 605.0,
            "cpu": "High (~80-110 ms/image matching ViT-B/32 compute)",
            "gpu": "Optional (< 1.5 GB VRAM)",
            "deps": "Transformers CLIPModel / open_clip; artifacts NOT cached locally",
            "strengths": "Trained on open LAION-2B corpus; strong zero-shot benchmarks.",
            "limits": (
                "Slightly different text calibration vs OpenAI CLIP; needs separate 512-d index."
            ),
            "complexity": "Adapter ready via CLIPMultimodalEncoder; blocked by download/RAM gate",
        },
        "google/siglip-base-patch16-224": {
            "family": "SigLIP",
            "objective": "Pairwise Sigmoid contrastive loss eliminating global batch normalization",
            "params": "~203M (ViT-B/16 vision + SentencePiece text encoder)",
            "res": "224x224 (16x16 patches), 64 tokens",
            "size_mb": 813.0,
            "cpu": "Low-Moderate (~4x ViT-B/32 image compute + heavier text backbone)",
            "gpu": "Recommended (~2.0 GB VRAM)",
            "deps": "Transformers 5.14.1 includes models/siglip; artifacts NOT cached locally",
            "strengths": "Stronger fine-grained alignment and sigmoid calibration behavior.",
            "limits": "Larger weights (~813 MB), 768-d vectors (50% larger indexes), slower CPU.",
            "complexity": (
                "SigLIP adapter branch ready; needs isolated 768-d index (currently blocked)"
            ),
        },
        "google/siglip2-base-patch16-224": {
            "family": "SigLIP2",
            "objective": "Multi-objective sigmoid + captioning decoder + self-distillation",
            "params": "~203M+ (ViT-B/16 backbone, 768-d space)",
            "res": "224x224 (16x16 patches), 64 tokens",
            "size_mb": 860.0,
            "cpu": "Low-Moderate (CPU heavy at 16x16 patches)",
            "gpu": "Recommended (~2+ GB VRAM)",
            "deps": "Transformers 5.14.1 includes models/siglip2; artifacts NOT cached locally",
            "strengths": "Improved localization and multilingual representation over SigLIP v1.",
            "limits": "Largest weights; blocked by host RAM (0.56 GiB free) & offline policy.",
            "complexity": "Theoretical integration via AutoModel; currently blocked",
        },
    }

    for mid, spec in APPROVED_MODELS.items():
        st = inspect_local_artifacts(
            models_dir, mid, spec.default_revision, storage_root=storage_root
        )
        doc = encoder_docs.get(mid, {})
        rows.append(
            ModelComparisonSpec(
                role="multimodal_encoder",
                model_identifier=mid,
                model_family=doc.get("family", spec.architecture),
                architecture=spec.architecture,
                pinned_revision=spec.default_revision,
                training_objective=doc.get("objective", spec.description),
                parameter_count_approx=doc.get("params", "N/A"),
                embedding_dimension=spec.expected_embedding_dim,
                input_resolution=doc.get("res", "N/A"),
                artifact_size_approx_mb=float(doc.get("size_mb", 0.0)),
                license_name=spec.license_name,
                cpu_suitability=doc.get("cpu", "Unknown"),
                gpu_recommendation=doc.get("gpu", "Optional"),
                dependency_compatibility=doc.get("deps", "Unknown"),
                expected_strengths=doc.get("strengths", spec.intended_use),
                expected_limitations=doc.get("limits", spec.limitations),
                integration_complexity=doc.get("complexity", "Unknown"),
                runtime_status="available_offline"
                if st.available
                else "blocked_uncached_resource_gate",
                measured_artifact_bytes=st.artifact_bytes if st.available else None,
                provenance_fingerprint=st.preprocessing_fingerprint if st.available else None,
            )
        )

    detector_docs = {
        "PekingU/rtdetr_r18vd": {
            "family": "RT-DETR",
            "objective": "End-to-end transformer set prediction (GIoU + focal/varifocal loss)",
            "params": "~20M (ResNet-18d backbone + hybrid encoder)",
            "res": "640x640 RGB",
            "size_mb": 80.9,
            "cpu": "Moderate (~398 ms warm CPU inference measured in Phase 05)",
            "gpu": "Optional (< 1 GB VRAM)",
            "deps": "Compatible offline via Transformers pure-PIL RTDetrImageProcessorPil",
            "strengths": "NMS-free Apache-2.0 80-class COCO baseline (Phase 05 mAP@0.50=0.8333).",
            "limits": "Closed COCO vocabulary; small occluded items missed.",
            "complexity": "Integrated & verified offline (Phase 05 baseline)",
        },
        "hustvl/yolos-tiny": {
            "family": "YOLOS",
            "objective": "Pure ViT-Tiny encoder with bipartite matching DETR head",
            "params": "~6.5M",
            "res": "512x864 variable",
            "size_mb": 26.0,
            "cpu": "High (faster small-patch forward pass than larger ViTs; requires NMS)",
            "gpu": "Optional",
            "deps": "Transformers pure-PIL YolosImageProcessorPil; artifacts NOT cached locally",
            "strengths": "Minimal 26 MB weight footprint.",
            "limits": "Lower localization accuracy than RT-DETR R18vd; still closed-vocabulary.",
            "complexity": "Adapter ready via HFObjectDetector; blocked by uncached download gate",
        },
        "IDEA-Research/grounding-dino-tiny": {
            "family": "Grounding DINO",
            "objective": "Swin-T visual backbone + BERT text cross-modality fusion",
            "params": "~172M",
            "res": "800x1333",
            "size_mb": 690.0,
            "cpu": "Low (slow and memory-heavy for unconstrained CPU inference under low RAM)",
            "gpu": "Strongly Recommended (>= 2.5 GB VRAM)",
            "deps": "Transformers includes models/grounding_dino; artifacts NOT cached locally",
            "strengths": "Open-vocabulary phrase-grounded detection for non-COCO attributes.",
            "limits": "Slow on CPU with high RAM overhead (~1.5+ GB extra); unsuited to local CPU.",
            "complexity": "Deferred open-vocabulary detector; blocked by resource safety gate",
        },
    }

    for did, dspec in APPROVED_DETECTORS.items():
        dst = inspect_local_detector_artifacts(
            models_dir, did, dspec.default_revision, storage_root=storage_root
        )
        ddoc = detector_docs.get(did, {})
        rows.append(
            ModelComparisonSpec(
                role="object_detector",
                model_identifier=did,
                model_family=ddoc.get("family", dspec.architecture),
                architecture=dspec.architecture,
                pinned_revision=dspec.default_revision,
                training_objective=ddoc.get("objective", dspec.description),
                parameter_count_approx=ddoc.get("params", "N/A"),
                embedding_dimension=None,
                input_resolution=ddoc.get("res", "N/A"),
                artifact_size_approx_mb=float(ddoc.get("size_mb", 0.0)),
                license_name=dspec.license_name,
                cpu_suitability=ddoc.get("cpu", "Unknown"),
                gpu_recommendation=ddoc.get("gpu", "Optional"),
                dependency_compatibility=ddoc.get("deps", "Unknown"),
                expected_strengths=ddoc.get("strengths", dspec.description),
                expected_limitations=ddoc.get("limits", dspec.limitations),
                integration_complexity=ddoc.get("complexity", "Unknown"),
                runtime_status="available_offline"
                if dst.available
                else "blocked_uncached_resource_gate",
                measured_artifact_bytes=dst.artifact_bytes if dst.available else None,
                provenance_fingerprint=dst.weights_sha256 if dst.available else None,
            )
        )

    decision_matrix = {
        "lightweight_cpu": {
            "status": "verified_local_operational",
            "encoder": "openai/clip-vit-base-patch32",
            "detector": "PekingU/rtdetr_r18vd (disabled for interactive pure-text latency)",
            "retrieval_strategy": "hybrid_rerank_tuned (weighted_rrf + tuned detector weight)",
            "pareto_rationale": "Lowest CPU latency (608.9 MB CLIP + 80.9 MB RT-DETR).",
        },
        "balanced_local": {
            "status": "verified_local_operational",
            "encoder": "openai/clip-vit-base-patch32",
            "detector": "PekingU/rtdetr_r18vd (batch indexing only)",
            "retrieval_strategy": "hybrid_rerank + exact SHA dedup + query-aware profile routing",
            "pareto_rationale": "Pareto frontier on local CPU combining image/region/video + FTS5.",
        },
        "quality_focused": {
            "status": "theoretical_blocked_by_resource_gate",
            "encoder": "google/siglip-base-patch16-224 or openai/clip-vit-base-patch16",
            "detector": "PekingU/rtdetr_r18vd + IDEA-Research/grounding-dino-tiny (batch)",
            "retrieval_strategy": "Hybrid 768-d/512-d dense + calibrated no-match + MMR",
            "pareto_rationale": "Untested locally due to tight free RAM & offline gate.",
        },
        "future_gpu": {
            "status": "theoretical_blocked_by_cpu_torch",
            "encoder": "google/siglip2-base-patch16-224 on CUDA FP16 (RTX 4050 6 GB)",
            "detector": "IDEA-Research/grounding-dino-tiny + RT-DETR R18vd on CUDA",
            "retrieval_strategy": "Dense GPU batching + FAISS IndexFlatIP + learned reranker",
            "pareto_rationale": "Requires replacing torch+cpu (~3+ GB CUDA wheel) & GPU testing.",
        },
    }

    return {
        "available_offline_models": [
            asdict(r) for r in rows if r.runtime_status == "available_offline"
        ],
        "blocked_alternative_models": [
            asdict(r) for r in rows if r.runtime_status != "available_offline"
        ],
        "decision_matrix": decision_matrix,
    }
