"""No-match threshold sweep evaluation and resource/sample-gated calibration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class NoMatchObservation:
    """Feature record for evaluating no-match / out-of-collection query rejection."""

    query_id: str
    split: str
    is_match: bool  # True = has verified relevant items; False = out-of-collection no-match
    max_semantic_similarity: float | None
    top1_top2_margin: float | None
    channel_agreement: int
    has_lexical_match: bool
    positive_concept_score: float | None = None
    constraints_satisfied: bool = True
    query_category: str = "general"


def _confusion_at_threshold(
    observations: Sequence[NoMatchObservation],
    threshold: float,
    *,
    lexical_bypass: bool = True,
) -> dict[str, Any]:
    """Treat predicting MATCH as positive class (`pred_match=True`) and NO-MATCH as negative.

    Note: Higher similarity >= threshold predicts MATCH (or exact/lexical hit if bypass True).
    """
    tp = tn = fp = fn = 0
    for obs in observations:
        sem = obs.max_semantic_similarity if obs.max_semantic_similarity is not None else -1.0
        pred_match = (sem >= threshold) or (lexical_bypass and obs.has_lexical_match)
        if obs.is_match and pred_match:
            tp += 1
        elif not obs.is_match and not pred_match:
            tn += 1
        elif not obs.is_match and pred_match:
            fp += 1
        else:
            fn += 1

    prec = round(tp / float(tp + fp), 6) if (tp + fp) > 0 else 0.0
    rec = round(tp / float(tp + fn), 6) if (tp + fn) > 0 else 0.0
    f1 = round(2.0 * prec * rec / (prec + rec), 6) if (prec + rec) > 0.0 else 0.0
    fpr = round(fp / float(fp + tn), 6) if (fp + tn) > 0 else None
    fnr = round(fn / float(fn + tp), 6) if (fn + tp) > 0 else None
    return {
        "threshold": round(float(threshold), 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fpr_nomatch_leaked": fpr,
        "fnr_valid_rejected": fnr,
    }


def evaluate_nomatch_threshold_sweep(
    observations: Sequence[NoMatchObservation],
    *,
    thresholds: Sequence[float] = (0.15, 0.18, 0.20, 0.22, 0.25, 0.28, 0.30, 0.35),
    lexical_bypass: bool = True,
) -> dict[str, Any]:
    """Sweep thresholds strictly without leaking held-out test labels into val selection."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    val_obs = [o for o in observations if o.split in {"dev", "val"}] or list(observations)
    test_obs = [o for o in observations if o.split == "test"]

    def _auc_scores(
        obs_list: Sequence[NoMatchObservation],
    ) -> tuple[float | None, float | None, str | None]:
        ys = [1 if o.is_match else 0 for o in obs_list]
        if len(set(ys)) < 2:
            return (
                None,
                None,
                "ROC-AUC / PR-AUC require at least one positive match and one negative no-match.",
            )
        scores = [
            float(o.max_semantic_similarity if o.max_semantic_similarity is not None else -1.0)
            for o in obs_list
        ]
        return (
            round(float(roc_auc_score(ys, scores)), 6),
            round(float(average_precision_score(ys, scores)), 6),
            None,
        )

    sweep_val = [
        _confusion_at_threshold(val_obs, t, lexical_bypass=lexical_bypass) for t in thresholds
    ]
    # Select threshold maximizing F1, minimizing FPR on ties
    best_row = max(
        sweep_val,
        key=lambda r: (
            r["f1"],
            -(r["fpr_nomatch_leaked"] if r["fpr_nomatch_leaked"] is not None else 1.0),
            r["threshold"],
        ),
    )
    selected_threshold = float(best_row["threshold"])

    val_roc, val_pr, val_auc_note = _auc_scores(val_obs)
    heldout_res: dict[str, Any] | None = None
    if test_obs:
        t_roc, t_pr, t_note = _auc_scores(test_obs)
        heldout_res = {
            "count": len(test_obs),
            "at_selected_val_threshold": _confusion_at_threshold(
                test_obs, selected_threshold, lexical_bypass=lexical_bypass
            ),
            "roc_auc": t_roc,
            "pr_auc": t_pr,
            "auc_note": t_note,
        }

    return {
        "disclaimer": (
            "Raw CLIP cosine similarities are uncalibrated heuristic signals, never probabilities."
        ),
        "selection_split_count": len(val_obs),
        "selected_threshold": selected_threshold,
        "selection_metrics": best_row,
        "selection_roc_auc": val_roc,
        "selection_pr_auc": val_pr,
        "selection_auc_note": val_auc_note,
        "threshold_sweep": sweep_val,
        "heldout_test_evaluation": heldout_res,
    }


def evaluate_gated_probability_calibration(
    train_obs: Sequence[NoMatchObservation],
    eval_obs: Sequence[NoMatchObservation],
    *,
    min_pos_samples: int = 15,
    min_neg_samples: int = 15,
) -> dict[str, Any]:
    """Attempt logistic/isotonic calibration only when sufficient class counts exist."""
    pos_n = sum(1 for o in train_obs if o.is_match)
    neg_n = sum(1 for o in train_obs if not o.is_match)

    if pos_n < min_pos_samples or neg_n < min_neg_samples:
        return {
            "calibrated": False,
            "status": "blocked_insufficient_labeled_samples",
            "train_positive_count": pos_n,
            "train_negative_count": neg_n,
            "required_min_positive": min_pos_samples,
            "required_min_negative": min_neg_samples,
            "reason": (
                f"Insufficient labeled samples ({pos_n} positive, {neg_n} negative; need >= "
                f"{min_pos_samples} positive and >= {min_neg_samples} negative) to fit reliable "
                "logistic/isotonic probability calibration without severe overfitting. Retaining "
                "uncalibrated heuristic thresholds explicitly labeled as non-probabilistic."
            ),
        }

    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss

    x_tr = np.asarray(
        [
            [
                float(o.max_semantic_similarity or 0.0),
                float(o.top1_top2_margin or 0.0),
                float(o.channel_agreement),
                1.0 if o.has_lexical_match else 0.0,
            ]
            for o in train_obs
        ],
        dtype=np.float64,
    )
    y_tr = np.asarray([1 if o.is_match else 0 for o in train_obs], dtype=np.int64)

    lr = LogisticRegression(random_state=42, max_iter=500)
    lr.fit(x_tr, y_tr)
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(x_tr[:, 0], y_tr)

    target = eval_obs if eval_obs else train_obs
    x_ev = np.asarray(
        [
            [
                float(o.max_semantic_similarity or 0.0),
                float(o.top1_top2_margin or 0.0),
                float(o.channel_agreement),
                1.0 if o.has_lexical_match else 0.0,
            ]
            for o in target
        ],
        dtype=np.float64,
    )
    y_ev = np.asarray([1 if o.is_match else 0 for o in target], dtype=np.int64)
    if len(set(y_ev.tolist())) < 2:
        return {
            "calibrated": False,
            "status": "blocked_single_class_eval_split",
            "train_positive_count": pos_n,
            "train_negative_count": neg_n,
            "reason": "Evaluation split lacks both positive and negative classes.",
        }

    p_lr = np.clip(lr.predict_proba(x_ev)[:, 1], 1e-6, 1.0 - 1e-6)
    p_iso = np.clip(iso.predict(x_ev[:, 0]), 1e-6, 1.0 - 1e-6)
    return {
        "calibrated": True,
        "status": "fitted",
        "train_positive_count": pos_n,
        "train_negative_count": neg_n,
        "eval_count": len(target),
        "logistic_brier": round(float(brier_score_loss(y_ev, p_lr)), 6),
        "logistic_log_loss": round(float(log_loss(y_ev, p_lr)), 6),
        "isotonic_brier": round(float(brier_score_loss(y_ev, p_iso)), 6),
        "isotonic_log_loss": round(float(log_loss(y_ev, p_iso)), 6),
    }
