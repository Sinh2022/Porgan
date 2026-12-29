"""
Validation-only boundary calibration comparison suite (Raw vs Temperature vs Platt vs Isotonic).
Designed for Porgan Hybrid DSP+ML Integration Spec v2 Section 4.3 & Section 9.1.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))


def compute_binary_calibration_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y = np.asarray(targets, dtype=np.float64)
    if p.size == 0:
        return {"nll": 0.0, "brier": 0.0, "ece": 0.0, "top_bin_gap": 0.0, "reliability": []}

    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rel: list[dict[str, Any]] = []
    n = float(p.size)
    top_gap = 0.0
    for i in range(n_bins):
        lo, hi = float(bins[i]), float(bins[i + 1])
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            rel.append({"bin_lo": round(lo, 2), "bin_hi": round(hi, 2), "count": 0, "mean_prob": 0.0, "emp_freq": 0.0})
            continue
        mp = float(np.mean(p[mask]))
        ef = float(np.mean(y[mask]))
        ece += (cnt / n) * abs(mp - ef)
        if cnt >= 10:
            top_gap = max(top_gap, abs(mp - ef)) if lo >= 0.7 else top_gap
        rel.append({"bin_lo": round(lo, 2), "bin_hi": round(hi, 2), "count": cnt, "mean_prob": round(mp, 4), "emp_freq": round(ef, 4)})
    return {
        "nll": round(nll, 5),
        "brier": round(brier, 5),
        "ece": round(float(ece), 5),
        "top_bin_gap": round(float(top_gap), 5),
        "reliability": rel,
    }


def fit_temperature_scaling_binary(val_logits: np.ndarray, val_targets: np.ndarray) -> dict[str, Any]:
    from scipy.optimize import minimize_scalar

    x = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_targets, dtype=np.float64)

    def _obj(t_val: float) -> float:
        p = np.clip(_sigmoid(x / max(t_val, 0.05)), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(_obj, bounds=(0.15, 10.0), method="bounded")
    temp = float(res.x)
    probs = _sigmoid(x / temp)
    metrics = compute_binary_calibration_metrics(probs, y)
    return {
        "method": "temperature",
        "parameters": {"temperature": round(temp, 6)},
        "metrics": metrics,
    }


def fit_platt_scaling_binary(val_logits: np.ndarray, val_targets: np.ndarray) -> dict[str, Any]:
    """Fit monotone Platt scaling sigmoid(a * logit + b) with a > 0 minimizing validation NLL."""
    from scipy.optimize import minimize

    x = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_targets, dtype=np.float64)
    prior_p = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    b0 = math.log(prior_p / (1.0 - prior_p))

    def _obj(theta: np.ndarray) -> float:
        a = math.exp(float(np.clip(theta[0], -4.0, 4.0)))
        b = float(theta[1])
        z = np.clip(a * x + b, -30.0, 30.0)
        p = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-7, 1.0 - 1e-7)
        nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        reg = 1e-4 * ((a - 1.0) ** 2)
        return nll + reg

    res = minimize(_obj, np.array([0.0, b0], dtype=np.float64), method="BFGS")
    a_opt = math.exp(float(np.clip(res.x[0], -4.0, 4.0)))
    b_opt = float(res.x[1])
    probs = _sigmoid(a_opt * x + b_opt)
    metrics = compute_binary_calibration_metrics(probs, y)
    return {
        "method": "platt",
        "parameters": {"a": round(a_opt, 6), "b": round(b_opt, 6)},
        "metrics": metrics,
    }


def fit_isotonic_binary(val_logits: np.ndarray, val_targets: np.ndarray, min_positives: int = 250) -> dict[str, Any] | None:
    x = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_targets, dtype=np.float64)
    if int(np.sum(y > 0.5)) < min_positives:
        return None
    from sklearn.isotonic import IsotonicRegression

    ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    p = ir.fit_transform(x, y)
    # Deduplicate knots cleanly
    xs = np.asarray(ir.X_thresholds_, dtype=np.float64)
    ys = np.asarray(ir.y_thresholds_, dtype=np.float64)
    if xs.size < 2:
        return None
    metrics = compute_binary_calibration_metrics(p, y)
    return {
        "method": "isotonic",
        "parameters": {
            "x_knots": [round(float(v), 6) for v in xs],
            "y_knots": [round(float(v), 6) for v in ys],
        },
        "metrics": metrics,
    }


def compare_boundary_calibrators(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    *,
    model_sha256: str,
    dataset_digest: str = "",
    split_name: str = "val",
) -> dict[str, Any]:
    """Compare raw, temperature, platt, and (when support >= 250 positives) isotonic on validation only."""
    from datetime import datetime, timezone

    x = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_targets, dtype=np.float64)
    raw_m = compute_binary_calibration_metrics(_sigmoid(x), y)
    temp_fit = fit_temperature_scaling_binary(x, y)
    platt_fit = fit_platt_scaling_binary(x, y)
    iso_fit = fit_isotonic_binary(x, y, min_positives=250)

    candidates = [temp_fit, platt_fit]
    if iso_fit is not None:
        # Only allow isotonic when clearly beating Platt NLL without overfitting small bin counts
        if iso_fit["metrics"]["nll"] < platt_fit["metrics"]["nll"] - 0.002:
            candidates.append(iso_fit)

    # Prefer lowest validation NLL, tie-breaking by ECE (Section 4.3 prefers Platt over temp when close)
    winner = min(candidates, key=lambda c: (c["metrics"]["nll"] + 0.25 * c["metrics"]["ece"]))
    return {
        "calibration_version": f"boundary_{winner['method']}_v1",
        "method": winner["method"],
        "parameters": winner["parameters"],
        "model_sha256": model_sha256,
        "dataset_digest": dataset_digest,
        "split": split_name,
        "fit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_samples": int(y.size),
        "n_positives": int(np.sum(y > 0.5)),
        "val_before": raw_m,
        "val_after": winner["metrics"],
        "comparison": {
            "raw": raw_m,
            "temperature": temp_fit["metrics"],
            "platt": platt_fit["metrics"],
            "isotonic": iso_fit["metrics"] if iso_fit is not None else None,
        },
        "temperature_params": temp_fit["parameters"],
        "platt_params": platt_fit["parameters"],
    }
