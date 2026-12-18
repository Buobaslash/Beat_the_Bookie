"""Proper scoring rules, expanding temporal CV splits, HAC DM test, block bootstrap, and baselines."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score

_PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from src.config import (
    CLASS_TO_IDX,
    CLASSES,
    COMMON_START_SEASON,
    EVAL_START_SEASON,
    IDX_TO_CLASS,
    LEAD_DAYS,
    RANDOM_SEED,
    season_start_year,
)

WILSON_Z_95: float = 1.959963984540054


def encode_outcomes(y_true: Any) -> np.ndarray:
    """Encode outcome labels ('H','D','A' or integer 0,1,2) into int64 indices (H=0, D=1, A=2)."""
    arr = np.asarray(y_true)
    if arr.ndim != 1:
        raise ValueError(f"y_true must be 1D, got shape {arr.shape}")
    if arr.dtype.kind in ("i", "u"):
        out = arr.astype(np.int64, copy=False)
        if not np.isin(out, [0, 1, 2]).all():
            raise ValueError(f"Integer y_true values must be in {{0, 1, 2}}, got {np.unique(out)}")
        return out
    out = np.empty(len(arr), dtype=np.int64)
    for idx, val in enumerate(arr):
        key = str(val).strip().upper()
        if key not in CLASS_TO_IDX:
            raise ValueError(f"Invalid outcome label {val!r}; expected one of {CLASSES}")
        out[idx] = CLASS_TO_IDX[key]
    return out


def validate_probs(probs: Any, n_expected: int | None = None) -> np.ndarray:
    """Validate (N, 3) probability matrix ordered strictly as [p_H, p_D, p_A]."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"probs must have shape (N, 3) for {CLASSES}, got {p.shape}")
    if n_expected is not None and p.shape[0] != n_expected:
        raise ValueError(f"probs length {p.shape[0]} != y_true length {n_expected}")
    if not np.isfinite(p).all():
        raise ValueError("probs contains NaN or Inf values.")
    if (p < -1e-9).any():
        raise ValueError(f"probs contains negative entries (min={p.min():.6g}).")
    p = np.clip(p, 0.0, 1.0)
    row_sums = p.sum(axis=1, keepdims=True)
    if not np.allclose(row_sums, 1.0, atol=1e-4):
        raise ValueError(
            f"probs rows must sum to 1.0 (min_sum={row_sums.min():.6f}, max_sum={row_sums.max():.6f})."
        )
    return p / row_sums


def rps_per_match(y_true: Any, probs: Any) -> np.ndarray:
    """Standard 3-class ordered Ranked Probability Score per match (H < D < A, H<->A symmetric).

    Formula: ``0.5 * ((cdf_p0 - cdf_y0)^2 + (cdf_p1 - cdf_y1)^2)`` where
    ``cdf_p0 = p_H``, ``cdf_p1 = p_H + p_D``.
    """
    y = encode_outcomes(y_true)
    p = validate_probs(probs, n_expected=len(y))
    cdf_p0 = p[:, 0]
    cdf_p1 = p[:, 0] + p[:, 1]
    cdf_y0 = (y == 0).astype(np.float64)
    cdf_y1 = (y <= 1).astype(np.float64)
    return 0.5 * ((cdf_p0 - cdf_y0) ** 2 + (cdf_p1 - cdf_y1) ** 2)


def rps_score(y_true: Any, probs: Any) -> float:
    """Mean 3-class Ranked Probability Score (lower is better)."""
    return float(np.mean(rps_per_match(y_true, probs)))


def log_loss_per_match(y_true: Any, probs: Any, eps: float = 1e-15) -> np.ndarray:
    """Natural-log negative log-likelihood (nats) per match."""
    y = encode_outcomes(y_true)
    p = validate_probs(probs, n_expected=len(y))
    p_true = np.clip(p[np.arange(len(y)), y], eps, 1.0)
    return -np.log(p_true)


def log_loss_score(y_true: Any, probs: Any, eps: float = 1e-15) -> float:
    """Mean multinomial log loss in nats (lower is better)."""
    return float(np.mean(log_loss_per_match(y_true, probs, eps=eps)))


def ignorance_score(y_true: Any, probs: Any, eps: float = 1e-15) -> float:
    """Mean ignorance score (base-2 log loss in bits; lower is better)."""
    y = encode_outcomes(y_true)
    p = validate_probs(probs, n_expected=len(y))
    p_true = np.clip(p[np.arange(len(y)), y], eps, 1.0)
    return float(np.mean(-np.log2(p_true)))


def brier_per_match(y_true: Any, probs: Any) -> np.ndarray:
    """Multiclass Brier score per match in [0, 2] (lower is better)."""
    y = encode_outcomes(y_true)
    p = validate_probs(probs, n_expected=len(y))
    y_oh = np.zeros_like(p)
    y_oh[np.arange(len(y)), y] = 1.0
    return np.sum((p - y_oh) ** 2, axis=1)


def brier_score(y_true: Any, probs: Any) -> float:
    """Mean multiclass Brier score in [0, 2] (lower is better)."""
    return float(np.mean(brier_per_match(y_true, probs)))


def accuracy_score(y_true: Any, probs: Any) -> float:
    """Top-1 classification accuracy (argmax of [p_H, p_D, p_A])."""
    y = encode_outcomes(y_true)
    p = validate_probs(probs, n_expected=len(y))
    pred = np.argmax(p, axis=1)
    return float(np.mean(pred == y))


def macro_f1(y_true: Any, probs: Any) -> float:
    """Macro-averaged F1 across H, D, A."""
    y = encode_outcomes(y_true)
    p = validate_probs(probs, n_expected=len(y))
    pred = np.argmax(p, axis=1)
    return float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0))


def draw_auc(y_true: Any, probs: Any) -> float:
    """ROC-AUC for predicting draws (class D vs H/A) using p_D."""
    y = encode_outcomes(y_true)
    p = validate_probs(probs, n_expected=len(y))
    y_draw = (y == 1).astype(np.int64)
    if len(np.unique(y_draw)) < 2:
        return float("nan")
    return float(roc_auc_score(y_draw, p[:, 1]))


def draw_f1(y_true: Any, probs: Any) -> float:
    """Binary F1 score for the draw class (argmax == D)."""
    y = encode_outcomes(y_true)
    p = validate_probs(probs, n_expected=len(y))
    pred_draw = (np.argmax(p, axis=1) == 1).astype(np.int64)
    y_draw = (y == 1).astype(np.int64)
    return float(f1_score(y_draw, pred_draw, zero_division=0))


def _wilson_ci(successes: float, n: int, z: float = WILSON_Z_95) -> tuple[float, float]:
    """Compute Wilson 95% binomial confidence interval (low, high)."""
    if n <= 0:
        return float("nan"), float("nan")
    p_hat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def _binary_ece_bins(
    confidences: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute binned calibration stats with Wilson 95% CIs."""
    n = len(confidences)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    counts: list[int] = []
    accs: list[float] = []
    confs: list[float] = []
    w_lows: list[float] = []
    w_highs: list[float] = []
    ece = 0.0

    for b in range(n_bins):
        lo = edges[b]
        hi = edges[b + 1]
        if b == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        cnt = int(np.sum(mask))
        counts.append(cnt)
        if cnt == 0:
            accs.append(float("nan"))
            confs.append(float("nan"))
            w_lows.append(float("nan"))
            w_highs.append(float("nan"))
        else:
            k = float(np.sum(outcomes[mask]))
            acc = k / cnt
            conf = float(np.mean(confidences[mask]))
            w_lo, w_hi = _wilson_ci(k, cnt)
            accs.append(acc)
            confs.append(conf)
            w_lows.append(w_lo)
            w_highs.append(w_hi)
            ece += (cnt / n) * abs(acc - conf)

    return {
        "ece": float(ece),
        "n_bins": int(n_bins),
        "bin_edges": edges.tolist(),
        "bin_counts": counts,
        "bin_accuracies": accs,
        "bin_confidences": confs,
        "bin_wilson_low": w_lows,
        "bin_wilson_high": w_highs,
    }


def ece_multiclass(
    y_true: Any,
    probs: Any,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute multiclass top-label ECE and class-wise ECE with per-bin Wilson 95% CIs.

    Returns a dictionary containing:
    - ``ece``: top-label confidence ECE
    - ``classwise_ece``: mean of per-class one-vs-rest ECEs across H, D, A
    - ``n_bins``, ``bin_edges``, ``bin_counts``, ``bin_accuracies``,
      ``bin_confidences``, ``bin_wilson_low``, ``bin_wilson_high`` (top-label)
    - ``per_class``: dict keyed by ``"H"``, ``"D"``, ``"A"`` with identical bin details
    """
    y = encode_outcomes(y_true)
    p = validate_probs(probs, n_expected=len(y))

    top_conf = np.max(p, axis=1)
    top_correct = (np.argmax(p, axis=1) == y).astype(np.float64)
    top_stats = _binary_ece_bins(top_conf, top_correct, n_bins=n_bins)

    per_class: dict[str, dict[str, Any]] = {}
    for cls_idx, cls_name in enumerate(CLASSES):
        per_class[cls_name] = _binary_ece_bins(
            p[:, cls_idx], (y == cls_idx).astype(np.float64), n_bins=n_bins
        )

    classwise_ece = float(np.mean([per_class[c]["ece"] for c in CLASSES]))
    return {
        **top_stats,
        "classwise_ece": classwise_ece,
        "per_class": per_class,
    }


def evaluate_predictions(
    y_true: Any,
    probs: Any,
    n_bins: int = 10,
) -> dict[str, float | int]:
    """Evaluate predictions with all proper scoring rules and classification/calibration metrics."""
    y = encode_outcomes(y_true)
    p = validate_probs(probs, n_expected=len(y))
    ece_info = ece_multiclass(y, p, n_bins=n_bins)
    return {
        "n": int(len(y)),
        "rps": rps_score(y, p),
        "log_loss": log_loss_score(y, p),
        "ignorance": ignorance_score(y, p),
        "brier": brier_score(y, p),
        "accuracy": accuracy_score(y, p),
        "macro_f1": macro_f1(y, p),
        "draw_auc": draw_auc(y, p),
        "draw_f1": draw_f1(y, p),
        "ece": float(ece_info["ece"]),
        "classwise_ece": float(ece_info["classwise_ece"]),
    }


def iter_expanding_season_splits(
    df: pd.DataFrame,
    start_eval_season: str = EVAL_START_SEASON,
    min_train_season: str | None = COMMON_START_SEASON,
    lead_days: int = LEAD_DAYS,
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield ``(season, train_idx, val_idx)`` positional indices for expanding season CV.

    Enforces strict temporal separation:
    - ``train_season < val_season`` (and ``>= min_train_season`` when provided)
    - ``train_date <= val_min_date - pd.Timedelta(days=lead_days)``
    - Asserts ``max(train_date) < min(val_date)`` and gap >= ``lead_days`` days.

    Returned ``train_idx`` and ``val_idx`` are 0-based positional numpy arrays
    compatible with ``df.iloc[...]``, ``X[train_idx]``, and ``y[train_idx]``.
    """
    if "Season" not in df.columns or "match_date" not in df.columns:
        raise ValueError("df must contain 'Season' and 'match_date' columns.")

    dates = pd.to_datetime(df["match_date"])
    season_years = df["Season"].map(season_start_year).to_numpy(dtype=np.int64)
    start_eval_yr = season_start_year(start_eval_season)
    min_train_yr = (
        season_start_year(min_train_season) if min_train_season is not None else -10**9
    )

    unique_seasons = sorted(df["Season"].unique(), key=season_start_year)
    eval_seasons = [s for s in unique_seasons if season_start_year(s) >= start_eval_yr]

    for season in eval_seasons:
        s_yr = season_start_year(season)
        val_mask = (season_years == s_yr)
        val_idx = np.flatnonzero(val_mask)
        if len(val_idx) == 0:
            continue

        val_min_date = dates.iloc[val_idx].min()
        cutoff_date = val_min_date - pd.Timedelta(days=lead_days)

        train_mask = (
            (season_years >= min_train_yr)
            & (season_years < s_yr)
            & (dates <= cutoff_date).to_numpy()
        )
        train_idx = np.flatnonzero(train_mask)
        if len(train_idx) == 0:
            raise AssertionError(
                f"Empty training split for validation season {season} "
                f"(min_train_season={min_train_season}, lead_days={lead_days})."
            )

        train_max_date = dates.iloc[train_idx].max()
        gap_days = int((val_min_date - train_max_date).days)
        if not (train_max_date < val_min_date and gap_days >= lead_days):
            raise AssertionError(
                f"Temporal separation violated on fold {season}: "
                f"train_max={train_max_date.date()}, val_min={val_min_date.date()}, "
                f"gap_days={gap_days} < lead_days={lead_days}."
            )

        yield season, train_idx, val_idx


def diebold_mariano_ttest(
    loss_a: Any,
    loss_b: Any,
    max_lag: int | None = None,
) -> dict[str, float | int]:
    """Diebold-Mariano test with Newey-West HAC standard errors on ``d = loss_a - loss_b``.

    Negative ``mean_diff`` and ``dm_stat`` indicate that model A has lower loss
    (better performance) than model B.
    """
    a = np.asarray(loss_a, dtype=np.float64)
    b = np.asarray(loss_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b):
        raise ValueError(f"loss_a and loss_b must be 1D of equal length, got {a.shape}, {b.shape}")
    n = len(a)
    if n < 2:
        raise ValueError(f"Need at least 2 observations for DM test, got {n}")

    d = a - b
    mean_diff = float(np.mean(d))
    d_centered = d - mean_diff

    if max_lag is None:
        lag_cap = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    else:
        lag_cap = int(max_lag)
    lag_cap = max(0, min(lag_cap, n - 1))

    gamma_0 = float(np.dot(d_centered, d_centered) / n)
    lrv = gamma_0
    for lag in range(1, lag_cap + 1):
        weight = 1.0 - lag / (lag_cap + 1.0)
        gamma_k = float(np.dot(d_centered[lag:], d_centered[:-lag]) / n)
        lrv += 2.0 * weight * gamma_k

    # Guard against numerical negativity in extreme finite samples
    if lrv <= 0.0:
        lrv = max(gamma_0, 0.0)

    se = float(np.sqrt(lrv / n))
    if se == 0.0:
        dm_stat = 0.0
        p_value = 1.0
    else:
        dm_stat = float(mean_diff / se)
        p_value = float(2.0 * stats.t.sf(abs(dm_stat), df=n - 1))

    return {
        "mean_diff": mean_diff,
        "dm_stat": dm_stat,
        "p_value": p_value,
        "se": se,
        "max_lag": int(lag_cap),
        "n": int(n),
    }


def paired_block_bootstrap(
    loss_a: Any,
    loss_b: Any,
    dates: Any,
    block_days: int = 28,
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
) -> dict[str, float | int]:
    """Non-overlapping 28-day calendar-block bootstrap on ``d = loss_a - loss_b``.

    Negative ``mean_diff`` means model A outperforms model B.
    """
    a = np.asarray(loss_a, dtype=np.float64)
    b = np.asarray(loss_b, dtype=np.float64)
    dt = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    if len(a) != len(b) or len(a) != len(dt):
        raise ValueError("loss_a, loss_b, and dates must have identical lengths.")
    if block_days <= 0:
        raise ValueError(f"block_days must be positive, got {block_days}")

    d = a - b
    order = np.argsort(dt.to_numpy(), kind="mergesort")
    d_sorted = d[order]
    dt_sorted = dt.iloc[order].reset_index(drop=True)

    # Pandas 3.0 safe day difference (never divide int64 timestamps by 86.4e12)
    days_since_start = (dt_sorted - dt_sorted.iloc[0]).dt.days.to_numpy(dtype=np.int64)
    block_ids = days_since_start // int(block_days)
    _, inverse = np.unique(block_ids, return_inverse=True)
    n_blocks = int(inverse.max()) + 1

    block_sums = np.bincount(inverse, weights=d_sorted, minlength=n_blocks).astype(np.float64)
    block_counts = np.bincount(inverse, minlength=n_blocks).astype(np.float64)

    rng = np.random.default_rng(seed)
    sampled_blocks = rng.integers(0, n_blocks, size=(int(n_boot), n_blocks))
    boot_sums = block_sums[sampled_blocks].sum(axis=1)
    boot_counts = block_counts[sampled_blocks].sum(axis=1)
    boot_means = boot_sums / boot_counts

    mean_diff = float(np.mean(d_sorted))
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))

    # Centered two-sided bootstrap p-value for H0: mean_diff == 0
    boot_centered = boot_means - mean_diff
    p_boot = float((np.sum(np.abs(boot_centered) >= abs(mean_diff)) + 1) / (n_boot + 1))

    return {
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_boot": p_boot,
        "n_blocks": n_blocks,
        "n_boot": int(n_boot),
    }


def predict_uni(n: int) -> np.ndarray:
    """Uniform reference baseline: [1/3, 1/3, 1/3] for each of n fixtures."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    return np.full((n, 3), 1.0 / 3.0, dtype=np.float64)


def predict_frq(y_train: Any, n_val: int, alpha: float = 1.0) -> np.ndarray:
    """Laplace-smoothed empirical class-frequency baseline in strict (H, D, A) order."""
    if n_val < 0:
        raise ValueError(f"n_val must be non-negative, got {n_val}")
    if alpha < 0.0:
        raise ValueError(f"alpha must be non-negative, got {alpha}")
    y = encode_outcomes(y_train)
    counts = np.bincount(y, minlength=3).astype(np.float64)
    probs = (counts + alpha) / (len(y) + 3.0 * alpha)
    return np.tile(probs, (n_val, 1))


def predict_with_draw_rule(
    probs: Any,
    draw_thresh: float,
    margin_thresh: float,
    as_labels: bool = False,
) -> np.ndarray:
    """Post-processing draw-predicting decision rule (leaves p_H, p_D, p_A unchanged).

    Predicts ``D`` when ``p_D >= draw_thresh`` AND ``abs(p_H - p_A) <= margin_thresh``;
    otherwise predicts ``H`` if ``p_H >= p_A`` else ``A``.
    """
    p = validate_probs(probs)
    is_draw = (p[:, 1] >= float(draw_thresh)) & (
        np.abs(p[:, 0] - p[:, 2]) <= float(margin_thresh)
    )
    pred_idx = np.where(is_draw, 1, np.where(p[:, 0] >= p[:, 2], 0, 2)).astype(np.int64)
    if as_labels:
        return np.array([IDX_TO_CLASS[int(k)] for k in pred_idx], dtype=object)
    return pred_idx


def tune_draw_decision_rule(
    y_true: Any,
    probs: Any,
    draw_grid: np.ndarray | None = None,
    margin_grid: np.ndarray | None = None,
    max_acc_drop: float | None = 0.02,
) -> dict[str, Any]:
    """Tune (draw_thresh, margin_thresh) strictly on OOF validation probabilities.

    Maximizes macro-F1 (tie-broken by accuracy, then draw-F1) subject to an optional
    accuracy guardrail ``acc >= argmax_acc - max_acc_drop``. Does not modify ``probs``.
    """
    y = encode_outcomes(y_true)
    p = validate_probs(probs, n_expected=len(y))

    argmax_pred = np.argmax(p, axis=1)
    base_acc = float(np.mean(argmax_pred == y))
    base_macro_f1 = float(f1_score(y, argmax_pred, average="macro", zero_division=0))
    base_draw_f1 = float(f1_score((y == 1).astype(int), (argmax_pred == 1).astype(int), zero_division=0))
    base_draw_count = int(np.sum(argmax_pred == 1))

    if draw_grid is None:
        draw_grid = np.round(np.arange(0.20, 0.361, 0.005), 4)
    if margin_grid is None:
        margin_grid = np.round(np.arange(0.02, 0.401, 0.01), 4)

    min_acc = -1.0 if max_acc_drop is None else (base_acc - float(max_acc_drop))
    best: dict[str, Any] | None = None
    best_key: tuple[float, float, float] | None = None

    for dt in draw_grid:
        for mt in margin_grid:
            pred = predict_with_draw_rule(p, float(dt), float(mt), as_labels=False)
            acc = float(np.mean(pred == y))
            if acc < min_acc:
                continue
            mf1 = float(f1_score(y, pred, average="macro", zero_division=0))
            df1 = float(f1_score((y == 1).astype(int), (pred == 1).astype(int), zero_division=0))
            key = (mf1, acc, df1)
            if best_key is None or key > best_key:
                best_key = key
                best = {
                    "draw_thresh": float(dt),
                    "margin_thresh": float(mt),
                    "macro_f1": mf1,
                    "draw_f1": df1,
                    "accuracy": acc,
                    "n_draws_pred": int(np.sum(pred == 1)),
                    "n_draws_actual": int(np.sum(y == 1)),
                    "n_matches": int(len(y)),
                    "max_acc_drop": max_acc_drop,
                    "argmax_macro_f1": base_macro_f1,
                    "argmax_draw_f1": base_draw_f1,
                    "argmax_accuracy": base_acc,
                    "argmax_n_draws_pred": base_draw_count,
                }

    if best is None:
        raise RuntimeError("No threshold pair satisfied the accuracy guardrail.")
    return best


if __name__ == "__main__":
    from src.clean import load_clean_data

    df = load_clean_data()
    splits = list(iter_expanding_season_splits(df))
    print(f"Expanding CV folds: {len(splits)}, total val matches: {sum(len(v) for _, _, v in splits)}")

    oof_y: list[np.ndarray] = []
    oof_uni: list[np.ndarray] = []
    oof_frq: list[np.ndarray] = []
    oof_dates: list[pd.Series] = []
    for season, tr_idx, va_idx in splits:
        y_tr = df["FTR"].iloc[tr_idx].to_numpy()
        y_va = df["FTR"].iloc[va_idx].to_numpy()
        oof_y.append(y_va)
        oof_uni.append(predict_uni(len(va_idx)))
        oof_frq.append(predict_frq(y_tr, len(va_idx)))
        oof_dates.append(df["match_date"].iloc[va_idx])

    y_all = np.concatenate(oof_y)
    p_uni = np.vstack(oof_uni)
    p_frq = np.vstack(oof_frq)
    d_all = pd.concat(oof_dates, ignore_index=True)

    print("UNI metrics:", evaluate_predictions(y_all, p_uni))
    print("FRQ metrics:", evaluate_predictions(y_all, p_frq))
    dm = diebold_mariano_ttest(rps_per_match(y_all, p_frq), rps_per_match(y_all, p_uni))
    bb = paired_block_bootstrap(rps_per_match(y_all, p_frq), rps_per_match(y_all, p_uni), d_all)
    print("DM (FRQ vs UNI):", dm)
    print("Block Bootstrap (FRQ vs UNI):", bb)
