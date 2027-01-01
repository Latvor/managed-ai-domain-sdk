"""Corollary 8.1 Nyquist Jitter & Stage-2 Orthogonality Gate.

Computes from order-reversed replicate scores and per-unit channel score matrices:
- Single-run normalized jitter sigma_hat = sqrt(sum(((a_i - b_i)/(q - 1))^2) / (2 * n))
- Quadratic-weighted Cohen's kappa_w
- Nyquist optimal discrete resolution q* = floor(1 / (2 * sigma_hat))
- Symmetric Jacobi PCA eigenvalues and Participation-Ratio effective rank
- Automatic channel lifecycle recommendations:
    * compile_to_tier0      when sigma_hat == 0.0 and kappa_w == 1.0
    * prune_noisy_collinear when sigma_hat > 0.25 or max(|r|) > 0.85
    * retain_q4             when sigma_hat <= 0.125 (and non-collinear)
    * cap_q3_or_split       when 0.125 < sigma_hat <= 0.25 (and non-collinear)
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

FORMAT = "nyquist-orthogonality-gate/1"

ACTION_COMPILE_TIER0 = "compile_to_tier0"
ACTION_RETAIN_Q4 = "retain_q4"
ACTION_CAP_Q3_OR_SPLIT = "cap_q3_or_split"
ACTION_PRUNE_NOISY_COLLINEAR = "prune_noisy_collinear"

DEFAULT_SIGMA_Q4_MAX = 0.125
DEFAULT_SIGMA_PRUNE_MIN = 0.25
DEFAULT_COLLINEAR_R_MAX = 0.85
DEFAULT_WATCH_R_MIN = 0.40


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Exact Pearson correlation coefficient in [-1, 1]; returns 0.0 for constant series."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mx, my = _mean(xs), _mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    if dx <= 1e-12 or dy <= 1e-12:
        return 0.0
    val = num / (dx * dy)
    return max(-1.0, min(1.0, val))


def rms_jitter_sigma(
    run1: Sequence[float],
    run2: Sequence[float],
    *,
    q_levels: int = 4,
) -> float:
    """Single-run normalized replicate jitter sigma_hat over order-reversed replicates."""
    if len(run1) != len(run2):
        raise ValueError("replicate series must have equal length")
    if q_levels < 2:
        raise ValueError("q_levels must be >= 2")
    if not run1:
        return 0.0
    scale = float(q_levels - 1)
    sq_sum = sum(((float(a) - float(b)) / scale) ** 2 for a, b in zip(run1, run2))
    return math.sqrt(sq_sum / (2.0 * len(run1)))


def quadratic_weighted_kappa(
    run1: Sequence[float],
    run2: Sequence[float],
    *,
    q_levels: int = 4,
) -> float:
    """Quadratic-weighted Cohen's kappa_w across q_levels ordinal levels [0..q_levels-1]."""
    if len(run1) != len(run2):
        raise ValueError("replicate series must have equal length")
    if q_levels < 2:
        raise ValueError("q_levels must be >= 2")
    n = len(run1)
    if n == 0:
        return 0.0
    obs = [[0] * q_levels for _ in range(q_levels)]
    for x, y in zip(run1, run2):
        xi = max(0, min(q_levels - 1, int(round(float(x)))))
        yi = max(0, min(q_levels - 1, int(round(float(y)))))
        obs[xi][yi] += 1
    row_s = [sum(r) for r in obs]
    col_s = [sum(obs[i][j] for i in range(q_levels)) for j in range(q_levels)]
    denom_scale = float((q_levels - 1) ** 2)
    num = 0.0
    den = 0.0
    for i in range(q_levels):
        for j in range(q_levels):
            w = ((i - j) ** 2) / denom_scale
            expected = (row_s[i] * col_s[j]) / float(n)
            num += w * obs[i][j]
            den += w * expected
    if den <= 1e-12:
        return 1.0 if num <= 1e-12 else 0.0
    return 1.0 - (num / den)


def nyquist_optimal_q(sigma: float) -> tuple[int | None, float | str]:
    """Return (q_star = floor(1 / (2*sigma)), continuous_q_ceiling) per Corollary 8.1."""
    if sigma < 0.0 or not math.isfinite(sigma):
        raise ValueError("sigma must be finite and >= 0")
    if sigma <= 1e-12:
        return None, "inf"
    ceiling = 1.0 / (2.0 * sigma)
    q_star = max(1, int(math.floor(ceiling)))
    return q_star, round(ceiling, 4)


def jacobi_eigenvalues(
    matrix: Sequence[Sequence[float]],
    *,
    max_sweeps: int = 60,
    tol: float = 1e-10,
) -> list[float]:
    """Eigenvalues of a real symmetric matrix via classical cyclic Jacobi rotations."""
    n = len(matrix)
    if n == 0:
        return []
    a = [[float(v) for v in row] for row in matrix]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) <= tol:
                    continue
                tau = (a[q][q] - a[p][p]) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                a[p][p] -= t * apq
                a[q][q] += t * apq
                a[p][q] = a[q][p] = 0.0
                for k in range(n):
                    if k == p or k == q:
                        continue
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = a[p][k] = c * akp - s * akq
                    a[k][q] = a[q][k] = s * akp + c * akq
        if max_off <= tol:
            break
    return sorted((max(0.0, a[i][i]) for i in range(n)), reverse=True)


def compute_orthogonality_summary(
    channel_scores: Mapping[str, Sequence[float]],
    *,
    collinear_r_threshold: float = DEFAULT_COLLINEAR_R_MAX,
    watch_r_threshold: float = DEFAULT_WATCH_R_MIN,
) -> dict[str, Any]:
    """Compute Stage-2 correlation matrix, Jacobi PCA eigenvalues, and Participation-Ratio rank."""
    all_channels = sorted(channel_scores.keys())
    lengths = {len(channel_scores[c]) for c in all_channels}
    if len(lengths) > 1:
        raise ValueError("all channel score vectors must have the same number of observations")
    n_obs = next(iter(lengths), 0)

    active = [c for c in all_channels if len(set(channel_scores[c])) > 1]
    constant = [c for c in all_channels if c not in active]
    m = len(active)
    if m == 0:
        return {
            "active_channels": [],
            "collinear_pairs": [],
            "constant_channels": constant,
            "eigenvalues": [],
            "max_abs_r_by_channel": {c: 0.0 for c in all_channels},
            "n_observations": n_obs,
            "orthogonality_ratio": 0.0,
            "participation_ratio_eff_rank": 0.0,
            "watch_pairs": [],
        }

    corr = [
        [1.0 if i == j else pearson_r(channel_scores[active[i]], channel_scores[active[j]]) for j in range(m)]
        for i in range(m)
    ]
    eigs = jacobi_eigenvalues(corr)
    sum_e = sum(eigs)
    sum_e2 = sum(e * e for e in eigs)
    pr = (sum_e * sum_e) / sum_e2 if sum_e2 > 1e-12 else 0.0

    max_abs_r: dict[str, float] = {c: 0.0 for c in all_channels}
    collinear_pairs: list[dict[str, Any]] = []
    watch_pairs: list[dict[str, Any]] = []
    for i in range(m):
        for j in range(i + 1, m):
            r_val = corr[i][j]
            ar = abs(r_val)
            ca, cb = active[i], active[j]
            if ar > max_abs_r[ca]:
                max_abs_r[ca] = ar
            if ar > max_abs_r[cb]:
                max_abs_r[cb] = ar
            pair_rec = {"a": ca, "b": cb, "r": round(r_val, 4), "abs_r": round(ar, 4)}
            if ar > collinear_r_threshold:
                collinear_pairs.append(pair_rec)
            if ar >= watch_r_threshold:
                watch_pairs.append(pair_rec)

    collinear_pairs.sort(key=lambda item: (-item["abs_r"], item["a"], item["b"]))
    watch_pairs.sort(key=lambda item: (-item["abs_r"], item["a"], item["b"]))
    return {
        "active_channels": active,
        "collinear_pairs": collinear_pairs,
        "constant_channels": constant,
        "eigenvalues": [round(e, 4) for e in eigs],
        "max_abs_r_by_channel": {c: round(v, 4) for c, v in sorted(max_abs_r.items())},
        "n_observations": n_obs,
        "orthogonality_ratio": round(pr / float(m), 4),
        "participation_ratio_eff_rank": round(pr, 4),
        "watch_pairs": watch_pairs,
    }


def classify_channel_lifecycle(
    *,
    sigma: float,
    kappa_w: float,
    max_abs_r: float,
    sigma_q4_max: float = DEFAULT_SIGMA_Q4_MAX,
    sigma_prune_min: float = DEFAULT_SIGMA_PRUNE_MIN,
    collinear_r_max: float = DEFAULT_COLLINEAR_R_MAX,
) -> tuple[str, str]:
    """Return (recommendation_code, rationale) from Corollary 8.1 jitter + Stage-2 collinearity."""
    if sigma > sigma_prune_min or max_abs_r > collinear_r_max:
        reasons = []
        if sigma > sigma_prune_min:
            reasons.append(f"sigma={sigma:.4f} > {sigma_prune_min:.2f}")
        if max_abs_r > collinear_r_max:
            reasons.append(f"|r|={max_abs_r:.4f} > {collinear_r_max:.2f}")
        return ACTION_PRUNE_NOISY_COLLINEAR, "prune from Tier-1 (" + "; ".join(reasons) + ")"
    if sigma <= 1e-12 and abs(kappa_w - 1.0) <= 1e-9:
        return ACTION_COMPILE_TIER0, "zero replicate jitter (sigma=0, kappa_w=1); compile to deterministic Tier-0"
    if sigma <= sigma_q4_max:
        return ACTION_RETAIN_Q4, f"within q=4 Nyquist bound (sigma={sigma:.4f} <= {sigma_q4_max:.3f})"
    q_star, _ = nyquist_optimal_q(sigma)
    return ACTION_CAP_Q3_OR_SPLIT, f"cap at q*={q_star} or split overloaded concept (sigma={sigma:.4f})"


def evaluate_nyquist_orthogonality_gate(
    replicates: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    channel_scores: Mapping[str, Sequence[float]] | None = None,
    q_levels: int = 4,
    sigma_q4_max: float = DEFAULT_SIGMA_Q4_MAX,
    sigma_prune_min: float = DEFAULT_SIGMA_PRUNE_MIN,
    collinear_r_max: float = DEFAULT_COLLINEAR_R_MAX,
) -> dict[str, Any]:
    """Run Corollary 8.1 Nyquist jitter + Stage-2 Jacobi PCA orthogonality gate across all channels.

    `replicates` maps channel_name -> {"run1": [...], "run2": [...]}.
    If `channel_scores` is omitted, `run1` vectors from `replicates` are used for Stage-2 PCA
    (requiring equal length across channels).
    """
    if not replicates:
        raise ValueError("replicates must contain at least one channel")

    if channel_scores is None:
        lengths = {len(v["run1"]) for v in replicates.values()}
        if len(lengths) == 1:
            score_matrix = {ch: list(v["run1"]) for ch, v in replicates.items()}
        else:
            score_matrix = {}
    else:
        score_matrix = {ch: list(vals) for ch, vals in channel_scores.items()}

    orth = (
        compute_orthogonality_summary(score_matrix, collinear_r_threshold=collinear_r_max)
        if score_matrix
        else {
            "active_channels": [],
            "collinear_pairs": [],
            "constant_channels": sorted(replicates.keys()),
            "eigenvalues": [],
            "max_abs_r_by_channel": {ch: 0.0 for ch in replicates},
            "n_observations": 0,
            "orthogonality_ratio": 0.0,
            "participation_ratio_eff_rank": 0.0,
            "watch_pairs": [],
        }
    )

    collinear_partners: dict[str, list[str]] = {ch: [] for ch in replicates}
    for pair in orth["collinear_pairs"]:
        if pair["a"] in collinear_partners:
            collinear_partners[pair["a"]].append(pair["b"])
        if pair["b"] in collinear_partners:
            collinear_partners[pair["b"]].append(pair["a"])

    all_r1: list[float] = []
    all_r2: list[float] = []
    per_channel: dict[str, dict[str, Any]] = {}
    counts: dict[str, int] = {
        ACTION_COMPILE_TIER0: 0,
        ACTION_RETAIN_Q4: 0,
        ACTION_CAP_Q3_OR_SPLIT: 0,
        ACTION_PRUNE_NOISY_COLLINEAR: 0,
    }

    for ch in sorted(replicates.keys()):
        pair = replicates[ch]
        r1 = [float(x) for x in pair["run1"]]
        r2 = [float(x) for x in pair["run2"]]
        if len(r1) != len(r2) or not r1:
            raise ValueError(f"channel {ch!r}: run1 and run2 must be non-empty equal-length sequences")
        all_r1.extend(r1)
        all_r2.extend(r2)
        sig = rms_jitter_sigma(r1, r2, q_levels=q_levels)
        kw = quadratic_weighted_kappa(r1, r2, q_levels=q_levels)
        q_star, q_ceil = nyquist_optimal_q(sig)
        max_r = float(orth["max_abs_r_by_channel"].get(ch, 0.0))
        rec, rationale = classify_channel_lifecycle(
            sigma=sig,
            kappa_w=kw,
            max_abs_r=max_r,
            sigma_q4_max=sigma_q4_max,
            sigma_prune_min=sigma_prune_min,
            collinear_r_max=collinear_r_max,
        )
        counts[rec] += 1
        per_channel[ch] = {
            "collinear_partners": sorted(collinear_partners[ch]),
            "kappa_w": round(kw, 4),
            "max_abs_r": round(max_r, 4),
            "n_replicates": len(r1),
            "q_nyquist_ceiling": q_ceil,
            "q_optimal": q_star,
            "rationale": rationale,
            "recommendation": rec,
            "sigma_norm": round(sig, 4),
        }

    overall_sigma = rms_jitter_sigma(all_r1, all_r2, q_levels=q_levels)
    overall_q_star, overall_q_ceil = nyquist_optimal_q(overall_sigma)
    doc: dict[str, Any] = {
        "channels": per_channel,
        "format": FORMAT,
        "lifecycle_counts": counts,
        "orthogonality": orth,
        "overall": {
            "channel_count": len(per_channel),
            "q_levels": q_levels,
            "q_nyquist_ceiling": overall_q_ceil,
            "q_optimal": overall_q_star,
            "sigma_norm": round(overall_sigma, 4),
        },
        "thresholds": {
            "collinear_r_max": collinear_r_max,
            "sigma_prune_min": sigma_prune_min,
            "sigma_q4_max": sigma_q4_max,
        },
    }
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    doc["content_sha256"] = hashlib.sha256(canonical).hexdigest()
    return doc
