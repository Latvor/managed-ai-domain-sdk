"""Pure stdlib metric-studio/1 view-model generator.

Folds SHA-256-pinned `metric-discovery/1`, `metric-discovery-report/1`,
`live-capture-qualification/1`, `profiling-promotion-gate/1` receipt, and an
optional `design-metric-registry/1` federation file into one deterministic
`metric-studio/1` JSON document (`release`, `metrics[]`, `cards[]`, `lab`).

Pure: no wall clock, network, browser, or database. Two runs over the same
pinned inputs are byte-equal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

FORMAT = "metric-studio/1"
MANIFEST_FORMAT = "metric-studio-inputs/1"
DISCOVERY_FORMAT = "metric-discovery/1"
DISCOVERY_REPORT_FORMAT = "metric-discovery-report/1"
QUALIFICATION_FORMAT = "live-capture-qualification/1"
RECEIPT_FORMAT = "profiling-promotion-gate/1"
REGISTRY_FORMAT = "design-metric-registry/1"
REPLICATES_FORMAT = "transducer-replicates/1"

from ..sensor_discovery.nyquist_gate import (
    ACTION_COMPILE_TIER0,
    ACTION_PRUNE_NOISY_COLLINEAR,
    evaluate_nyquist_orthogonality_gate,
)

METRIC_ORDER: tuple[str, ...] = ("ACCS", "MCR", "TTS", "VCHS", "PLVP")
STAGES: tuple[str, ...] = ("S0", "S1", "S2", "S3", "S4", "S5")
CARD_STATES: tuple[str, ...] = ("open", "predicted", "verified", "no effect", "reopened")
WHAT_IF_TOLERANCE = 1e-4
CRLF, LF = b"\r\n", b"\n"

# Default jitter noise floors when jitter retests are absent.
DEFAULT_NOISE_FLOORS: dict[str, float] = {
    "ACCS": 0.01,
    "MCR": 0.11447,
    "TTS": 0.2779,
    "VCHS": 0.00997,
    "PLVP": 1e-4,
}

# TTS analytical model constants matching ui-trace/design.py POLICY.
TTS_MODEL: dict[str, float] = {
    "orient_ms": 450.0,
    "verify_ms": 250.0,
    "popout_ms_per_item": 5.0,
    "outline_ms_per_item": 20.0,
    "serial_ms_per_item": 45.0,
    "reading_ms_per_word": 240.0,
    "diff_read_share": 0.5,
    "diff_lines_per_second": 3.0,
    "layer_inference_ms": 1200.0,
    "min_speedup": 5.0,
}

METRIC_META: dict[str, dict[str, str]] = {
    "ACCS": {"unit": "ratio", "counter_label": "coherence"},
    "MCR": {"unit": "ratio", "counter_label": "median"},
    "TTS": {"unit": "ms", "counter_label": "speedup"},
    "VCHS": {"unit": "ratio", "counter_label": "weakest part"},
    "PLVP": {"unit": "ratio", "counter_label": "weakest factor"},
}

REGISTRY_ALIAS_MAP: dict[str, str] = {
    "movement-vs-clutter": "MCR",
    "movement-clutter-ratio": "MCR",
    "transition-continuity": "ACCS",
    "smell-spotting-clarity": "TTS",
}

DIRECTION_NORM: dict[str, str] = {
    "higher": "higher",
    "at-least": "higher",
    "lower": "lower",
    "at-most": "lower",
}


class StudioError(ValueError):
    """Invalid input document or broken SHA-256 pin."""


def sha256_lf(data: bytes) -> str:
    """SHA-256 over bytes with CRLF folded to LF for cross-platform pin stability."""
    return hashlib.sha256(data.replace(CRLF, LF)).hexdigest()


def load_pinned_json(path: Path, expected_sha256: str | None, label: str) -> tuple[dict[str, Any], str]:
    """Read a JSON file, verify its SHA-256 pin when supplied, and return (doc, digest)."""
    try:
        raw = path.read_bytes()
    except OSError as err:
        raise StudioError(f"{label}: unreadable file {path}: {err}") from err
    digest = sha256_lf(raw)
    if expected_sha256 is not None and digest != expected_sha256:
        raise StudioError(f"{label}: sha256 mismatch (got {digest}, expected {expected_sha256})")
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise StudioError(f"{label}: invalid JSON: {err}") from err
    if not isinstance(doc, dict):
        raise StudioError(f"{label}: expected JSON object")
    return doc, digest


def _check_format(doc: dict[str, Any], expected: str, label: str) -> None:
    if doc.get("format") != expected:
        raise StudioError(f"{label}: expected format {expected!r}, got {doc.get('format')!r}")


def _extract_primary_route(qualifications: list[dict[str, Any]]) -> dict[str, Any]:
    if not qualifications:
        raise StudioError("at least one live-capture-qualification/1 file is required")
    routes = qualifications[-1].get("routes")
    if not isinstance(routes, list) or not routes:
        raise StudioError("qualification lacks routes[]")
    return routes[0]


def _counter_metric(name: str, check: dict[str, Any]) -> dict[str, Any]:
    label = METRIC_META[name]["counter_label"]
    if name == "ACCS":
        val = check.get("coherence")
        if val is None:
            transitions = check.get("transitions") or []
            vals = [t.get("coherence") for t in transitions if isinstance(t, dict) and t.get("coherence") is not None]
            val = sum(vals) / len(vals) if vals else None
        return {"label": label, "value": None if val is None else round(float(val), 4)}
    if name == "MCR":
        val = check.get("median")
        return {"label": label, "value": None if val is None else round(float(val), 4)}
    if name == "TTS":
        val = check.get("min_speedup")
        return {"label": label, "value": None if val is None else round(float(val), 4)}
    if name == "VCHS":
        parts = check.get("parts") or {}
        numeric = [(k, float(v)) for k, v in parts.items() if isinstance(v, (int, float))]
        if not numeric:
            return {"label": label, "part": None, "value": None}
        part_name, part_val = min(numeric, key=lambda kv: (kv[1], kv[0]))
        return {"label": label, "part": part_name, "value": round(part_val, 4)}
    factors = [(k, float(check[k])) for k in ("scenes", "motion", "inbetween") if isinstance(check.get(k), (int, float))]
    if not factors:
        return {"label": label, "part": None, "value": None}
    fac_name, fac_val = min(factors, key=lambda kv: (kv[1], kv[0]))
    return {"label": label, "part": fac_name, "value": round(fac_val, 4)}


def _passes_threshold(value: float | None, limit: float, direction: str) -> bool:
    if value is None:
        return False
    return value >= limit if direction == "higher" else value <= limit


def _build_ladder(metric: str, report_row: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    """Build explicit S0..S5 ladder cells with shape-distinct glyphs and next unmet distance."""
    if metric == "PLVP" and report_row.get("fast_path"):
        return {
            "locked": True,
            "lock_label": "definitional gate",
            "cells": {
                "S0": {"state": "pass", "glyph": "circle"},
                "S1": {"state": "pass", "glyph": "circle"},
                "S2": {"state": "pass", "glyph": "circle"},
                "S3": {"state": "n/a", "glyph": "dash"},
                "S4": {"state": "n/a", "glyph": "dash"},
                "S5": {"state": "pass", "glyph": "circle"},
            },
            "next_unmet": None,
        }

    stage = report_row["stage"]
    stage_idx = STAGES.index(stage)
    criteria = report_row.get("criteria", {})
    cells: dict[str, dict[str, str]] = {}
    next_unmet: dict[str, Any] | None = None

    for idx, st in enumerate(STAGES):
        if st == "S5":
            passed = stage == "S5"
            state = "pass" if passed else "blocked"
        else:
            st_crit = criteria.get(st, {})
            if st_crit and all(c.get("pass") for c in st_crit.values()):
                state = "pass" if idx <= stage_idx else "blocked"
            elif idx == stage_idx + 1:
                state = "fail"
                if next_unmet is None:
                    next_unmet = _describe_unmet(st, st_crit, policy)
            else:
                state = "blocked"
        glyph = {"pass": "circle", "fail": "x", "blocked": "triangle", "n/a": "dash"}[state]
        cells[st] = {"state": state, "glyph": glyph}

    return {"locked": False, "lock_label": None, "cells": cells, "next_unmet": next_unmet}


def _describe_unmet(stage: str, stage_criteria: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    for crit_name, detail in sorted(stage_criteria.items()):
        if not detail.get("pass"):
            obs = detail.get("observed")
            lim = detail.get("limit")
            if stage == "S3" and crit_name in ("human", "participants"):
                have = 0 if obs is None else int(obs)
                need = int(lim if lim is not None else policy.get("min_participants", 8))
                label = f"S3: {have} of {need} participants"
            elif stage == "S4":
                need = int(lim if lim is not None else policy.get("advisory_releases", 2))
                holds = int(detail.get("false_holds", 0))
                label = f"S4: {holds} false holds in last {need} releases"
            else:
                label = f"{stage}: {crit_name} ({obs} vs {lim})"
            return {"stage": stage, "criterion": crit_name, "observed": obs, "limit": lim, "distance_label": label}
    return {"stage": stage, "criterion": "unknown", "observed": None, "limit": None, "distance_label": f"{stage}: unmet"}


def _verify_receipt(receipt: dict[str, Any]) -> None:
    _check_format(receipt, RECEIPT_FORMAT, "receipt")
    digest = receipt.get("receipt_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise StudioError("receipt lacks valid 64-hex receipt_sha256")
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    expected = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    if digest != expected:
        raise StudioError(f"receipt_sha256 mismatch: expected {expected}, got {digest}")
    disc = receipt.get("discovery")
    if disc is not None and (not isinstance(disc, dict) or (disc.get("modes") is not None and not isinstance(disc.get("modes"), dict))):
        raise StudioError("receipt.discovery must carry a modes mapping")


def _mode_consistency(
    metric: str,
    discovery_mode: str,
    qual_check: dict[str, Any],
    receipt: dict[str, Any],
) -> tuple[dict[str, str], bool, str | None]:
    qual_mode = str(qual_check.get("mode", "candidate"))
    disc_block = receipt.get("discovery")
    receipt_modes = disc_block.get("modes") if isinstance(disc_block, dict) and isinstance(disc_block.get("modes"), dict) else {}
    receipt_mode = str(receipt_modes.get(metric, discovery_mode))
    mode_map = {"discovery": discovery_mode, "qualification": qual_mode, "receipt": receipt_mode}
    # Legacy "candidate" in qualification agrees with "shadow"/"advisory" but drifts when discovery promotes to "gate".
    qual_equivalent = discovery_mode if qual_mode == "candidate" and discovery_mode in ("shadow", "advisory") else qual_mode
    qual_drift = qual_equivalent != discovery_mode
    receipt_drift = receipt_mode != discovery_mode
    drift = qual_drift or receipt_drift
    if drift:
        parts = [f"discovery={discovery_mode}"]
        if qual_drift:
            parts.append(f"qualification={qual_mode}")
        if receipt_drift:
            parts.append(f"receipt={receipt_mode}")
        chip: str | None = "mode drift: " + ", ".join(parts)
    else:
        chip = None
    return mode_map, drift, chip


def _provenance_summary(metric: str, discovery: dict[str, Any], report_row: dict[str, Any]) -> tuple[str, str | None, float | None]:
    obs_classes = sorted({
        row.get("provenance_class", "product-capture")
        for row in discovery.get("observations", [])
        if row.get("vector", {}).get(metric) is not None
    })
    if obs_classes == ["reference-model"]:
        return "reference-model", "model only", None
    projected = report_row.get("authentic_percentile")
    primary_class = "live-landing" if "live-landing" in obs_classes else (obs_classes[0] if obs_classes else "product-capture")
    return primary_class, None, projected


def _re_solve_what_if(route: dict[str, Any]) -> dict[str, Any]:
    """Re-solve TTS, VCHS, and PLVP from raw captured components and check max error <= 1e-4."""
    checks = route.get("checks", {})
    results: dict[str, dict[str, Any]] = {}
    errors: list[float] = []

    # 1. TTS re-solve from smells[]
    tts_check = checks.get("TTS", {})
    smells = tts_check.get("smells") or []
    if smells and tts_check.get("value") is not None:
        solved_ms = []
        solved_speedups = []
        for s in smells:
            kind = s.get("class", "outline")
            distractors = float(s.get("distractors", 0))
            words = float(s.get("words", 0))
            slope = TTS_MODEL[f"{kind}_ms_per_item"] if f"{kind}_ms_per_item" in TTS_MODEL else TTS_MODEL["outline_ms_per_item"]
            reading = words * TTS_MODEL["reading_ms_per_word"] if kind == "serial" else 0.0
            vis = TTS_MODEL["orient_ms"] + slope * distractors + TTS_MODEL["verify_ms"] + reading
            diff_ms = s.get("tts_diff_ms")
            if diff_ms is None:
                diff_lines = float(s.get("diff_lines", 3))
                diff_ms = (
                    TTS_MODEL["orient_ms"]
                    + TTS_MODEL["layer_inference_ms"]
                    + 1000.0 * diff_lines * TTS_MODEL["diff_read_share"] / TTS_MODEL["diff_lines_per_second"]
                )
            solved_ms.append(vis)
            solved_speedups.append(float(diff_ms) / vis)
        live_ms = float(tts_check["value"])
        live_sp = float(tts_check.get("min_speedup", 0.0))
        err_ms = abs(max(solved_ms) - live_ms)
        err_sp = abs(min(solved_speedups) - live_sp)
        errors.extend([err_ms, err_sp])
        results["TTS"] = {
            "live_ms": live_ms,
            "solved_ms": round(max(solved_ms), 6),
            "error_ms": err_ms,
            "live_speedup": live_sp,
            "solved_speedup": round(min(solved_speedups), 6),
            "error_speedup": err_sp,
        }

    # 2. VCHS re-solve from parts
    vchs_check = checks.get("VCHS", {})
    parts = vchs_check.get("parts") or {}
    part_vals = [float(v) for v in parts.values() if isinstance(v, (int, float))]
    if part_vals and vchs_check.get("value") is not None:
        solved_vchs = sum(part_vals) / len(part_vals)
        live_vchs = float(vchs_check["value"])
        err_vchs = abs(solved_vchs - live_vchs)
        errors.append(err_vchs)
        results["VCHS"] = {"live": live_vchs, "solved": round(solved_vchs, 6), "error": err_vchs}

    # 3. PLVP re-solve from scenes * motion * inbetween
    plvp_check = checks.get("PLVP", {})
    if all(isinstance(plvp_check.get(k), (int, float)) for k in ("scenes", "motion", "inbetween")) and plvp_check.get("value") is not None:
        solved_plvp = float(plvp_check["scenes"]) * float(plvp_check["motion"]) * float(plvp_check["inbetween"])
        live_plvp = float(plvp_check["value"])
        err_plvp = abs(solved_plvp - live_plvp)
        errors.append(err_plvp)
        results["PLVP"] = {"live": live_plvp, "solved": round(solved_plvp, 6), "error": err_plvp}

    max_err = max(errors) if errors else 0.0
    return {
        "max_abs_error": max_err,
        "tolerance": WHAT_IF_TOLERANCE,
        "reproduced": max_err <= WHAT_IF_TOLERANCE,
        "metrics": results,
    }


def _jitter_noise_floors(discovery: dict[str, Any], discovery_report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    policy = discovery_report.get("policy", {})
    sd_mult = float(policy.get("noise_sd_multiple", 3.0))
    rel_floor = float(policy.get("noise_relative_floor", 0.01))
    obs_by_bundle = {row["bundle"]: row["vector"] for row in discovery.get("observations", [])}
    out: dict[str, dict[str, Any]] = {}
    for metric in METRIC_ORDER:
        row = discovery_report["metrics"].get(metric, {})
        jitter_crit = row.get("criteria", {}).get("S2", {}).get("jitter", {})
        sd = jitter_crit.get("observed")
        bases = [abs(vec[metric]) for vec in obs_by_bundle.values() if vec.get(metric) is not None]
        base_ref = bases[0] if bases else 1.0
        if isinstance(sd, (int, float)):
            floor = sd_mult * float(sd) + rel_floor * base_ref
        else:
            floor = DEFAULT_NOISE_FLOORS[metric]
        out[metric] = {
            "sd": sd,
            "noise_floor": round(float(floor), 6),
            "default_floor": DEFAULT_NOISE_FLOORS[metric],
        }
    return out


def verify_card_recapture(
    card: dict[str, Any],
    before_value: float,
    after_value: float,
    noise_floor: float,
    direction: str = "higher",
) -> dict[str, Any]:
    """Close a fix card against a re-capture; sub-noise moves close as 'no effect', never 'verified'."""
    delta = after_value - before_value
    abs_delta = abs(delta)
    if abs_delta <= noise_floor:
        new_state = "no effect"
    else:
        improved = delta > 0 if direction == "higher" else delta < 0
        new_state = "verified" if improved else "reopened"
    return {
        **card,
        "state": new_state,
        "verification": {
            "before": before_value,
            "after": after_value,
            "delta": round(delta, 6),
            "abs_delta": round(abs_delta, 6),
            "noise_floor": noise_floor,
            "above_noise_floor": abs_delta > noise_floor,
        },
    }


def _alias_collision_cards(
    registry: dict[str, Any] | None,
    discovery: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Detect alias collisions from a federated design-metric-registry/1 without merging series."""
    if registry is None:
        return [], []
    _check_format(registry, REGISTRY_FORMAT, "registry")
    hypotheses = discovery.get("hypotheses", {})
    cards: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    for entry in registry.get("metrics", []):
        reg_id = entry.get("metric_id", "")
        measure = entry.get("measure", "")
        mapped = REGISTRY_ALIAS_MAP.get(reg_id) or REGISTRY_ALIAS_MAP.get(measure)
        entries.append({"metric_id": reg_id, "measure": measure, "mapped_to": mapped,
                        "direction": entry.get("direction"), "threshold": entry.get("threshold")})
        if mapped and mapped in hypotheses:
            hyp = hypotheses[mapped]
            reg_dir = DIRECTION_NORM.get(str(entry.get("direction", "")), "")
            hyp_dir = DIRECTION_NORM.get(str(hyp.get("direction", "higher")), "higher")
            reg_thr = entry.get("threshold")
            hyp_thr = hyp.get("threshold")
            if reg_dir != hyp_dir or (isinstance(reg_thr, (int, float)) and isinstance(hyp_thr, (int, float)) and reg_thr != hyp_thr):
                cards.append({
                    "id": f"alias-{reg_id}-vs-{mapped}",
                    "metric": mapped,
                    "flag": "alias_collision",
                    "element_ids": [reg_id, mapped],
                    "scene": None,
                    "feasibility": "policy_infeasible",
                    "lane": "for metric owners",
                    "owner": "metric-registry-owner",
                    "predicted": {
                        "from": reg_thr,
                        "to": hyp_thr,
                        "delta": 0.0,
                        "detail": f"{reg_id} ({entry.get('direction')} {reg_thr}) collides with {mapped} ({hyp.get('direction')} {hyp_thr}); series kept separate",
                    },
                    "state": "open",
                    "gate_impact": "alias_collision",
                })
    return cards, entries


def _build_fix_cards(
    route: dict[str, Any],
    metrics_rows: list[dict[str, Any]],
    what_if: dict[str, Any],
    alias_cards: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build ranked fix cards gated on what-if model reproduction within 1e-4."""
    cards: list[dict[str, Any]] = list(alias_cards)
    if not what_if["reproduced"]:
        return cards

    checks = route.get("checks", {})
    by_id = {m["id"]: m for m in metrics_rows}

    # 1. PLVP hold card
    plvp = by_id.get("PLVP")
    if plvp and plvp["verdict_state"] == "hold":
        refs = [r for vals in plvp["flags"].values() for r in (vals if isinstance(vals, list) else [str(vals)])]
        cards.append({
            "id": "fix-PLVP-motion-parity",
            "metric": "PLVP",
            "flag": "+".join(sorted(plvp["flags"])) or "parity_drift",
            "element_ids": sorted(set(refs)),
            "scene": None,
            "feasibility": "design_fixable",
            "lane": "designers",
            "owner": "surface-player",
            "predicted": {"from": plvp["value"], "to": 1.0, "delta": round(1.0 - float(plvp["value"]), 4)},
            "state": "predicted",
            "gate_impact": "hold",
        })

    # 2. guided_tour hold card
    tour = checks.get("guided_tour", {})
    if tour.get("status") == "hold":
        tflags = tour.get("flags") or {}
        refs = [r for vals in tflags.values() for r in (vals if isinstance(vals, list) else [str(vals)])]
        cards.append({
            "id": "fix-guided_tour-exit",
            "metric": "guided_tour",
            "flag": "+".join(sorted(tflags)) or "tour_fault",
            "element_ids": sorted(set(refs)),
            "scene": None,
            "feasibility": "design_fixable",
            "lane": "designers",
            "owner": "surface-player",
            "predicted": {"from": float(tour.get("value") or 0.0), "to": 1.0, "delta": round(1.0 - float(tour.get("value") or 0.0), 4)},
            "state": "predicted",
            "gate_impact": "hold",
        })

    # 3. MCR / VCHS would_hold cards
    for name in ("VCHS", "MCR"):
        row = by_id.get(name)
        if row and row["verdict_state"] == "would_hold" and row["value"] is not None:
            refs = [r for vals in row["flags"].values() for r in (vals if isinstance(vals, list) else [str(vals)])]
            target = float(row["threshold_default"])
            cards.append({
                "id": f"fix-{name}-threshold",
                "metric": name,
                "flag": "+".join(sorted(row["flags"])) or "below_threshold",
                "element_ids": sorted(set(refs))[:16],
                "scene": None,
                "feasibility": "design_fixable",
                "lane": "designers",
                "owner": "surface-designer",
                "predicted": {"from": row["value"], "to": target, "delta": round(target - float(row["value"]), 4)},
                "state": "predicted",
                "gate_impact": "would_hold",
            })

    # 4. TTS flag_disagrees (separate design-fixable preattentive vs policy-infeasible speedup)
    tts = by_id.get("TTS")
    if tts and tts["verdict_state"] == "flag_disagrees":
        tflags = tts["flags"]
        if "smell_not_preattentive" in tflags:
            smells = checks.get("TTS", {}).get("smells") or []
            distractors = float(smells[0].get("distractors", 37)) if smells else 37.0
            popout_ms = TTS_MODEL["orient_ms"] + TTS_MODEL["popout_ms_per_item"] * distractors + TTS_MODEL["verify_ms"]
            cards.append({
                "id": "fix-TTS-preattentive",
                "metric": "TTS",
                "flag": "smell_not_preattentive",
                "element_ids": sorted(tflags["smell_not_preattentive"]),
                "scene": smells[0].get("scene") if smells else None,
                "feasibility": "design_fixable",
                "lane": "designers",
                "owner": "surface-designer",
                "predicted": {"from": tts["value"], "to": popout_ms, "delta": round(popout_ms - float(tts["value"]), 4)},
                "state": "predicted",
                "gate_impact": "flag_disagrees",
            })
        if "weak_visual_advantage" in tflags:
            smells = checks.get("TTS", {}).get("smells") or []
            diff_ms = float(smells[0].get("tts_diff_ms", 2150.0)) if smells else 2150.0
            max_possible_speedup = diff_ms / (TTS_MODEL["orient_ms"] + TTS_MODEL["verify_ms"])
            infeasible = max_possible_speedup < TTS_MODEL["min_speedup"]
            cards.append({
                "id": "fix-TTS-speedup",
                "metric": "TTS",
                "flag": "weak_visual_advantage",
                "element_ids": sorted(tflags["weak_visual_advantage"]),
                "scene": smells[0].get("scene") if smells else None,
                "feasibility": "policy_infeasible" if infeasible else "design_fixable",
                "lane": "for metric owners" if infeasible else "designers",
                "owner": "tts-metric-owner" if infeasible else "surface-designer",
                "predicted": {
                    "from": checks.get("TTS", {}).get("min_speedup"),
                    "to": round(max_possible_speedup, 4),
                    "delta": round(max_possible_speedup - float(checks.get("TTS", {}).get("min_speedup") or 0.0), 4),
                },
                "state": "predicted",
                "gate_impact": "flag_disagrees",
            })

    rank_order = {"hold": 0, "would_hold": 1, "flag_disagrees": 2, "alias_collision": 3}
    cards.sort(key=lambda c: (rank_order.get(c["gate_impact"], 9), -abs(float(c["predicted"]["delta"])), c["metric"], c["flag"], c["id"]))
    return cards


def _nyquist_lifecycle_cards(nyquist_gate_doc: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Emit metric-owner lifecycle cards from Corollary 8.1 Nyquist jitter + Stage-2 orthogonality."""
    if nyquist_gate_doc is None:
        return []
    cards: list[dict[str, Any]] = []
    for ch, info in sorted(nyquist_gate_doc.get("channels", {}).items()):
        rec = info.get("recommendation")
        if rec == ACTION_PRUNE_NOISY_COLLINEAR:
            cards.append({
                "id": f"nyquist-prune-{ch}",
                "metric": ch,
                "flag": ACTION_PRUNE_NOISY_COLLINEAR,
                "element_ids": sorted([ch, *info.get("collinear_partners", [])]),
                "scene": None,
                "feasibility": "policy_infeasible",
                "lane": "for metric owners",
                "owner": "sensor-lifecycle-owner",
                "predicted": {
                    "from": info.get("sigma_norm"),
                    "to": 0.125,
                    "delta": round(0.125 - float(info.get("sigma_norm") or 0.0), 4),
                    "detail": info.get("rationale", ""),
                },
                "state": "open",
                "gate_impact": "nyquist_lifecycle",
            })
        elif rec == ACTION_COMPILE_TIER0:
            cards.append({
                "id": f"nyquist-compile-{ch}",
                "metric": ch,
                "flag": ACTION_COMPILE_TIER0,
                "element_ids": [ch],
                "scene": None,
                "feasibility": "design_fixable",
                "lane": "for metric owners",
                "owner": "sensor-lifecycle-owner",
                "predicted": {
                    "from": 1.0,
                    "to": 0.0,
                    "delta": -1.0,
                    "detail": info.get("rationale", ""),
                },
                "state": "open",
                "gate_impact": "nyquist_lifecycle",
            })
    return cards


def _build_lab(
    discovery: dict[str, Any],
    discovery_report: dict[str, Any],
    jitter: dict[str, dict[str, Any]],
    *,
    nyquist_gate_doc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the secondary discovery_lab tab data (never shown on first screen)."""
    obs_by_bundle = {row["bundle"]: row for row in discovery.get("observations", [])}
    interventions = []
    for row in discovery.get("interventions", []):
        base_vec = obs_by_bundle.get(row["base"], {}).get("vector", {})
        deltas = {
            m: (None if base_vec.get(m) is None or row["vector"].get(m) is None else round(row["vector"][m] - base_vec[m], 6))
            for m in METRIC_ORDER
        }
        interventions.append({"factor": row["factor"], "bundle": row["bundle"], "base": row["base"], "deltas": deltas})

    # Upper-triangle 5x5 redundancy grid grouped by provenance class
    by_prov: dict[str, list[dict[str, Any]]] = {}
    for row in discovery.get("observations", []):
        pclass = row.get("provenance_class", "product-capture")
        by_prov.setdefault(pclass, []).append(row["vector"])
    redundancy: dict[str, dict[str, float | None]] = {}
    for pclass, vectors in sorted(by_prov.items()):
        grid: dict[str, float | None] = {}
        for i, m1 in enumerate(METRIC_ORDER):
            for m2 in METRIC_ORDER[i + 1:]:
                pairs = [(v[m1], v[m2]) for v in vectors if v.get(m1) is not None and v.get(m2) is not None]
                grid[f"{m1}:{m2}"] = _pearson(pairs) if len(pairs) >= 3 else None
        redundancy[pclass] = grid

    cohort_plan = {
        "metrics": ["ACCS", "MCR", "TTS", "VCHS"],
        "surfaces": ["Information", "Task"],
        "participants_per_surface": 8,
        "total_sessions": 16,
        "separate_sessions": 64,
        "speedup_factor": 4.0,
    }
    lab: dict[str, Any] = {
        "interventions": interventions,
        "redundancy": redundancy,
        "jitter": jitter,
        "cohort_plan": cohort_plan,
    }
    if nyquist_gate_doc is not None:
        lab["nyquist_orthogonality_gate"] = nyquist_gate_doc
    return lab


def _pearson(pairs: list[tuple[float, float]]) -> float | None:
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxy = sum((x - mx) * (y - my) for x, y in pairs)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    return round(sxy / math.sqrt(sxx * syy), 6)


def build_studio(
    discovery: dict[str, Any],
    discovery_report: dict[str, Any],
    qualifications: list[dict[str, Any]],
    receipt: dict[str, Any],
    *,
    pins: dict[str, Any],
    registry: dict[str, Any] | None = None,
    release_id: str | None = None,
    transducer_replicates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure fold into one deterministic `metric-studio/1` view model."""
    _check_format(discovery, DISCOVERY_FORMAT, "discovery")
    _check_format(discovery_report, DISCOVERY_REPORT_FORMAT, "discovery_report")
    _verify_receipt(receipt)
    for idx, q in enumerate(qualifications):
        _check_format(q, QUALIFICATION_FORMAT, f"qualifications[{idx}]")

    route = _extract_primary_route(qualifications)
    checks = route["checks"]
    policy = discovery_report.get("policy", {})
    hypotheses = discovery.get("hypotheses", {})
    jitter = _jitter_noise_floors(discovery, discovery_report)
    what_if = _re_solve_what_if(route)

    metrics_rows: list[dict[str, Any]] = []
    holds: list[dict[str, Any]] = []
    would_holds: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    drift_count = 0

    for name in METRIC_ORDER:
        rep_row = discovery_report["metrics"][name]
        hyp = hypotheses.get(name, {})
        qcheck = checks.get(name, {})
        value = qcheck.get("value")
        flags = qcheck.get("flags") or {}
        direction = rep_row["direction"]
        default_thr = float(rep_row["default_threshold"])
        disc_mode = rep_row["mode"]
        mode_map, drift, drift_chip = _mode_consistency(name, disc_mode, qcheck, receipt)
        if drift:
            drift_count += 1
        prov_class, prov_badge, projected_thr = _provenance_summary(name, discovery, rep_row)
        clears_default = _passes_threshold(value, default_thr, direction)

        if value is None:
            vstate = "unmeasured"
        elif disc_mode == "gate" and (not clears_default or bool(flags) or qcheck.get("status") == "hold"):
            vstate = "hold"
            holds.append({"metric": name, "value": round(float(value), 4), "flags": sorted(flags), "mode": disc_mode})
        elif not clears_default:
            vstate = "would_hold"
            would_holds.append({
                "metric": name,
                "value": round(float(value), 4),
                "threshold_default": default_thr,
                "threshold_projected": projected_thr,
                "flags": sorted(flags),
            })
        elif flags:
            vstate = "flag_disagrees"
            flag_count = sum(len(v) if isinstance(v, list) else 1 for v in flags.values())
            disagreements.append({"metric": name, "value": round(float(value), 4), "flag_count": flag_count, "flags": sorted(flags)})
        else:
            vstate = "pass"

        series = [
            {
                "bundle": row["bundle"],
                "provenance_class": row.get("provenance_class", "product-capture"),
                "release": row["release"],
                "value": row["vector"].get(name),
            }
            for row in discovery.get("observations", [])
            if row.get("vector", {}).get(name) is not None
        ]
        prev_val = series[-1]["value"] if series else None
        delta = None if value is None or prev_val is None else round(float(value) - float(prev_val), 4)
        demoted = bool(rep_row.get("demoted", False))
        demotion_banner = {
            "active": demoted,
            "releases_remaining": int(policy.get("advisory_releases", 2)) if demoted else 0,
        }

        metrics_rows.append({
            "construct": hyp.get("construct", ""),
            "counter": _counter_metric(name, qcheck),
            "delta": delta,
            "demoted": demoted,
            "demotion_banner": demotion_banner,
            "direction": direction,
            "flags": flags,
            "id": name,
            "ladder": _build_ladder(name, rep_row, policy),
            "mode": disc_mode,
            "mode_by_consumer": mode_map,
            "mode_drift": drift,
            "mode_drift_chip": drift_chip,
            "provenance_badge": prov_badge,
            "provenance_class": prov_class,
            "registry": "discovery",
            "series": series,
            "stage": rep_row["stage"],
            "threshold_default": default_thr,
            "threshold_projected": projected_thr,
            "unit": METRIC_META[name]["unit"],
            "value": None if value is None else round(float(value), 4),
            "verdict_state": vstate,
        })

    # Include structural live-capture gates (frontier_goals, guided_tour) in holds when held
    for structural in ("frontier_goals", "guided_tour"):
        sc = checks.get(structural, {})
        if sc.get("status") == "hold":
            holds.append({
                "metric": structural,
                "value": sc.get("value"),
                "flags": sorted((sc.get("flags") or {}).keys()),
                "mode": sc.get("mode", "gate"),
            })

    verdict = "HOLD" if holds else "PROMOTE"
    hero_line = f"{verdict} - {len(holds)} gates" if holds else "PROMOTE - 0 gates"
    alias_cards, federated_entries = _alias_collision_cards(registry, discovery)
    nyquist_gate_doc: dict[str, Any] | None = None
    if transducer_replicates is not None:
        _check_format(transducer_replicates, REPLICATES_FORMAT, "transducer_replicates")
        nyquist_gate_doc = evaluate_nyquist_orthogonality_gate(
            transducer_replicates["replicates"],
            channel_scores=transducer_replicates.get("channel_scores"),
            q_levels=int(transducer_replicates.get("q_levels", 4)),
        )
    nyquist_cards = _nyquist_lifecycle_cards(nyquist_gate_doc)
    cards = _build_fix_cards(route, metrics_rows, what_if, alias_cards + nyquist_cards)

    doc: dict[str, Any] = {
        "cards": cards,
        "federation": {"entries": federated_entries, "alias_card_count": len(alias_cards)},
        "format": FORMAT,
        "inputs": pins,
        "lab": _build_lab(discovery, discovery_report, jitter, nyquist_gate_doc=nyquist_gate_doc),
        "metrics": metrics_rows,
        "release": {
            "disagreements": disagreements,
            "hero_line": hero_line,
            "holds": holds,
            "id": release_id or qualifications[-1].get("suite", {}).get("id", "unknown"),
            "mode_drift_count": drift_count,
            "verdict": verdict,
            "would_holds": would_holds,
        },
        "what_if": what_if,
    }
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    doc["sha256"] = hashlib.sha256(canonical).hexdigest()
    return doc


def build_from_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load a `metric-studio-inputs/1` manifest, verify every SHA-256 pin, and generate `metric-studio/1`."""
    manifest, m_sha = load_pinned_json(manifest_path, None, "manifest")
    _check_format(manifest, MANIFEST_FORMAT, "manifest")
    base = manifest_path.resolve().parent

    def load_ref(ref_obj: dict[str, Any], label: str) -> tuple[dict[str, Any], dict[str, str]]:
        if not isinstance(ref_obj, dict) or "path" not in ref_obj or "sha256" not in ref_obj:
            raise StudioError(f"{label}: expected {{path, sha256}}")
        path = (base / ref_obj["path"]).resolve()
        doc, dig = load_pinned_json(path, ref_obj["sha256"], label)
        return doc, {"path": ref_obj["path"], "sha256": dig}

    disc, disc_pin = load_ref(manifest["discovery"], "discovery")
    rep, rep_pin = load_ref(manifest["discovery_report"], "discovery_report")
    rec, rec_pin = load_ref(manifest["receipt"], "receipt")
    qual_refs = manifest.get("qualifications")
    if not isinstance(qual_refs, list) or not qual_refs:
        raise StudioError("qualifications must be a non-empty list")
    quals, qual_pins = [], []
    for i, qr in enumerate(qual_refs):
        qd, qp = load_ref(qr, f"qualifications[{i}]")
        quals.append(qd)
        qual_pins.append(qp)
    reg, reg_pin = (None, None)
    if manifest.get("registry") is not None:
        reg, reg_pin = load_ref(manifest["registry"], "registry")
    t_rep, t_rep_pin = (None, None)
    if manifest.get("transducer_replicates") is not None:
        t_rep, t_rep_pin = load_ref(manifest["transducer_replicates"], "transducer_replicates")

    pins: dict[str, Any] = {
        "discovery": disc_pin,
        "discovery_report": rep_pin,
        "manifest_sha256": m_sha,
        "qualifications": qual_pins,
        "receipt": rec_pin,
        "registry": reg_pin,
    }
    if t_rep_pin is not None:
        pins["transducer_replicates"] = t_rep_pin
    return build_studio(
        disc,
        rep,
        quals,
        rec,
        pins=pins,
        registry=reg,
        release_id=manifest.get("release_id"),
        transducer_replicates=t_rep,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="metric-studio", description=__doc__)
    parser.add_argument("manifest", help="metric-studio-inputs/1 JSON pinning all inputs by sha256")
    parser.add_argument("--out", help="optional output JSON file path")
    args = parser.parse_args(argv)
    try:
        doc = build_from_manifest(Path(args.manifest))
    except (StudioError, ValueError, KeyError, OSError) as err:
        parser.exit(2, f"invalid input: {err}\n")
    text = json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.out:
        Path(args.out).write_bytes(text.encode("utf-8"))
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
