"""Cross-domain `open-unknown/1` ambiguity frontier, pre-promotion gate, and code scanner.

Mechanically tracks open unknowns before promoting any candidate finding, claim, or decision
across domains (code, products, presentation, business, media, writing, research):

- Hard promotion blocker: `resolvable_in_repo` unknowns MUST be resolved (`resolved_confirmed`,
  `resolved_refuted`, or `resolved_reframed`) with verbatim evidence before promotion.
- Probe/test unknowns: `resolvable_by_probe_or_test` require a repro/test or explicit downgrade
  to `E2`/`E3`.
- Irreducible static boundaries: `irreducible_static_boundary` may remain open ONLY as an
  explicit `BOUNDED_UNCERTAINTY` attachment, automatically capping epistemic tier below `E1`.
- Deterministic static ambiguity-surface extractor: pure-stdlib scanner over Go, Rust, Python,
  TypeScript/JavaScript, SQL, and Shell slices with zero LLM calls.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

from .types import OPEN_UNKNOWN_SCHEMA, DomainSdkError, require, seal_document

BOUNDED_UNCERTAINTY_TAG = "BOUNDED_UNCERTAINTY"

SUPPORTED_SCAN_LANGUAGES: tuple[str, ...] = (
    "go",
    "rust",
    "python",
    "typescript",
    "sql",
    "shell",
)

_LANGUAGE_ALIASES: dict[str, str] = {
    "go": "go",
    "golang": "go",
    "rs": "rust",
    "rust": "rust",
    "py": "python",
    "python": "python",
    "ts": "typescript",
    "tsx": "typescript",
    "js": "typescript",
    "jsx": "typescript",
    "mjs": "typescript",
    "cjs": "typescript",
    "javascript": "typescript",
    "typescript": "typescript",
    "sql": "sql",
    "sh": "shell",
    "bash": "shell",
    "zsh": "shell",
    "ps1": "shell",
    "powershell": "shell",
    "shell": "shell",
}

_EXT_TO_LANGUAGE: dict[str, str] = {
    ".go": "go",
    ".rs": "rust",
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "typescript",
    ".jsx": "typescript",
    ".mjs": "typescript",
    ".cjs": "typescript",
    ".sql": "sql",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".ps1": "shell",
}


class UnknownKind(StrEnum):
    """Canonical cross-domain taxonomy of open unknowns."""

    unresolved_caller_or_dispatch = "unresolved_caller_or_dispatch"
    external_config_or_env = "external_config_or_env"
    cross_repo_or_runtime_boundary = "cross_repo_or_runtime_boundary"
    data_scale_or_cardinality = "data_scale_or_cardinality"
    hidden_guard_or_middleware = "hidden_guard_or_middleware"
    unobserved_runtime_behavior = "unobserved_runtime_behavior"


class Resolvability(StrEnum):
    """Whether an open unknown can be closed statically, via probe/test, or stays bounded."""

    resolvable_in_repo = "resolvable_in_repo"
    resolvable_by_probe_or_test = "resolvable_by_probe_or_test"
    irreducible_static_boundary = "irreducible_static_boundary"


class UnknownStatus(StrEnum):
    """Resolution lifecycle state for an `OpenUnknown`."""

    open = "open"
    resolved_confirmed = "resolved_confirmed"
    resolved_refuted = "resolved_refuted"
    resolved_reframed = "resolved_reframed"
    bounded_uncertainty = "bounded_uncertainty"


class EpistemicTier(StrEnum):
    """Epistemic promotion tier (`E1` strongest, `E3` provisional)."""

    E1 = "E1"
    E2 = "E2"
    E3 = "E3"


class PromotionGateVerdict(StrEnum):
    """Pre-promotion gate decision."""

    PASS_E1 = "PASS_E1"
    PASS_BOUNDED_E2_E3 = "PASS_BOUNDED_E2_E3"
    BLOCK_UNRESOLVED_IN_REPO = "BLOCK_UNRESOLVED_IN_REPO"
    REFRAME_OR_REFUTE = "REFRAME_OR_REFUTE"


_RESOLVED_STATUSES: frozenset[UnknownStatus] = frozenset(
    {
        UnknownStatus.resolved_confirmed,
        UnknownStatus.resolved_refuted,
        UnknownStatus.resolved_reframed,
    }
)
_FLIPPING_STATUSES: frozenset[UnknownStatus] = frozenset(
    {UnknownStatus.resolved_refuted, UnknownStatus.resolved_reframed}
)
_OPEN_LIKE_STATUSES: frozenset[UnknownStatus] = frozenset(
    {UnknownStatus.open, UnknownStatus.bounded_uncertainty}
)
_TIER_RANK: dict[EpistemicTier, int] = {
    EpistemicTier.E1: 1,
    EpistemicTier.E2: 2,
    EpistemicTier.E3: 3,
}


def _coerce_enum[E: StrEnum](value: E | str, enum_cls: type[E], field_name: str) -> E:
    if isinstance(value, enum_cls):
        return value
    if not isinstance(value, str):
        raise DomainSdkError(f"{field_name} must be a {enum_cls.__name__} or string")
    try:
        return enum_cls(value.strip())
    except ValueError as exc:
        allowed = [item.value for item in enum_cls]
        raise DomainSdkError(
            f"invalid {field_name} {value!r}; expected one of {allowed}"
        ) from exc


def _strictest_tier(first: EpistemicTier, second: EpistemicTier) -> EpistemicTier:
    return first if _TIER_RANK[first] >= _TIER_RANK[second] else second


@dataclass(frozen=True)
class OpenUnknown:
    """Single tracked open unknown on a candidate finding's ambiguity frontier."""

    unknown_id: str
    kind: UnknownKind
    resolvability: Resolvability
    question: str
    anchor: str = ""
    domain: str = "code"
    status: UnknownStatus = UnknownStatus.open
    resolution_evidence: str = ""
    resolution_anchor: str = ""
    flips_candidate: bool = False
    hop_index: int = 0
    bounded_uncertainty_note: str = ""
    max_tier_cap: EpistemicTier | None = None
    rule_id: str = ""
    line: int | None = None
    scope: str = "slice"

    def validate(self) -> None:
        require(bool(self.unknown_id.strip()), "unknown_id must be non-empty")
        _coerce_enum(self.kind, UnknownKind, "kind")
        _coerce_enum(self.resolvability, Resolvability, "resolvability")
        _coerce_enum(self.status, UnknownStatus, "status")
        require(bool(self.question.strip()), "question must be non-empty")
        require(bool(self.domain.strip()), "domain must be non-empty")
        require(self.hop_index >= 0, f"hop_index must be >= 0, got {self.hop_index}")
        if self.line is not None:
            require(self.line >= 1, f"line must be >= 1, got {self.line}")
        if self.status in _RESOLVED_STATUSES:
            require(
                bool(self.resolution_evidence.strip()),
                f"unknown {self.unknown_id!r} with status {self.status.value!r} requires "
                "non-empty verbatim resolution_evidence",
            )
        if self.status in _FLIPPING_STATUSES:
            require(
                self.flips_candidate,
                f"unknown {self.unknown_id!r} with status {self.status.value!r} must set "
                "flips_candidate=True",
            )
        if self.status == UnknownStatus.bounded_uncertainty:
            require(
                self.resolvability != Resolvability.resolvable_in_repo,
                f"unknown {self.unknown_id!r} is resolvable_in_repo and cannot remain as "
                "bounded_uncertainty",
            )
        if self.max_tier_cap is not None:
            _coerce_enum(self.max_tier_cap, EpistemicTier, "max_tier_cap")

    def effective_tier_cap(self) -> EpistemicTier | None:
        """Maximum epistemic tier permitted by this individual unknown."""
        if self.status in _FLIPPING_STATUSES or self.flips_candidate:
            return None
        if self.status == UnknownStatus.resolved_confirmed:
            return EpistemicTier.E1
        if self.resolvability == Resolvability.resolvable_in_repo:
            return None
        default_cap = (
            EpistemicTier.E3
            if self.kind == UnknownKind.unobserved_runtime_behavior
            else EpistemicTier.E2
        )
        if self.max_tier_cap is None:
            return default_cap
        return _strictest_tier(self.max_tier_cap, EpistemicTier.E2)

    def to_bounded_uncertainty_attachment(self) -> dict[str, Any]:
        """Serialize as an explicit `BOUNDED_UNCERTAINTY` attachment for E2/E3 promotion."""
        tier_cap = self.effective_tier_cap()
        require(
            tier_cap is not None and tier_cap != EpistemicTier.E1,
            f"unknown {self.unknown_id!r} is not eligible for BOUNDED_UNCERTAINTY attachment",
        )
        assert tier_cap is not None
        note = self.bounded_uncertainty_note.strip() or (
            "Requires repro/test or explicit E2/E3 downgrade before claiming E1."
            if self.resolvability == Resolvability.resolvable_by_probe_or_test
            else "Irreducible static boundary; epistemic tier capped below E1."
        )
        return {
            "anchor": self.anchor,
            "kind": self.kind.value,
            "note": note,
            "question": self.question,
            "resolvability": self.resolvability.value,
            "tag": BOUNDED_UNCERTAINTY_TAG,
            "tier_cap": tier_cap.value,
            "unknown_id": self.unknown_id,
        }

    def to_dict(self) -> dict[str, Any]:
        cap = self.effective_tier_cap()
        return {
            "anchor": self.anchor,
            "bounded_uncertainty_note": self.bounded_uncertainty_note,
            "domain": self.domain,
            "effective_tier_cap": cap.value if cap is not None else None,
            "flips_candidate": self.flips_candidate,
            "hop_index": self.hop_index,
            "kind": self.kind.value,
            "line": self.line,
            "max_tier_cap": self.max_tier_cap.value if self.max_tier_cap is not None else None,
            "question": self.question,
            "resolution_anchor": self.resolution_anchor,
            "resolution_evidence": self.resolution_evidence,
            "resolvability": self.resolvability.value,
            "rule_id": self.rule_id,
            "scope": self.scope,
            "status": self.status.value,
            "unknown_id": self.unknown_id,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> OpenUnknown:
        require(isinstance(raw, Mapping), "unknown entry must be a JSON object")
        raw_status = str(raw.get("status", UnknownStatus.open.value))
        status = _coerce_enum(raw_status, UnknownStatus, "status")
        raw_flips = raw.get("flips_candidate")
        flips = (
            bool(raw_flips)
            if raw_flips is not None
            else (status in _FLIPPING_STATUSES)
        )
        raw_cap = raw.get("max_tier_cap")
        tier_cap = _coerce_enum(str(raw_cap), EpistemicTier, "max_tier_cap") if raw_cap else None
        raw_line = raw.get("line")
        line_num = int(raw_line) if raw_line is not None else None
        unknown = cls(
            unknown_id=str(raw["unknown_id"]),
            kind=_coerce_enum(str(raw["kind"]), UnknownKind, "kind"),
            resolvability=_coerce_enum(
                str(raw["resolvability"]), Resolvability, "resolvability"
            ),
            question=str(raw["question"]),
            anchor=str(raw.get("anchor", "")),
            domain=str(raw.get("domain", "code")),
            status=status,
            resolution_evidence=str(raw.get("resolution_evidence", "")),
            resolution_anchor=str(raw.get("resolution_anchor", "")),
            flips_candidate=flips,
            hop_index=int(raw.get("hop_index", 0)),
            bounded_uncertainty_note=str(raw.get("bounded_uncertainty_note", "")),
            max_tier_cap=tier_cap,
            rule_id=str(raw.get("rule_id", "")),
            line=line_num,
            scope=str(raw.get("scope", "slice")),
        )
        unknown.validate()
        return unknown


class AmbiguityFrontier:
    """Tracks open unknowns for a candidate finding and enforces pre-promotion gating."""

    def __init__(
        self,
        *,
        candidate_id: str = "candidate",
        domain: str = "code",
        unknowns: Sequence[OpenUnknown] = (),
    ) -> None:
        require(bool(candidate_id.strip()), "candidate_id must be non-empty")
        require(bool(domain.strip()), "domain must be non-empty")
        self.candidate_id = candidate_id.strip()
        self.domain = domain.strip()
        self._unknowns: dict[str, OpenUnknown] = {}
        for item in unknowns:
            self.add(item)

    def add(self, unknown: OpenUnknown) -> OpenUnknown:
        """Validate and add a new `OpenUnknown` to the frontier."""
        unknown.validate()
        require(
            unknown.unknown_id not in self._unknowns,
            f"duplicate unknown_id {unknown.unknown_id!r} on frontier {self.candidate_id!r}",
        )
        self._unknowns[unknown.unknown_id] = unknown
        return unknown

    def add_many(self, unknowns: Iterable[OpenUnknown]) -> tuple[OpenUnknown, ...]:
        return tuple(self.add(item) for item in unknowns)

    def get(self, unknown_id: str) -> OpenUnknown:
        if unknown_id not in self._unknowns:
            raise DomainSdkError(
                f"unknown_id {unknown_id!r} not found on frontier {self.candidate_id!r}"
            )
        return self._unknowns[unknown_id]

    def all_unknowns(self) -> tuple[OpenUnknown, ...]:
        return tuple(self._unknowns.values())

    def resolve(
        self,
        unknown_id: str,
        *,
        status: UnknownStatus | str,
        evidence: str,
        evidence_anchor: str = "",
        hop_index: int | None = None,
        flips_candidate: bool | None = None,
    ) -> OpenUnknown:
        """Resolve an open unknown with mandatory verbatim evidence."""
        current = self.get(unknown_id)
        resolved_status = _coerce_enum(status, UnknownStatus, "status")
        require(
            resolved_status in _RESOLVED_STATUSES,
            f"resolve() requires one of {[s.value for s in _RESOLVED_STATUSES]}, "
            f"got {resolved_status.value!r}",
        )
        require(
            bool(evidence.strip()),
            f"resolving {unknown_id!r} requires non-empty verbatim evidence",
        )
        resolved_flips = (
            True
            if resolved_status in _FLIPPING_STATUSES
            else bool(flips_candidate)
        )
        if resolved_status in _FLIPPING_STATUSES and flips_candidate is False:
            raise DomainSdkError(
                f"status {resolved_status.value!r} necessarily flips the candidate finding"
            )
        updated = replace(
            current,
            status=resolved_status,
            resolution_evidence=evidence.strip(),
            resolution_anchor=evidence_anchor.strip() or current.resolution_anchor,
            hop_index=current.hop_index if hop_index is None else hop_index,
            flips_candidate=resolved_flips,
        )
        updated.validate()
        self._unknowns[unknown_id] = updated
        return updated

    def mark_bounded_uncertainty(
        self,
        unknown_id: str,
        *,
        note: str,
        max_tier_cap: EpistemicTier | str | None = None,
    ) -> OpenUnknown:
        """Explicitly attach a non-repo unknown as `BOUNDED_UNCERTAINTY` (caps tier < E1)."""
        current = self.get(unknown_id)
        require(
            current.resolvability != Resolvability.resolvable_in_repo,
            f"cannot mark resolvable_in_repo unknown {unknown_id!r} as bounded_uncertainty",
        )
        require(bool(note.strip()), "bounded_uncertainty note must be non-empty")
        cap = (
            _coerce_enum(max_tier_cap, EpistemicTier, "max_tier_cap")
            if max_tier_cap is not None
            else current.max_tier_cap
        )
        if cap == EpistemicTier.E1:
            raise DomainSdkError("bounded_uncertainty cannot allow epistemic tier E1")
        updated = replace(
            current,
            status=UnknownStatus.bounded_uncertainty,
            bounded_uncertainty_note=note.strip(),
            max_tier_cap=cap,
        )
        updated.validate()
        self._unknowns[unknown_id] = updated
        return updated

    def open_blockers(self) -> tuple[OpenUnknown, ...]:
        """Open `resolvable_in_repo` unknowns that strictly block promotion."""
        return tuple(
            u
            for u in self._unknowns.values()
            if u.status in _OPEN_LIKE_STATUSES
            and u.resolvability == Resolvability.resolvable_in_repo
        )

    def probe_unknowns(self) -> tuple[OpenUnknown, ...]:
        """Open or downgraded `resolvable_by_probe_or_test` unknowns."""
        return tuple(
            u
            for u in self._unknowns.values()
            if u.status in _OPEN_LIKE_STATUSES
            and u.resolvability == Resolvability.resolvable_by_probe_or_test
        )

    def irreducible_unknowns(self) -> tuple[OpenUnknown, ...]:
        """Open or explicitly attached `irreducible_static_boundary` unknowns."""
        return tuple(
            u
            for u in self._unknowns.values()
            if u.status in _OPEN_LIKE_STATUSES
            and u.resolvability == Resolvability.irreducible_static_boundary
        )

    def flipping_unknowns(self) -> tuple[OpenUnknown, ...]:
        """Resolved unknowns that refuted or reframed the candidate finding."""
        return tuple(
            u
            for u in self._unknowns.values()
            if u.status in _FLIPPING_STATUSES or u.flips_candidate
        )

    def premature_stop_hop(self) -> dict[str, Any]:
        """Diagnostics identifying hops where an unknown flipped the candidate finding."""
        flips = self.flipping_unknowns()
        if not flips:
            return {
                "detected": False,
                "flipping_unknown_count": 0,
                "flips": [],
                "max_flip_hop": None,
                "min_flip_hop": None,
            }
        hops = [u.hop_index for u in flips]
        return {
            "detected": True,
            "flipping_unknown_count": len(flips),
            "flips": [
                {
                    "diagnostic": (
                        f"Stopping before hop {u.hop_index} would have promoted a candidate "
                        f"later {u.status.value} by {u.unknown_id!r}."
                    ),
                    "hop_index": u.hop_index,
                    "kind": u.kind.value,
                    "question": u.question,
                    "resolution_anchor": u.resolution_anchor,
                    "resolution_evidence": u.resolution_evidence,
                    "resolvability": u.resolvability.value,
                    "status": u.status.value,
                    "unknown_id": u.unknown_id,
                }
                for u in flips
            ],
            "max_flip_hop": max(hops),
            "min_flip_hop": min(hops),
        }

    def max_allowed_epistemic_tier(self) -> EpistemicTier | None:
        """Maximum epistemic tier permitted by the current frontier (`None` when blocked)."""
        if self.flipping_unknowns() or self.open_blockers():
            return None
        cap = EpistemicTier.E1
        for u in (*self.probe_unknowns(), *self.irreducible_unknowns()):
            u_cap = u.effective_tier_cap()
            if u_cap is None:
                return None
            cap = _strictest_tier(cap, u_cap)
        return cap

    def evaluate_promotion_gate(
        self, *, requested_tier: EpistemicTier | str = EpistemicTier.E1
    ) -> dict[str, Any]:
        """Evaluate whether the candidate finding may be promoted and at what epistemic tier."""
        req_tier = _coerce_enum(requested_tier, EpistemicTier, "requested_tier")
        blockers = self.open_blockers()
        probes = self.probe_unknowns()
        irreducibles = self.irreducible_unknowns()
        flips = self.flipping_unknowns()
        max_tier = self.max_allowed_epistemic_tier()

        if flips:
            verdict = PromotionGateVerdict.REFRAME_OR_REFUTE
            allowed = False
            effective_tier: EpistemicTier | None = None
        elif blockers:
            verdict = PromotionGateVerdict.BLOCK_UNRESOLVED_IN_REPO
            allowed = False
            effective_tier = None
        elif probes or irreducibles:
            verdict = PromotionGateVerdict.PASS_BOUNDED_E2_E3
            allowed = True
            assert max_tier is not None
            effective_tier = _strictest_tier(req_tier, max_tier)
        else:
            verdict = PromotionGateVerdict.PASS_E1
            allowed = True
            effective_tier = req_tier

        attachments = [
            u.to_bounded_uncertainty_attachment() for u in (*irreducibles, *probes)
        ]
        counts = self._counts_dict(blockers, probes, irreducibles)
        return seal_document(
            {
                "allowed_to_promote": allowed,
                "bounded_uncertainty_attachments": attachments,
                "candidate_id": self.candidate_id,
                "counts": counts,
                "domain": self.domain,
                "e1_allowed": verdict == PromotionGateVerdict.PASS_E1,
                "effective_tier": effective_tier.value if effective_tier is not None else None,
                "irreducible_unknowns": [u.to_dict() for u in irreducibles],
                "max_allowed_epistemic_tier": max_tier.value if max_tier is not None else None,
                "open_blockers": [u.to_dict() for u in blockers],
                "premature_stop_hop": self.premature_stop_hop(),
                "probe_unknowns": [u.to_dict() for u in probes],
                "requested_tier": req_tier.value,
                "requires_repro_or_downgrade": bool(probes),
                "schema": OPEN_UNKNOWN_SCHEMA,
                "unknowns": [u.to_dict() for u in self._unknowns.values()],
                "verdict": verdict.value,
            }
        )

    def _counts_dict(
        self,
        blockers: tuple[OpenUnknown, ...],
        probes: tuple[OpenUnknown, ...],
        irreducibles: tuple[OpenUnknown, ...],
    ) -> dict[str, int]:
        vals = self._unknowns.values()
        return {
            "open_irreducible_static_boundary": len(irreducibles),
            "open_resolvable_by_probe_or_test": len(probes),
            "open_resolvable_in_repo": len(blockers),
            "open_total": len(blockers) + len(probes) + len(irreducibles),
            "resolved_confirmed": sum(
                1 for u in vals if u.status == UnknownStatus.resolved_confirmed
            ),
            "resolved_reframed": sum(
                1 for u in vals if u.status == UnknownStatus.resolved_reframed
            ),
            "resolved_refuted": sum(
                1 for u in vals if u.status == UnknownStatus.resolved_refuted
            ),
            "total": len(self._unknowns),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "domain": self.domain,
            "schema": OPEN_UNKNOWN_SCHEMA,
            "unknowns": [u.to_dict() for u in self._unknowns.values()],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> AmbiguityFrontier:
        require(isinstance(raw, Mapping), "frontier input must be a JSON object")
        raw_schema = raw.get("schema")
        if raw_schema is not None:
            require(
                raw_schema == OPEN_UNKNOWN_SCHEMA,
                f"expected schema {OPEN_UNKNOWN_SCHEMA!r}, got {raw_schema!r}",
            )
        raw_unknowns = raw.get("unknowns", [])
        require(isinstance(raw_unknowns, list), "'unknowns' must be a list")
        assert isinstance(raw_unknowns, list)
        unknowns = [OpenUnknown.from_dict(item) for item in raw_unknowns]
        return cls(
            candidate_id=str(raw.get("candidate_id", "candidate")),
            domain=str(raw.get("domain", "code")),
            unknowns=unknowns,
        )


# ---------------------------------------------------------------------------
# Deterministic Static Ambiguity-Surface Extractor (pure stdlib, zero LLM)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ScanRule:
    rule_id: str
    languages: frozenset[str]
    kind: UnknownKind
    resolvability: Resolvability
    pattern: re.Pattern[str]
    question_template: str
    requires_unbounded_window: bool = False
    requires_loop_context: bool = False
    max_tier_cap: EpistemicTier | None = None


_ALL_LANGS: frozenset[str] = frozenset(SUPPORTED_SCAN_LANGUAGES)
_CODE_LANGS: frozenset[str] = frozenset({"go", "rust", "python", "typescript"})

_BOUND_GUARD_RE = re.compile(
    r"\b(?:LIMIT|TOP\s+\d+|FETCH\s+FIRST|maxlen|max_len|max_size|max_items|"
    r"max_bytes|max_rows|max_entries|max_results|MAX_[A-Z0-9_]+|limit\s*[=:]|"
    r"page_size|batch_size|window_size|capacity|evict|lru|ttl|truncate|"
    r"LimitReader|take\s*\(|growth-bounds)\b",
    re.IGNORECASE,
)

_LOOP_HEADER_RE = re.compile(
    r"^\s*(?:for\b|while\b|loop\b|async\s+for\b|\.forEach\s*\(|for\s*\()",
    re.IGNORECASE,
)

_IMPORT_LINE_RE = re.compile(
    r"^\s*(?:import\b|from\s+[\w.]+\s+import\b|use\s+[\w:]+|package\s+\w+|export\s+type\b)"
)

_SCAN_RULES: tuple[_ScanRule, ...] = (
    # 1. Environment variables & runtime config lookups
    _ScanRule(
        rule_id="env_lookup_go",
        languages=frozenset({"go"}),
        kind=UnknownKind.external_config_or_env,
        resolvability=Resolvability.irreducible_static_boundary,
        pattern=re.compile(r"\bos\.(?:Getenv|LookupEnv|ExpandEnv)\s*\(([^)\n]{0,80})\)"),
        question_template=(
            "Runtime env lookup `{match}` is external to repo; "
            "verify default and production value."
        ),
    ),
    _ScanRule(
        rule_id="env_lookup_rust",
        languages=frozenset({"rust"}),
        kind=UnknownKind.external_config_or_env,
        resolvability=Resolvability.irreducible_static_boundary,
        pattern=re.compile(r"\b(?:std::)?env::(?:var|var_os)\s*\(([^)\n]{0,80})\)"),
        question_template=(
            "Runtime env lookup `{match}` is external to repo; "
            "verify deployment value and fallback."
        ),
    ),
    _ScanRule(
        rule_id="env_lookup_python",
        languages=frozenset({"python"}),
        kind=UnknownKind.external_config_or_env,
        resolvability=Resolvability.irreducible_static_boundary,
        pattern=re.compile(
            r"\bos\.(?:getenv\s*\([^)\n]{0,80}\)|"
            r"environ(?:\.get\s*\([^)\n]{0,80}\)|\[[^\]\n]{0,80}\]))"
        ),
        question_template=(
            "Runtime env lookup `{match}` is external to repo; "
            "verify deployment value and fallback."
        ),
    ),
    _ScanRule(
        rule_id="env_lookup_ts",
        languages=frozenset({"typescript"}),
        kind=UnknownKind.external_config_or_env,
        resolvability=Resolvability.irreducible_static_boundary,
        pattern=re.compile(
            r"\b(?:process\.env(?:\.[A-Za-z_]\w*|\[[^\]\n]{0,60}\])|"
            r"Deno\.env\.get\s*\([^)\n]{0,60}\)|import\.meta\.env\.[A-Za-z_]\w*)"
        ),
        question_template=(
            "Runtime env lookup `{match}` is external to repo; "
            "verify runtime and build env configuration."
        ),
    ),
    _ScanRule(
        rule_id="env_lookup_shell",
        languages=frozenset({"shell"}),
        kind=UnknownKind.external_config_or_env,
        resolvability=Resolvability.irreducible_static_boundary,
        pattern=re.compile(
            r"(?:\$\{[A-Z][A-Z0-9_]{2,}(?::[-=?+][^}\n]{0,40})?\}|\$env:[A-Za-z_]\w*)"
        ),
        question_template=(
            "Shell env dependency `{match}` is external to repo; "
            "verify runtime env binding."
        ),
    ),
    _ScanRule(
        rule_id="feature_flag_or_config_guard",
        languages=_CODE_LANGS,
        kind=UnknownKind.external_config_or_env,
        resolvability=Resolvability.resolvable_in_repo,
        pattern=re.compile(
            r"\b(?:if\b[^\n]{0,40}\b(?:cfg|config|opts|options|settings|flags?)\.[A-Za-z_]\w*|"
            r"if\b[^\n]{0,40}\b[A-Za-z_]\w*(?:enabled|flag|feature)[A-Za-z0-9_]*\b|"
            r"(?:feature_?flag|is_?enabled|isFeatureEnabled|featureEnabled|flag_?enabled|"
            r"get_?flag|check_?flag|viper\.Get\w*)\s*\()",
            re.IGNORECASE,
        ),
        question_template=(
            "Conditional config/feature guard `{match}` alters control flow; "
            "trace defaults and config sources in-repo."
        ),
    ),
    # 2. Dynamic dispatch / interface / callback / route registration
    _ScanRule(
        rule_id="dynamic_dispatch_go",
        languages=frozenset({"go"}),
        kind=UnknownKind.unresolved_caller_or_dispatch,
        resolvability=Resolvability.resolvable_in_repo,
        pattern=re.compile(
            r"(?:\breflect\.(?:ValueOf|TypeOf|New)\s*\(|\bServeHTTP\s*\(|\.\(\s*\*?[A-Z]\w*\s*\))"
        ),
        question_template=(
            "Dynamic dispatch/reflection site `{match}` may target multiple concrete types; "
            "enumerate implementations in-repo."
        ),
    ),
    _ScanRule(
        rule_id="dynamic_dispatch_rust",
        languages=frozenset({"rust"}),
        kind=UnknownKind.unresolved_caller_or_dispatch,
        resolvability=Resolvability.resolvable_in_repo,
        pattern=re.compile(r"\b(?:Box|Arc|Rc)<\s*dyn\s+[A-Z]\w*|\bdyn\s+[A-Z]\w*"),
        question_template=(
            "Trait-object dynamic dispatch `{match}` hides concrete implementors; "
            "check all `impl` blocks in-repo."
        ),
    ),
    _ScanRule(
        rule_id="dynamic_dispatch_python",
        languages=frozenset({"python"}),
        kind=UnknownKind.unresolved_caller_or_dispatch,
        resolvability=Resolvability.resolvable_in_repo,
        pattern=re.compile(
            r"\b(?:getattr\s*\(|importlib\.import_module\s*\(|__getattr__\s*\(|"
            r"(?:handlers|registry|callbacks|routes)\[[^\]\n]{1,60}\]\s*\()"
        ),
        question_template=(
            "Dynamic dispatch `{match}` resolves targets at runtime; "
            "trace all registered callables in-repo."
        ),
    ),
    _ScanRule(
        rule_id="dynamic_dispatch_ts",
        languages=frozenset({"typescript"}),
        kind=UnknownKind.unresolved_caller_or_dispatch,
        resolvability=Resolvability.resolvable_in_repo,
        pattern=re.compile(
            r"\b(?:new\s+Proxy\s*\(|new\s+Function\s*\(|eval\s*\(|"
            r"(?:handlers|registry|callbacks|routes)\[[^\]\n]{1,60}\]\s*\()"
        ),
        question_template=(
            "Dynamic dispatch `{match}` resolves targets at runtime; "
            "verify all registered handlers in-repo."
        ),
    ),
    _ScanRule(
        rule_id="route_or_callback_registration",
        languages=_CODE_LANGS,
        kind=UnknownKind.unresolved_caller_or_dispatch,
        resolvability=Resolvability.resolvable_in_repo,
        pattern=re.compile(
            r"(?:\.(?:HandleFunc|Handle|Route)\s*\(|"
            r"\b(?:router|mux|app|r)\.(?:Get|Post|Put|Delete|Patch|"
            r"get|post|put|delete|patch)\s*\(|"
            r"@(?:app|router|bp)\.(?:route|get|post|put|delete|patch)\s*\()"
        ),
        question_template=(
            "Route/callback registration `{match}` defines an entry surface; "
            "verify callers and mounted sub-routers in-repo."
        ),
    ),
    # 3. Hidden guard / middleware / auth / sanitizer hooks
    _ScanRule(
        rule_id="middleware_or_guard_hook",
        languages=_CODE_LANGS,
        kind=UnknownKind.hidden_guard_or_middleware,
        resolvability=Resolvability.resolvable_in_repo,
        pattern=re.compile(
            r"(?:\b(?:router|mux|app|r|srv|server)\.Use\s*\(|"
            r"\.(?:layer|route_layer|before_request|add_middleware)\s*\(|"
            r"\b(?:withAuth|requireAuth|authGuard|rateLimit|validateRequest|Depends)\s*\(|"
            r"@(?:login_required|permission_required|auth_required|middleware)\b)"
        ),
        question_template=(
            "Guard/middleware hook `{match}` may not cover every entry path; "
            "trace all routes reaching this handler in-repo."
        ),
    ),
    # 4. External network / RPC / DB / subprocess boundaries
    _ScanRule(
        rule_id="external_network_or_rpc",
        languages=_ALL_LANGS,
        kind=UnknownKind.cross_repo_or_runtime_boundary,
        resolvability=Resolvability.irreducible_static_boundary,
        pattern=re.compile(
            r"(?:\bhttp\.(?:Get|Post|Do|NewRequest\w*)\s*\(|"
            r"\b(?:reqwest|hyper|tonic|grpc)::[A-Za-z_]\w*|"
            r"\b(?:requests|httpx)\.(?:get|post|put|delete|patch|request)\s*\(|"
            r"\burllib\.request\.urlopen\s*\(|"
            r"\b(?:fetch|axios\.(?:get|post|put|delete|request))\s*\(|"
            r"\b(?:net\.Dial\w*|TcpStream::connect)\s*\(|"
            r"(?:^|[;&|]\s*)(?:curl|wget)\s+)"
        ),
        question_template=(
            "External network/RPC boundary `{match}` depends on remote service, "
            "timeout, proxy, or WAF behavior outside the repo."
        ),
    ),
    _ScanRule(
        rule_id="external_subprocess_boundary",
        languages=_CODE_LANGS,
        kind=UnknownKind.cross_repo_or_runtime_boundary,
        resolvability=Resolvability.resolvable_by_probe_or_test,
        pattern=re.compile(
            r"\b(?:exec\.Command(?:Context)?\s*\(|Command::new\s*\(|"
            r"subprocess\.(?:run|Popen|call|check_call|check_output)\s*\(|"
            r"os\.system\s*\(|child_process\.(?:exec|spawn|execFile)\w*\s*\()"
        ),
        question_template=(
            "Subprocess boundary `{match}` depends on external binary version, "
            "PATH, and exit codes; verify via probe/test."
        ),
    ),
    _ScanRule(
        rule_id="external_db_or_sql_boundary",
        languages=_ALL_LANGS,
        kind=UnknownKind.cross_repo_or_runtime_boundary,
        resolvability=Resolvability.resolvable_by_probe_or_test,
        pattern=re.compile(
            r"(?:\.(?:Query|QueryRow|QueryContext|QueryRowContext|Exec|ExecContext)\s*\(|"
            r"\b(?:sqlx::query\w*|diesel::sql_query)\s*[!(]|"
            r"\b(?:cursor|session|conn|db|pool)\.(?:execute|executemany|query)\s*\(|"
            r"\b(?:ALTER\s+TABLE|CREATE\s+(?:UNIQUE\s+)?INDEX|LOCK\s+TABLE)\b)"
        ),
        question_template=(
            "Database/SQL boundary `{match}` depends on live schema, indexes, "
            "isolation level, and dialect; verify against target DB/test."
        ),
    ),
    # 5. Unobserved runtime / platform / dialect branches
    _ScanRule(
        rule_id="platform_or_dialect_branch",
        languages=_ALL_LANGS,
        kind=UnknownKind.unobserved_runtime_behavior,
        resolvability=Resolvability.resolvable_by_probe_or_test,
        pattern=re.compile(
            r"(?:\bruntime\.GOOS\b|#\[cfg\((?!\s*test\s*\))[^\]\n]{1,60}\)\]|"
            r"\bcfg!\s*\((?!\s*test\s*\))[^)\n]{1,60}\)|"
            r"\bsys\.platform\b|\bos\.name\b|\bprocess\.platform\b|"
            r"\b(?:NODE_ENV|APP_ENV|GO_ENV|RAILS_ENV)\b|"
            r"\b(?:if|switch|match)\b[^\n]{0,40}\b(?:dialect|db_?driver|driver_?name)\b)"
        ),
        question_template=(
            "Runtime platform/dialect branch `{match}` varies by deployment; "
            "confirm active branch via probe/test."
        ),
        max_tier_cap=EpistemicTier.E3,
    ),
    # 6. Unbounded data scale / cardinality sites missing growth-bounds/1 cap
    _ScanRule(
        rule_id="unbounded_stream_or_fetchall",
        languages=_CODE_LANGS,
        kind=UnknownKind.data_scale_or_cardinality,
        resolvability=Resolvability.resolvable_in_repo,
        pattern=re.compile(
            r"(?:\b(?:io|ioutil)\.ReadAll\s*\(|\.(?:read_to_end|read_to_string|fetchall)\s*\()"
        ),
        question_template=(
            "Unbounded read `{match}` lacks a local growth-bounds/1 cap (`[n_min, n_max]`); "
            "verify upstream size limit or enforce a bound."
        ),
        requires_unbounded_window=True,
    ),
    _ScanRule(
        rule_id="unbounded_query_missing_limit",
        languages=_ALL_LANGS,
        kind=UnknownKind.data_scale_or_cardinality,
        resolvability=Resolvability.resolvable_in_repo,
        pattern=re.compile(
            r"(?:\bSELECT\b[^\n;]{1,120}\bFROM\b|\.(?:findMany|objects\.all)\s*\(\s*\))",
            re.IGNORECASE,
        ),
        question_template=(
            "Query `{match}` has no local LIMIT/pagination bound (`growth-bounds/1`); "
            "check cardinality `[n_min, n_max]` and r/w ratio."
        ),
        requires_unbounded_window=True,
    ),
    _ScanRule(
        rule_id="unbounded_queue_or_channel",
        languages=_CODE_LANGS,
        kind=UnknownKind.data_scale_or_cardinality,
        resolvability=Resolvability.resolvable_in_repo,
        pattern=re.compile(
            r"\b(?:unbounded_channel\s*\(|mpsc::channel\s*\(\s*\)|"
            r"(?:queue|asyncio)\.Queue\s*\(\s*\)|deque\s*\(\s*\))"
        ),
        question_template=(
            "Unbounded queue/channel `{match}` lacks backpressure or `growth-bounds/1` cap; "
            "verify arrival vs service rate."
        ),
        requires_unbounded_window=True,
    ),
    _ScanRule(
        rule_id="unbounded_loop_accumulation",
        languages=_CODE_LANGS,
        kind=UnknownKind.data_scale_or_cardinality,
        resolvability=Resolvability.resolvable_in_repo,
        pattern=re.compile(
            r"(?:\bappend\s*\([^\n]{1,60}\)|\.(?:append|push|extend)\s*\([^\n]{1,60}\))"
        ),
        question_template=(
            "Loop accumulation `{match}` has no nearby bound/cap (`growth-bounds/1`); "
            "verify input cardinality `[n_min, n_max]`."
        ),
        requires_unbounded_window=True,
        requires_loop_context=True,
    ),
)


def detect_language(path_or_name: str) -> str:
    """Infer canonical scanner language from a filename or path, or `'auto'` if unknown."""
    suffix = Path(path_or_name).suffix.lower()
    return _EXT_TO_LANGUAGE.get(suffix, "auto")


def normalize_language(language: str, *, file_path: str = "") -> str:
    """Normalize a language identifier or infer it from `file_path`."""
    cleaned = language.strip().lower()
    if cleaned in ("", "auto"):
        return detect_language(file_path) if file_path else "auto"
    if cleaned in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[cleaned]
    raise DomainSdkError(
        f"unsupported language {language!r}; expected 'auto' or one of {SUPPORTED_SCAN_LANGUAGES}"
    )


def _strip_line_comment(line: str, language: str) -> str:
    """Strip single-line comments without mangling quoted strings."""
    marker = "#" if language in ("python", "shell") else ("--" if language == "sql" else "//")
    in_single = False
    in_double = False
    escaped = False
    mlen = len(marker)
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and (in_single or in_double):
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double and line[idx : idx + mlen] == marker:
            return line[:idx]
    return line


def _clean_source_lines(source_text: str, language: str) -> list[str]:
    """Return comment- and docstring-stripped lines preserving 1:1 line numbering."""
    uses_block = language in ("go", "rust", "typescript", "sql", "auto")
    is_python = language == "python"
    cleaned: list[str] = []
    in_block = False
    py_doc_delim: str | None = None
    for raw_line in source_text.splitlines():
        line = raw_line
        if is_python:
            stripped = line.strip()
            if py_doc_delim is not None:
                if py_doc_delim in stripped:
                    py_doc_delim = None
                cleaned.append("")
                continue
            for delim in ('"""', "'''"):
                if stripped.startswith(delim):
                    if stripped.count(delim) == 1:
                        py_doc_delim = delim
                    line = ""
                    break
        if uses_block:
            if in_block:
                end_idx = line.find("*/")
                if end_idx == -1:
                    cleaned.append("")
                    continue
                line = line[end_idx + 2 :]
                in_block = False
            line = re.sub(r"/\*.*?\*/", "", line)
            start_idx = line.find("/*")
            if start_idx != -1:
                line = line[:start_idx]
                in_block = True
        cleaned.append(_strip_line_comment(line, language))
    return cleaned


def _window_has_bound(lines: Sequence[str], idx: int, radius: int = 5) -> bool:
    lo = max(0, idx - radius)
    hi = min(len(lines), idx + radius + 1)
    return any(_BOUND_GUARD_RE.search(lines[j]) is not None for j in range(lo, hi))


def _has_recent_loop_header(lines: Sequence[str], idx: int, lookback: int = 5) -> bool:
    lo = max(0, idx - lookback)
    return any(_LOOP_HEADER_RE.search(lines[j]) is not None for j in range(lo, idx))


def _active_rules(language: str) -> tuple[_ScanRule, ...]:
    if language == "auto":
        return _SCAN_RULES
    return tuple(rule for rule in _SCAN_RULES if language in rule.languages)


def _scan_lines_for_unknowns(
    lines: Sequence[str],
    *,
    language: str,
    file_path: str,
    start_line: int,
    domain: str,
    scope: str,
    seen_keys: set[tuple[str, str]],
    max_findings: int,
    id_offset: int,
) -> list[OpenUnknown]:
    rules = _active_rules(language)
    found: list[OpenUnknown] = []
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or _IMPORT_LINE_RE.match(line):
            continue
        for rule in rules:
            if len(found) >= max_findings:
                return found
            match = rule.pattern.search(line)
            if match is None:
                continue
            if rule.requires_loop_context and not _has_recent_loop_header(lines, idx):
                continue
            if rule.requires_unbounded_window and _window_has_bound(lines, idx):
                continue
            snippet = " ".join(match.group(0).strip().split())
            dedup_key = (rule.rule_id, snippet.lower())
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            line_no = start_line + idx
            anchor = f"{file_path}:{line_no}" if file_path else f"L{line_no}"
            uid = f"u-{id_offset + len(found) + 1:03d}-{rule.rule_id}"
            found.append(
                OpenUnknown(
                    unknown_id=uid,
                    kind=rule.kind,
                    resolvability=rule.resolvability,
                    question=rule.question_template.format(match=snippet),
                    anchor=anchor,
                    domain=domain,
                    max_tier_cap=rule.max_tier_cap,
                    rule_id=rule.rule_id,
                    line=line_no,
                    scope=scope,
                )
            )
    return found


def scan_to_frontier(
    source_text: str,
    language: str = "auto",
    *,
    candidate_id: str = "slice",
    file_path: str = "",
    start_line: int = 1,
    enclosing_context: str = "",
    domain: str = "code",
    max_findings: int = 100,
) -> AmbiguityFrontier:
    """Scan a code slice (and optional enclosing context) into an `AmbiguityFrontier`."""
    require(start_line >= 1, f"start_line must be >= 1, got {start_line}")
    require(max_findings >= 1, f"max_findings must be >= 1, got {max_findings}")
    norm_lang = normalize_language(language, file_path=file_path)
    seen_keys: set[tuple[str, str]] = set()
    slice_lines = _clean_source_lines(source_text, norm_lang)
    unknowns = _scan_lines_for_unknowns(
        slice_lines,
        language=norm_lang,
        file_path=file_path,
        start_line=start_line,
        domain=domain,
        scope="slice",
        seen_keys=seen_keys,
        max_findings=max_findings,
        id_offset=0,
    )
    remaining = max_findings - len(unknowns)
    if enclosing_context and remaining > 0:
        ctx_lines = _clean_source_lines(enclosing_context, norm_lang)
        unknowns.extend(
            _scan_lines_for_unknowns(
                ctx_lines,
                language=norm_lang,
                file_path=file_path,
                start_line=1,
                domain=domain,
                scope="enclosing_context",
                seen_keys=seen_keys,
                max_findings=remaining,
                id_offset=len(unknowns),
            )
        )
    return AmbiguityFrontier(
        candidate_id=candidate_id,
        domain=domain,
        unknowns=unknowns,
    )


def extract_code_ambiguities(
    source_text: str,
    language: str = "auto",
    *,
    file_path: str = "",
    start_line: int = 1,
    enclosing_context: str = "",
    domain: str = "code",
    candidate_id: str = "slice",
    max_findings: int = 100,
) -> dict[str, Any]:
    """Deterministically extract open unknowns and pre-promotion gate preview from code."""
    norm_lang = normalize_language(language, file_path=file_path)
    frontier = scan_to_frontier(
        source_text,
        norm_lang,
        candidate_id=candidate_id,
        file_path=file_path,
        start_line=start_line,
        enclosing_context=enclosing_context,
        domain=domain,
        max_findings=max_findings,
    )
    gate = frontier.evaluate_promotion_gate(requested_tier=EpistemicTier.E1)
    by_kind: dict[str, int] = {kind.value: 0 for kind in UnknownKind}
    for u in frontier.all_unknowns():
        by_kind[u.kind.value] += 1
    return seal_document(
        {
            "by_kind": by_kind,
            "candidate_id": frontier.candidate_id,
            "counts": gate["counts"],
            "domain": frontier.domain,
            "file_path": file_path,
            "language": norm_lang,
            "lines_scanned": len(source_text.splitlines()),
            "promotion_gate": gate,
            "schema": OPEN_UNKNOWN_SCHEMA,
            "start_line": start_line,
            "unknowns": [u.to_dict() for u in frontier.all_unknowns()],
        }
    )
