"""Deterministic domain-neutral ecosystem-wide source-ownership & scoping gate.

Schema: `ecosystem-ownership/1`.

Implements five zero-LLM-cost cross-repository invariants over domain-neutral descriptors:
  - EO-1: Unregistered or legacy-frozen repositories targeted by active non-terminal tasks.
  - EO-2: Cross-repo vendoring provenance copies, duplicate production files, competing
          runtime stacks across host surfaces, and divergent shared-package version pins.
  - EO-3: Horizontal platform repositories hardcoding closed vertical modality/artifact enums
          instead of open plugin registration.
  - EO-4: Split source-of-truth: duplicate canonical CLI binary owners and split or
          enum-divergent schema IDs (`*/1`, `*/v1`).
  - EO-5: Declared scope (`ownership_role` / `scope_boundary`) vs. actual module contents drift.

Language- or ecosystem-specific repository scanners plug in via the open
`RepoOwnershipExtractor` / `OwnershipExtractorRegistry` protocol without coupling this
horizontal SDK to vertical domain syntax or tooling formats.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, runtime_checkable

from . import contracts, ports
from .types import (
    ECOSYSTEM_OWNERSHIP_SCHEMA,
    DomainSdkError,
    require,
    seal_document,
)
from .types import (
    OWNERSHIP_ROLES as OWNERSHIP_ROLES,
)
from .types import (
    validate_ownership_metadata as validate_ownership_metadata,
)


class OwnershipRole(StrEnum):
    """Architectural ownership role of a repository within a multi-repo ecosystem."""

    horizontal_platform = "horizontal_platform"
    vertical_domain = "vertical_domain"
    host_app = "host_app"
    tooling = "tooling"
    legacy_frozen = "legacy_frozen"
    external_mirror = "external_mirror"


class OwnershipInvariant(StrEnum):
    """Identifier for each deterministic ecosystem-ownership invariant."""

    EO1 = "EO-1"
    EO2 = "EO-2"
    EO3 = "EO-3"
    EO4 = "EO-4"
    EO5 = "EO-5"


class FindingSeverity(StrEnum):
    """Severity level for an ecosystem-ownership finding."""

    critical = "critical"
    high = "high"
    medium = "medium"
    low = "low"


TERMINAL_TASK_STATES: frozenset[str] = frozenset(
    {
        "done",
        "completed",
        "closed",
        "cancelled",
        "canceled",
        "retired",
        "superseded",
        "resolved",
        "settled",
        "parked",
    }
)

DEFAULT_COMMON_WORD_REPOS: frozenset[str] = frozenset(
    {"click", "route", "slots", "metrics", "build", "check", "tests", "docs"}
)

DEFAULT_ARCHIVE_DIR_PARTS: frozenset[str] = frozenset(
    {"originals", "archive", "archives", "frozen", "evidence", "fixtures", "vendor"}
)

_SCOPE_BOUNDARY_KEYS: frozenset[str] = frozenset(
    {
        "declared_summary",
        "domain_id",
        "forbidden_scope_tokens",
        "owns_clis",
        "owns_modalities",
        "owns_schemas",
        "role",
    }
)


def _norm_str_tuple(values: object, *, label: str) -> tuple[str, ...]:
    if values is None:
        return ()
    require(
        isinstance(values, list | tuple),
        f"{label} must be a list of non-empty strings",
    )
    assert isinstance(values, list | tuple)
    out: list[str] = []
    for item in values:
        require(isinstance(item, str) and bool(item.strip()), f"{label} entries must be non-empty")
        out.append(item.strip())
    return tuple(dict.fromkeys(out))


@dataclass(frozen=True)
class ScopeBoundarySpec:
    """Explicit ownership and exclusion boundary for a repository or domain manifest."""

    role: OwnershipRole
    domain_id: str | None = None
    owns_modalities: tuple[str, ...] = ()
    owns_schemas: tuple[str, ...] = ()
    owns_clis: tuple[str, ...] = ()
    forbidden_scope_tokens: tuple[str, ...] = ()
    declared_summary: str = ""

    def validate(self) -> None:
        require(isinstance(self.role, OwnershipRole), f"invalid ownership role: {self.role!r}")
        if self.domain_id is not None:
            require(bool(self.domain_id.strip()), "domain_id must be non-empty when provided")
        for label, seq in (
            ("owns_modalities", self.owns_modalities),
            ("owns_schemas", self.owns_schemas),
            ("owns_clis", self.owns_clis),
            ("forbidden_scope_tokens", self.forbidden_scope_tokens),
        ):
            for tok in seq:
                require(isinstance(tok, str) and bool(tok.strip()), f"{label} contains empty entry")

    def to_dict(self) -> dict[str, Any]:
        return {
            "declared_summary": self.declared_summary,
            "domain_id": self.domain_id,
            "forbidden_scope_tokens": list(self.forbidden_scope_tokens),
            "owns_clis": list(self.owns_clis),
            "owns_modalities": list(self.owns_modalities),
            "owns_schemas": list(self.owns_schemas),
            "role": self.role.value,
        }

    @classmethod
    def from_mapping(
        cls, raw: Mapping[str, Any], *, default_role: str | None = None
    ) -> ScopeBoundarySpec:
        require(isinstance(raw, Mapping), "scope_boundary must be a JSON object")
        unknown = set(raw.keys()) - _SCOPE_BOUNDARY_KEYS
        require(not unknown, f"unknown scope_boundary keys: {sorted(unknown)}")
        role_raw = raw.get("role", default_role)
        require(
            isinstance(role_raw, str) and role_raw in OWNERSHIP_ROLES,
            f"scope_boundary.role must be one of {sorted(OWNERSHIP_ROLES)}",
        )
        assert isinstance(role_raw, str)
        if default_role is not None:
            require(
                role_raw == default_role,
                f"ownership role ({default_role!r}) disagrees with "
                f"scope_boundary.role ({role_raw!r})",
            )
        domain_raw = raw.get("domain_id")
        if domain_raw is not None:
            require(isinstance(domain_raw, str) and bool(domain_raw.strip()), "invalid domain_id")
        summary_raw = raw.get("declared_summary", "")
        require(isinstance(summary_raw, str), "declared_summary must be a string")
        spec = cls(
            role=OwnershipRole(role_raw),
            domain_id=domain_raw.strip() if isinstance(domain_raw, str) else None,
            owns_modalities=_norm_str_tuple(
                raw.get("owns_modalities"), label="owns_modalities"
            ),
            owns_schemas=_norm_str_tuple(raw.get("owns_schemas"), label="owns_schemas"),
            owns_clis=_norm_str_tuple(raw.get("owns_clis"), label="owns_clis"),
            forbidden_scope_tokens=_norm_str_tuple(
                raw.get("forbidden_scope_tokens"), label="forbidden_scope_tokens"
            ),
            declared_summary=summary_raw.strip(),
        )
        spec.validate()
        return spec


@dataclass(frozen=True)
class RepoOwnershipDescriptor:
    """Domain-neutral ownership facts supplied for one repository."""

    repo_id: str
    registered: bool = True
    role: OwnershipRole = OwnershipRole.vertical_domain
    scope_boundary: ScopeBoundarySpec | None = None
    runtime_stacks: tuple[str, ...] = ()
    package_pins: Mapping[str, str] = field(default_factory=dict)
    provenance_sources: tuple[str, ...] = ()
    cli_binaries: tuple[str, ...] = ()
    defined_schemas: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    prod_file_hashes: Mapping[str, str] = field(default_factory=dict)
    hardcoded_vertical_modalities: tuple[str, ...] = ()
    module_paths: tuple[str, ...] = ()

    def validate(self) -> None:
        require(
            isinstance(self.repo_id, str) and bool(self.repo_id.strip()),
            "repo_id must be non-empty",
        )
        require(type(self.registered) is bool, "registered must be a boolean")
        require(isinstance(self.role, OwnershipRole), f"invalid role: {self.role!r}")
        if self.scope_boundary is not None:
            self.scope_boundary.validate()
            require(
                self.scope_boundary.role == self.role,
                f"repo {self.repo_id!r} role ({self.role.value!r}) disagrees with "
                f"scope_boundary.role ({self.scope_boundary.role.value!r})",
            )
        for label, seq in (
            ("runtime_stacks", self.runtime_stacks),
            ("provenance_sources", self.provenance_sources),
            ("cli_binaries", self.cli_binaries),
            ("hardcoded_vertical_modalities", self.hardcoded_vertical_modalities),
            ("module_paths", self.module_paths),
        ):
            require(isinstance(seq, tuple), f"{label} must be a tuple of strings")
            for item in seq:
                require(
                    isinstance(item, str) and bool(item.strip()),
                    f"{label} entries must be non-empty strings",
                )
        for k, v in self.package_pins.items():
            require(
                isinstance(k, str) and bool(k.strip()) and isinstance(v, str) and bool(v.strip()),
                "package_pins keys and values must be non-empty strings",
            )
        for k, vals in self.defined_schemas.items():
            require(
                isinstance(k, str) and bool(k.strip()),
                "defined_schemas keys must be non-empty strings",
            )
            require(
                isinstance(vals, tuple),
                f"defined_schemas[{k!r}] must be a tuple of strings",
            )
            for item in vals:
                require(
                    isinstance(item, str) and bool(item.strip()),
                    f"defined_schemas[{k!r}] entries must be non-empty strings",
                )
        for k, digest in self.prod_file_hashes.items():
            require(
                isinstance(k, str)
                and bool(k.strip())
                and isinstance(digest, str)
                and bool(digest.strip()),
                "prod_file_hashes paths and digests must be non-empty strings",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cli_binaries": sorted(self.cli_binaries),
            "defined_schemas": {k: list(v) for k, v in sorted(self.defined_schemas.items())},
            "hardcoded_vertical_modalities": list(self.hardcoded_vertical_modalities),
            "module_paths": list(self.module_paths),
            "package_pins": dict(sorted(self.package_pins.items())),
            "prod_file_count": len(self.prod_file_hashes),
            "provenance_sources": list(self.provenance_sources),
            "registered": self.registered,
            "repo_id": self.repo_id,
            "role": self.role.value,
            "runtime_stacks": list(self.runtime_stacks),
            "scope_boundary": self.scope_boundary.to_dict() if self.scope_boundary else None,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> RepoOwnershipDescriptor:
        require(isinstance(raw, Mapping), "repo descriptor must be a JSON object")
        repo_id = raw.get("repo_id")
        require(isinstance(repo_id, str) and bool(repo_id.strip()), "repo_id must be non-empty")
        assert isinstance(repo_id, str)
        registered_raw = raw.get("registered", True)
        require(type(registered_raw) is bool, "registered must be a boolean")
        assert type(registered_raw) is bool
        role_raw = raw.get("role", OwnershipRole.vertical_domain.value)
        require(
            isinstance(role_raw, str) and role_raw in OWNERSHIP_ROLES,
            f"invalid role {role_raw!r}",
        )
        assert isinstance(role_raw, str)
        sb_raw = raw.get("scope_boundary")
        if sb_raw is None:
            sb = None
        else:
            require(isinstance(sb_raw, Mapping), "scope_boundary must be a JSON object")
            assert isinstance(sb_raw, Mapping)
            sb = ScopeBoundarySpec.from_mapping(sb_raw, default_role=role_raw)
        pins_raw = raw.get("package_pins")
        if pins_raw is None:
            pins_map: dict[str, str] = {}
        else:
            require(isinstance(pins_raw, Mapping), "package_pins must be a mapping")
            assert isinstance(pins_raw, Mapping)
            pins_map = {}
            for k, v in pins_raw.items():
                require(
                    isinstance(k, str)
                    and bool(k.strip())
                    and isinstance(v, str)
                    and bool(v.strip()),
                    "package_pins keys and values must be non-empty strings",
                )
                pins_map[k.strip()] = v.strip()
        schemas_raw = raw.get("defined_schemas")
        if schemas_raw is None:
            schemas_map: dict[str, tuple[str, ...]] = {}
        else:
            require(isinstance(schemas_raw, Mapping), "defined_schemas must be a mapping")
            assert isinstance(schemas_raw, Mapping)
            schemas_map = {}
            for k, v in schemas_raw.items():
                require(
                    isinstance(k, str) and bool(k.strip()),
                    "defined_schemas keys must be non-empty strings",
                )
                require(
                    isinstance(v, list | tuple),
                    f"defined_schemas[{k!r}] must be a list of strings",
                )
                schemas_map[k.strip()] = _norm_str_tuple(v, label=f"defined_schemas[{k!r}]")
        hashes_raw = raw.get("prod_file_hashes")
        if hashes_raw is None:
            hashes_map: dict[str, str] = {}
        else:
            require(isinstance(hashes_raw, Mapping), "prod_file_hashes must be a mapping")
            assert isinstance(hashes_raw, Mapping)
            hashes_map = {}
            for k, v in hashes_raw.items():
                require(
                    isinstance(k, str)
                    and bool(k.strip())
                    and isinstance(v, str)
                    and bool(v.strip()),
                    "prod_file_hashes paths and digests must be non-empty strings",
                )
                hashes_map[k.strip()] = v.strip()
        stacks_raw = raw.get("runtime_stacks")
        desc = cls(
            repo_id=repo_id.strip(),
            registered=registered_raw,
            role=OwnershipRole(role_raw),
            scope_boundary=sb,
            runtime_stacks=_norm_str_tuple(stacks_raw, label="runtime_stacks"),
            package_pins=pins_map,
            provenance_sources=_norm_str_tuple(
                raw.get("provenance_sources"), label="provenance_sources"
            ),
            cli_binaries=_norm_str_tuple(raw.get("cli_binaries"), label="cli_binaries"),
            defined_schemas=schemas_map,
            prod_file_hashes=hashes_map,
            hardcoded_vertical_modalities=_norm_str_tuple(
                raw.get("hardcoded_vertical_modalities"),
                label="hardcoded_vertical_modalities",
            ),
            module_paths=_norm_str_tuple(raw.get("module_paths"), label="module_paths"),
        )
        desc.validate()
        return desc


@dataclass(frozen=True)
class TaskTargetRecord:
    """Normalized task record for EO-1 active-target auditing."""

    task_id: str
    namespace: str
    state: str
    target_repos: tuple[str, ...] = ()
    kind: str = "task"
    body_text: str = ""

    def is_terminal(self) -> bool:
        return self.state.strip().lower() in TERMINAL_TASK_STATES

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> TaskTargetRecord:
        require(isinstance(raw, Mapping), "task record must be a JSON object")
        content = raw.get("content")
        inner: Mapping[str, Any] = content if isinstance(content, Mapping) else {}
        tid_raw = (
            raw.get("task_id")
            or raw.get("id")
            or inner.get("task_id")
            or inner.get("id")
        )
        require(
            isinstance(tid_raw, str) and bool(tid_raw.strip()),
            "task record requires non-empty task_id",
        )
        assert isinstance(tid_raw, str)
        tid = tid_raw.strip()

        ns_raw = raw.get("namespace") if "namespace" in raw else inner.get("namespace", "default")
        require(isinstance(ns_raw, str), "task namespace must be a string")
        assert isinstance(ns_raw, str)
        ns = ns_raw.strip() or "default"

        state_raw: Any = None
        for source in (raw, inner):
            for key in ("effective_state", "state", "status"):
                if source.get(key) is not None:
                    state_raw = source[key]
                    break
            if state_raw is not None:
                break
        if state_raw is None:
            state = "open"
        else:
            require(
                isinstance(state_raw, str) and bool(state_raw.strip()),
                "task state must be a non-empty string",
            )
            assert isinstance(state_raw, str)
            state = state_raw.strip()

        raw_targets = (
            raw.get("target_repos") if "target_repos" in raw else inner.get("target_repos")
        )
        targets_list = list(_norm_str_tuple(raw_targets, label="target_repos"))

        tags_raw = raw.get("tags") if "tags" in raw else inner.get("tags")
        if tags_raw is not None:
            for tag in _norm_str_tuple(tags_raw, label="tags"):
                if tag.startswith("repo:") and len(tag) > 5:
                    repo_name = tag[5:].strip()
                    if repo_name and repo_name not in targets_list:
                        targets_list.append(repo_name)

        kind_raw = raw.get("kind") if "kind" in raw else inner.get("kind", "task")
        require(isinstance(kind_raw, str), "task kind must be a string")
        assert isinstance(kind_raw, str)

        body_raw = raw.get("body_text")
        if body_raw is None:
            if "body_text" in inner:
                body_raw = inner["body_text"]
            else:
                parts = [
                    p
                    for p in (inner.get("title"), inner.get("description"))
                    if isinstance(p, str) and p.strip()
                ]
                body_raw = "\n".join(parts)
        require(isinstance(body_raw, str), "task body_text must be a string")
        assert isinstance(body_raw, str)

        return cls(
            task_id=tid,
            namespace=ns,
            state=state,
            target_repos=tuple(targets_list),
            kind=kind_raw.strip(),
            body_text=body_raw,
        )


@dataclass(frozen=True)
class OwnershipFinding:
    """Single deterministic ecosystem-ownership violation."""

    invariant: OwnershipInvariant
    severity: FindingSeverity
    subject: str
    repos: tuple[str, ...]
    message: str
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence": dict(sorted(self.evidence.items())),
            "invariant": self.invariant.value,
            "message": self.message,
            "repos": list(self.repos),
            "severity": self.severity.value,
            "subject": self.subject,
        }


def _match_task_to_repo(
    task: TaskTargetRecord,
    repo_id: str,
    common_words: frozenset[str],
) -> bool:
    if repo_id in task.target_repos:
        return True
    if not task.body_text:
        return False
    if len(repo_id) < 6 or repo_id.lower() in common_words:
        pat = re.compile(
            rf'(?:projects[/\\]|repo[:=\s"]+){re.escape(repo_id)}(?![a-zA-Z0-9_-])',
            re.IGNORECASE,
        )
        return pat.search(task.body_text) is not None
    pat = re.compile(rf"(?<![a-zA-Z0-9_-]){re.escape(repo_id)}(?![a-zA-Z0-9_-])")
    return pat.search(task.body_text) is not None


def check_eo1_unregistered_and_legacy(
    repos: Sequence[RepoOwnershipDescriptor],
    tasks: Sequence[TaskTargetRecord],
    *,
    common_word_exclusions: frozenset[str] = DEFAULT_COMMON_WORD_REPOS,
) -> list[OwnershipFinding]:
    """EO-1: Detect active non-terminal tasks targeting legacy-frozen or unregistered repos."""
    active_tasks = [t for t in tasks if not t.is_terminal()]
    known_repo_ids = {r.repo_id for r in repos}
    findings: list[OwnershipFinding] = []
    for repo in sorted(repos, key=lambda r: r.repo_id):
        if repo.role == OwnershipRole.external_mirror:
            continue
        matched = sorted(
            {
                f"{t.namespace}:{t.task_id}"
                for t in active_tasks
                if _match_task_to_repo(t, repo.repo_id, common_word_exclusions)
            }
        )
        if repo.role == OwnershipRole.legacy_frozen and matched:
            findings.append(
                OwnershipFinding(
                    invariant=OwnershipInvariant.EO1,
                    severity=FindingSeverity.critical,
                    subject=repo.repo_id,
                    repos=(repo.repo_id,),
                    message=(
                        f"Legacy-frozen repository {repo.repo_id!r} is still targeted by "
                        f"{len(matched)} active non-terminal task(s)."
                    ),
                    evidence={"open_task_count": len(matched), "sample_tasks": matched[:10]},
                )
            )
        elif not repo.registered and matched:
            findings.append(
                OwnershipFinding(
                    invariant=OwnershipInvariant.EO1,
                    severity=FindingSeverity.high,
                    subject=repo.repo_id,
                    repos=(repo.repo_id,),
                    message=(
                        f"Unregistered repository {repo.repo_id!r} has {len(matched)} active "
                        "non-terminal task(s); register it in the ecosystem catalog or freeze it."
                    ),
                    evidence={"open_task_count": len(matched), "sample_tasks": matched[:10]},
                )
            )

    unknown_targets: dict[str, set[str]] = defaultdict(set)
    for task in active_tasks:
        label = f"{task.namespace}:{task.task_id}"
        for target_repo in task.target_repos:
            if target_repo not in known_repo_ids:
                unknown_targets[target_repo].add(label)
    for target_repo, task_labels in sorted(unknown_targets.items()):
        matched_unknown = sorted(task_labels)
        findings.append(
            OwnershipFinding(
                invariant=OwnershipInvariant.EO1,
                severity=FindingSeverity.high,
                subject=target_repo,
                repos=(target_repo,),
                message=(
                    f"Undescribed repository {target_repo!r} has {len(matched_unknown)} active "
                    "non-terminal task(s) with no registered descriptor."
                ),
                evidence={
                    "open_task_count": len(matched_unknown),
                    "sample_tasks": matched_unknown[:10],
                },
            )
        )
    return findings


def _is_archive_path(rel_path: str) -> bool:
    parts = {p.lower() for p in PurePosixPath(rel_path.replace("\\", "/")).parts}
    return bool(parts & DEFAULT_ARCHIVE_DIR_PARTS)


def check_eo2_duplication_and_stack_drift(
    repos: Sequence[RepoOwnershipDescriptor],
) -> list[OwnershipFinding]:
    """EO-2: Detect vendored copies, duplicate prod files, competing stacks, and pin skew."""
    findings: list[OwnershipFinding] = []
    active_repos = [r for r in repos if r.role != OwnershipRole.external_mirror]

    for repo in sorted(active_repos, key=lambda r: r.repo_id):
        for src in sorted(repo.provenance_sources):
            findings.append(
                OwnershipFinding(
                    invariant=OwnershipInvariant.EO2,
                    severity=FindingSeverity.high,
                    subject=f"{repo.repo_id}<-{src}",
                    repos=(repo.repo_id, src),
                    message=(
                        f"Repository {repo.repo_id!r} carries a vendored provenance copy "
                        f"from {src!r} instead of depending on a published contract."
                    ),
                    evidence={"source_repo": src, "target_repo": repo.repo_id},
                )
            )

    by_hash: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for repo in active_repos:
        for rel_path, digest in repo.prod_file_hashes.items():
            if _is_archive_path(rel_path):
                continue
            by_hash[digest].append((repo.repo_id, rel_path))
    dup_pairs: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for digest, locs in sorted(by_hash.items()):
        owner_repos = tuple(sorted({r for r, _ in locs}))
        if len(owner_repos) >= 2:
            sample = ", ".join(f"{r}:{p}" for r, p in sorted(locs)[:4])
            dup_pairs[owner_repos].append(f"{digest[:12]}({sample})")
    for pair, items in sorted(dup_pairs.items()):
        findings.append(
            OwnershipFinding(
                invariant=OwnershipInvariant.EO2,
                severity=FindingSeverity.medium,
                subject="::".join(pair),
                repos=pair,
                message=(
                    f"Cross-repo duplicate production files ({len(items)}) shared between "
                    f"{', '.join(pair)}."
                ),
                evidence={"duplicate_count": len(items), "samples": items[:8]},
            )
        )

    pkg_pins: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for repo in active_repos:
        for pkg_name, pin_val in repo.package_pins.items():
            pkg_pins[pkg_name][pin_val].append(repo.repo_id)
    for pkg_name, pin_map in sorted(pkg_pins.items()):
        if len(pin_map) >= 2:
            involved = tuple(sorted({r for rs in pin_map.values() for r in rs}))
            findings.append(
                OwnershipFinding(
                    invariant=OwnershipInvariant.EO2,
                    severity=FindingSeverity.high,
                    subject=pkg_name,
                    repos=involved,
                    message=(
                        f"Package {pkg_name!r} has {len(pin_map)} divergent pins across "
                        f"active consumers ({', '.join(involved)})."
                    ),
                    evidence={"pins": {k: sorted(v) for k, v in sorted(pin_map.items())}},
                )
            )

    stack_to_repos: dict[str, list[str]] = defaultdict(list)
    for repo in active_repos:
        if repo.role in (OwnershipRole.host_app, OwnershipRole.legacy_frozen):
            for stack in repo.runtime_stacks:
                stack_to_repos[stack.lower()].append(repo.repo_id)
    if len(stack_to_repos) >= 2:
        involved = tuple(sorted({r for rs in stack_to_repos.values() for r in rs}))
        findings.append(
            OwnershipFinding(
                invariant=OwnershipInvariant.EO2,
                severity=FindingSeverity.high,
                subject="runtime-stack-split",
                repos=involved,
                message=(
                    f"Competing runtime stacks detected across host surfaces: "
                    f"{', '.join(sorted(stack_to_repos.keys()))}."
                ),
                evidence={"stacks": {k: sorted(v) for k, v in sorted(stack_to_repos.items())}},
            )
        )
    return findings


def check_eo3_horizontal_vertical_leaks(
    repos: Sequence[RepoOwnershipDescriptor],
    *,
    min_closed_modalities: int = 3,
) -> list[OwnershipFinding]:
    """EO-3: Detect horizontal platform repos hardcoding closed vertical domain enumerations."""
    require(min_closed_modalities >= 1, "min_closed_modalities must be >= 1")
    findings: list[OwnershipFinding] = []
    for repo in sorted(repos, key=lambda r: r.repo_id):
        if repo.role != OwnershipRole.horizontal_platform:
            continue
        leaked = tuple(sorted(set(repo.hardcoded_vertical_modalities)))
        if len(leaked) >= min_closed_modalities:
            findings.append(
                OwnershipFinding(
                    invariant=OwnershipInvariant.EO3,
                    severity=FindingSeverity.high,
                    subject=repo.repo_id,
                    repos=(repo.repo_id,),
                    message=(
                        f"Horizontal platform repo {repo.repo_id!r} hardcodes {len(leaked)} "
                        "closed vertical domain modalities instead of an open plugin registry."
                    ),
                    evidence={"hardcoded_modalities": list(leaked)},
                )
            )
    return findings


def check_eo4_split_source_of_truth(
    repos: Sequence[RepoOwnershipDescriptor],
) -> list[OwnershipFinding]:
    """EO-4: Detect duplicate canonical CLI binaries and split or enum-divergent schema IDs."""
    findings: list[OwnershipFinding] = []
    active_repos = [r for r in repos if r.role != OwnershipRole.external_mirror]

    cli_owners: dict[str, list[str]] = defaultdict(list)
    for repo in active_repos:
        for bin_name in repo.cli_binaries:
            cli_owners[bin_name].append(repo.repo_id)
    for bin_name, owners in sorted(cli_owners.items()):
        uniq = tuple(sorted(set(owners)))
        if len(uniq) >= 2:
            findings.append(
                OwnershipFinding(
                    invariant=OwnershipInvariant.EO4,
                    severity=FindingSeverity.high,
                    subject=f"cli:{bin_name}",
                    repos=uniq,
                    message=(
                        f"CLI binary {bin_name!r} has duplicate canonical owners: "
                        f"{', '.join(uniq)}."
                    ),
                    evidence={"binary": bin_name, "owners": list(uniq)},
                )
            )

    schema_defs: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
    for repo in active_repos:
        for schema_id, enum_vals in repo.defined_schemas.items():
            schema_defs[schema_id][repo.repo_id] = tuple(sorted(set(enum_vals)))
    for schema_id, by_repo in sorted(schema_defs.items()):
        if len(by_repo) < 2:
            continue
        schema_owners = tuple(sorted(by_repo.keys()))
        non_empty_enums = {v for v in by_repo.values() if v}
        if len(non_empty_enums) >= 2:
            findings.append(
                OwnershipFinding(
                    invariant=OwnershipInvariant.EO4,
                    severity=FindingSeverity.critical,
                    subject=f"schema:{schema_id}",
                    repos=schema_owners,
                    message=(
                        f"Schema {schema_id!r} has INCOMPATIBLE enum vocabularies across "
                        f"{', '.join(schema_owners)}."
                    ),
                    evidence={
                        "enum_by_repo": {r: list(v) for r, v in sorted(by_repo.items())},
                        "schema_id": schema_id,
                    },
                )
            )
        else:
            findings.append(
                OwnershipFinding(
                    invariant=OwnershipInvariant.EO4,
                    severity=FindingSeverity.medium,
                    subject=f"schema:{schema_id}",
                    repos=schema_owners,
                    message=(
                        f"Schema {schema_id!r} is defined in {len(schema_owners)} repos "
                        f"({', '.join(schema_owners)}); designate one canonical owner."
                    ),
                    evidence={"owners": list(schema_owners), "schema_id": schema_id},
                )
            )
    return findings


def check_eo5_scope_drift(
    repos: Sequence[RepoOwnershipDescriptor],
) -> list[OwnershipFinding]:
    """EO-5: Detect declared scope_boundary vs. actual module contents drift."""
    findings: list[OwnershipFinding] = []
    for repo in sorted(repos, key=lambda r: r.repo_id):
        sb = repo.scope_boundary
        if sb is None or not sb.forbidden_scope_tokens:
            continue
        hits: list[dict[str, str]] = []
        lowered_tokens = [tok.lower() for tok in sb.forbidden_scope_tokens]
        for mod_path in sorted(repo.module_paths):
            norm_path = mod_path.replace("\\", "/").lower()
            for tok in lowered_tokens:
                if tok in norm_path:
                    hits.append({"module": mod_path, "forbidden_token": tok})
                    break
        if hits:
            findings.append(
                OwnershipFinding(
                    invariant=OwnershipInvariant.EO5,
                    severity=FindingSeverity.high,
                    subject=repo.repo_id,
                    repos=(repo.repo_id,),
                    message=(
                        f"Repository {repo.repo_id!r} contains {len(hits)} module(s) outside "
                        "its declared scope_boundary."
                    ),
                    evidence={
                        "declared_summary": sb.declared_summary,
                        "drift_count": len(hits),
                        "samples": hits[:12],
                    },
                )
            )
    return findings


def evaluate_ecosystem_ownership(
    repos: Sequence[RepoOwnershipDescriptor],
    tasks: Sequence[TaskTargetRecord] = (),
    *,
    min_closed_modalities: int = 3,
    common_word_exclusions: frozenset[str] = DEFAULT_COMMON_WORD_REPOS,
) -> dict[str, Any]:
    """Run all five deterministic EO-1..EO-5 checks and emit a sealed receipt."""
    seen_repo_ids: set[str] = set()
    for repo in repos:
        repo.validate()
        require(
            repo.repo_id not in seen_repo_ids,
            f"duplicate repo_id {repo.repo_id!r} in ecosystem ownership descriptors",
        )
        seen_repo_ids.add(repo.repo_id)

    findings: list[OwnershipFinding] = [
        *check_eo1_unregistered_and_legacy(
            repos, tasks, common_word_exclusions=common_word_exclusions
        ),
        *check_eo2_duplication_and_stack_drift(repos),
        *check_eo3_horizontal_vertical_leaks(repos, min_closed_modalities=min_closed_modalities),
        *check_eo4_split_source_of_truth(repos),
        *check_eo5_scope_drift(repos),
    ]

    by_inv: dict[str, int] = {inv.value: 0 for inv in OwnershipInvariant}
    by_sev: dict[str, int] = {sev.value: 0 for sev in FindingSeverity}
    for f in findings:
        by_inv[f.invariant.value] += 1
        by_sev[f.severity.value] += 1

    return seal_document(
        {
            "counts_by_invariant": by_inv,
            "counts_by_severity": by_sev,
            "finding_count": len(findings),
            "findings": [f.to_dict() for f in findings],
            "passed": len(findings) == 0,
            "repos_audited": len(repos),
            "schema": ECOSYSTEM_OWNERSHIP_SCHEMA,
            "tasks_audited": len(tasks),
        }
    )


@runtime_checkable
class RepoOwnershipExtractor(Protocol):
    """Open plugin protocol for domain/tooling scanners that extract repo ownership descriptors."""

    def extract_repo(self, repo_root: Path) -> RepoOwnershipDescriptor: ...


class OwnershipExtractorRegistry:
    """Deprecated view over `ports.registry.ProviderRegistry` for capability `ownership-extractor`.

    Kept so existing callers keep working. Extractors registered here are stored in the
    canonical registry under `(key, "ownership-extractor", "ecosystem-ownership/1", "1")`.
    """

    def __init__(self, registry: ports.ProviderRegistry | None = None) -> None:
        self._registry = registry if registry is not None else ports.ProviderRegistry()

    @property
    def provider_registry(self) -> ports.ProviderRegistry:
        return self._registry

    @staticmethod
    def _descriptor(key: str) -> contracts.ProviderDescriptor:
        return contracts.ProviderDescriptor(
            key, contracts.registration.OWNERSHIP_EXTRACTOR, ECOSYSTEM_OWNERSHIP_SCHEMA, "1"
        )

    def register(
        self,
        key: str,
        extractor: RepoOwnershipExtractor,
        *,
        overwrite: bool = False,
    ) -> None:
        norm = key.strip().lower()
        require(bool(norm), "extractor registration key must be non-empty")
        require(
            isinstance(extractor, RepoOwnershipExtractor),
            f"extractor for {norm!r} must implement RepoOwnershipExtractor.extract_repo(...)",
        )
        self._registry.register(self._descriptor(norm), extractor, overwrite=overwrite)

    def get(self, key: str) -> RepoOwnershipExtractor:
        norm = key.strip().lower()
        entry = self._registry.find(
            norm,
            contracts.registration.OWNERSHIP_EXTRACTOR,
            protocol=ECOSYSTEM_OWNERSHIP_SCHEMA,
            edition="1",
        )
        if entry is None:
            raise DomainSdkError(
                f"no ownership extractor registered for {norm!r}; "
                f"available={list(self.registered_keys())}"
            )
        extractor: RepoOwnershipExtractor = entry.provider
        return extractor

    def registered_keys(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    entry.descriptor.provider_id
                    for entry in self._registry.entries(contracts.registration.OWNERSHIP_EXTRACTOR)
                    if entry.descriptor.protocol == ECOSYSTEM_OWNERSHIP_SCHEMA
                    and entry.descriptor.edition == "1"
                }
            )
        )


_DEFAULT_OWNERSHIP_REGISTRY = OwnershipExtractorRegistry(ports.default_registry())


def register_ownership_extractor(
    key: str,
    extractor: RepoOwnershipExtractor,
    *,
    overwrite: bool = False,
) -> None:
    """Register a `RepoOwnershipExtractor` on the default process registry."""
    _DEFAULT_OWNERSHIP_REGISTRY.register(key, extractor, overwrite=overwrite)


def get_default_ownership_extractor_registry() -> OwnershipExtractorRegistry:
    """Deprecated: return the process-wide view over `ports.registry.default_registry()`."""
    return _DEFAULT_OWNERSHIP_REGISTRY
