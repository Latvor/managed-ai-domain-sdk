"""`PlanCompilerPort`: the interface plan backends implement in their own repositories.

The SDK ships no compiler. It owns the `managed-ai-plan-ir/1` contract, this protocol and
the selection rule: a plan compiles on exactly one backend whose declared operation
families cover every step, or it is refused. Plans that mix families owned by different
backends are refused with `mixed-backend`; there is no implicit translation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any, Protocol, runtime_checkable

from ..contracts.plan import CompiledEnvelope, PlanIR, PlanRefused, parse_compiler_ref


@runtime_checkable
class PlanCompilerPort(Protocol):
    backend_id: str
    """`<name>/<major>`, for example `"example-backend/1"`."""
    edition: str
    """Edition named by bindings as `<backend_id>@<edition>`."""
    manifest_digest: str
    """sha256 of the backend manifest (operations, schemas, policy)."""
    families: frozenset[str]
    """Operation families this backend owns, such as `"graph."` or `"tool:"`."""

    def accepts(self, ir: PlanIR) -> bool: ...

    def compile(
        self,
        ir: PlanIR,
        *,
        registration: Mapping[str, Any] | None = None,
        resolve: Callable[[str], Any] | None = None,
    ) -> CompiledEnvelope:
        """Return one envelope or raise `PlanRefused(step, code)` from the shared catalog."""
        ...


def format_compiler_ref(compiler: PlanCompilerPort) -> str:
    return f"{compiler.backend_id}@{compiler.edition}"


def select_compiler(
    ir: PlanIR,
    compilers: Iterable[PlanCompilerPort],
    *,
    compiler_ref: str | None = None,
) -> PlanCompilerPort:
    """Return the single backend that owns every operation family in `ir`, or refuse.

    `compiler_ref` (`<backend_id>@<edition>`, from `binding.ports.propose.compiler`) pins
    the backend; an edition mismatch is refused with `adapter-edition`.
    """
    ir.validate()
    families = ir.families()
    candidates = list(compilers)
    owners: dict[str, set[str]] = {}
    for compiler in candidates:
        for family in compiler.families:
            owners.setdefault(family, set()).add(compiler.backend_id)

    unowned = sorted(family for family in families if family not in owners)
    if unowned:
        raise PlanRefused("plan", "identity-or-op", f"no registered backend owns {unowned}")

    covering = [compiler for compiler in candidates if families <= compiler.families]
    if not covering:
        split = {family: sorted(owners[family]) for family in sorted(families)}
        raise PlanRefused("plan", "mixed-backend", f"operation families span backends {split}")

    if compiler_ref is not None:
        backend_id, edition = parse_compiler_ref(compiler_ref)
        named = [compiler for compiler in candidates if compiler.backend_id == backend_id]
        if not named:
            raise PlanRefused(
                "plan", "adapter-edition", f"backend {backend_id!r} is not registered"
            )
        pinned = [compiler for compiler in named if compiler.edition == edition]
        if not pinned:
            have = sorted(compiler.edition for compiler in named)
            raise PlanRefused(
                "plan",
                "adapter-edition",
                f"backend {backend_id!r} edition {edition!r} is not registered; have {have}",
            )
        covering = [compiler for compiler in pinned if families <= compiler.families]
        if not covering:
            raise PlanRefused(
                "plan",
                "mixed-backend",
                f"pinned backend {backend_id!r} does not own {sorted(families)}",
            )

    if len(covering) != 1:
        refs = sorted(f"{c.backend_id}@{c.edition}" for c in covering)
        raise PlanRefused(
            "plan",
            "mixed-backend",
            f"ambiguous backends {refs}; pin one with the binding's compiler",
        )
    chosen = covering[0]
    if not chosen.accepts(ir):
        raise PlanRefused(
            "plan",
            "unsupported-operand",
            f"backend {chosen.backend_id!r} does not accept this plan",
        )
    return chosen
