"""Open incidence registry and lossless expansion into local bipartite postings."""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..types import DomainSdkError
from ..types import sha256_bytes as sha

MAX_POSTINGS_PER_KEY = 4096
MAX_VALUE = 2 << 20
EDITION = ("namespace", "id", "version", "revision", "envelope_sha256", "raw_stored_sha256")
type Document = dict[str, Any]
type Resolve = Callable[[str, str], Any]
type Posting = tuple[bytes, int, int, Any, list[Any]]

_FORBIDDEN_ASSERTION_TARGET_EXACT = frozenset(
    {
        "graph-flow-barriers",
        "graph-flow-barrier-proposal",
        "graph-flow-signals",
        "codegraph-main-manifest",
        "codegraph-manifest",
        "mv-main-manifest",
        "module-heads-main-manifest",
        "health-witness",
        "graph-health-witness",
        "claim-health",
        "aisb-discovery-residual-witness",
        "media-rendered-readback",
        "infra-ops-witness",
        "study-health",
        "research-study-health",
    }
)
_FORBIDDEN_ASSERTION_TARGET_RE = re.compile(
    r"(?:^|-|/)(?:codegraph-main-manifest|mv-main-manifest|health-witness|residual-witness|claim-health|rendered-readback|infra-ops-witness|study-health|incidence-premise|incidence-operand|incidence-model|incidence-policy)(?:$|-|/)"
)


def _normalize_target_id(value: str) -> str:
    cleaned = value.strip()
    if ":" in cleaned:
        cleaned = cleaned.rsplit(":", 1)[-1]
    if cleaned.startswith("records/"):
        cleaned = cleaned.removeprefix("records/")
    return cleaned.lower()


def is_forbidden_assertion_target(target_id: str, target_kind: str | None = None) -> bool:
    """Forbid domain semantic assertions from citing witnesses, barriers, manifests, or stubs."""
    if isinstance(target_kind, str) and target_kind.strip():
        norm_kind = _normalize_target_id(target_kind)
        if (
            norm_kind in _FORBIDDEN_ASSERTION_TARGET_EXACT
            or _FORBIDDEN_ASSERTION_TARGET_RE.search(norm_kind)
        ):
            return True
    if isinstance(target_id, str) and target_id.strip():
        norm_id = _normalize_target_id(target_id)
        if norm_id.startswith("mod-"):
            return False
        if norm_id in _FORBIDDEN_ASSERTION_TARGET_EXACT or _FORBIDDEN_ASSERTION_TARGET_RE.search(
            norm_id
        ):
            return True
    return False


def _record_kind(entry: Any) -> str | None:
    if entry is None:
        return None
    raw = getattr(entry, "value", None)
    if not isinstance(raw, (bytes, bytearray, str)):
        return None
    try:
        doc = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if isinstance(doc, dict):
        kind = doc.get("kind")
        return kind if isinstance(kind, str) else None
    return None


def forbidden_assertion_targets(
    row: Mapping[str, Any],
    resolve: Resolve | None = None,
    *,
    default_namespace: str | None = None,
) -> list[str]:
    """Return all circular/forbidden target identifiers found in an assertion's basis or relations."""
    hits: list[str] = []
    checked: dict[tuple[str, str], str | None] = {}

    def _kind_for(ns: str | None, ident: str) -> str | None:
        if resolve is None or not ns:
            return None
        key = (ns, ident)
        if key not in checked:
            checked[key] = _record_kind(resolve(ns, "records/" + ident))
        return checked[key]

    basis = row.get("basis")
    if isinstance(basis, (list, tuple)):
        for pin in basis:
            if not isinstance(pin, Mapping):
                continue
            ident = pin.get("id")
            ns = pin.get("namespace") if isinstance(pin.get("namespace"), str) else default_namespace
            if not isinstance(ident, str) or not ident.strip():
                continue
            if is_forbidden_assertion_target(ident):
                hits.append(f"basis:{ident}")
                continue
            kind = _kind_for(ns, ident)
            if is_forbidden_assertion_target(ident, kind):
                hits.append(f"basis:{ident}({kind})")

    relations = row.get("relations")
    if isinstance(relations, (list, tuple)):
        for rel in relations:
            if not isinstance(rel, Mapping):
                continue
            target = rel.get("target")
            if not isinstance(target, str) or not target.strip():
                continue
            if is_forbidden_assertion_target(target):
                hits.append(f"relation:{target}")
                continue
            if ":" in target:
                r_ns, r_id = target.split(":", 1)
            else:
                r_ns, r_id = default_namespace, target
            r_id = r_id.removeprefix("records/")
            kind = _kind_for(r_ns, r_id)
            if is_forbidden_assertion_target(r_id, kind):
                hits.append(f"relation:{target}({kind})")
    return hits


def require_non_circular_assertion(
    row: Mapping[str, Any],
    resolve: Resolve | None = None,
    *,
    default_namespace: str | None = None,
) -> None:
    """Fail closed if an assertion cites health witnesses, barriers, manifests, or synthetic stubs."""
    hits = forbidden_assertion_targets(row, resolve, default_namespace=default_namespace)
    require(not hits, f"circular or forbidden assertion target: {', '.join(hits)}")


@dataclass(frozen=True)
class Pack:
    """Pack-owned vocabulary and admission rules for a dedicated derived key prefix.

    verify(row, resolve) must raise on invalid semantics, including mismatched
    relations and pins. groups(row) supplies ordered groups after admission.
    The decoder identifies the projection rules, including synthetic groups.
    Change it when those rules change. No index names or roles are implicit.
    """

    prefix: str
    wire: str
    decoder: str
    groups: Callable[[Document], Iterable[Document]]
    verify: Callable[[Document, Resolve], object]
    required_indexes: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        require(
            text(self.prefix)
            and self.prefix.endswith("/")
            and not self.prefix.startswith(("/", "records/"))
            and ".." not in self.prefix,
            "invalid derived prefix",
        )
        require(text(self.wire) and text(self.decoder), "missing registry codec")
        require(callable(self.verify), "missing pack verifier")
        if not getattr(self.verify, "_sdk_anti_circularity_wrapped", False):
            inner = self.verify

            def _guarded_verify(row: Document, resolve: Resolve) -> object:
                require_non_circular_assertion(row, resolve)
                return inner(row, resolve)

            _guarded_verify._sdk_anti_circularity_wrapped = True  # type: ignore[attr-defined]
            object.__setattr__(self, "verify", _guarded_verify)


def require(condition: object, message: str) -> None:
    if not condition:
        raise DomainSdkError(message)


def positive(value: object) -> bool:
    return type(value) is int and value > 0


def text(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def encode(value: object) -> bytes:
    """Match the native record wire, including UTF-8 and the final newline."""
    return (
        json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")


def digest(value: object) -> str:
    return sha(encode(value))


def registry_indexes(
    registry: Document, namespace: str, pack: Pack
) -> tuple[dict[str, Document], list[str]]:
    """Select the local partition and report optional, undecodable entries explicitly."""
    require(
        positive(registry.get("edition"))
        and text(registry.get("provenance"))
        and isinstance(registry.get("entries"), list),
        "invalid registry",
    )
    supported: dict[str, Document] = {}
    uncovered: list[str] = []
    seen: set[str] = set()
    for item in registry["entries"]:
        require(
            isinstance(item, dict)
            and {
                "predecessor",
                "retirement",
                "wire",
                "decoder",
                "index_id",
                "owner_namespaces",
                "shards",
                "required_uses",
            }
            <= item.keys(),
            "incomplete registry",
        )
        name = item["index_id"]
        require(
            text(name) and name not in seen and positive(item.get("edition")), "registry conflict"
        )
        seen.add(name)
        for field in ("shards", "owner_namespaces"):
            roster = item[field]
            require(
                isinstance(roster, list)
                and roster
                and all(map(text, roster))
                and len(set(roster)) == len(roster),
                "invalid shard roster",
            )
        require(
            text(item.get("semantics"))
            and text(item.get("access_policy"))
            and item.get("coverage")
            and isinstance(item["required_uses"], list)
            and set(item["shards"]) == set(item["owner_namespaces"]),
            "unaccounted shard",
        )
        if (
            item["wire"] != pack.wire
            or item["decoder"] != pack.decoder
            or item["retirement"] is not None
        ):
            require(
                not item["required_uses"] and name not in pack.required_indexes,
                "unknown required index",
            )
            uncovered.append(name)
        elif namespace in item["owner_namespaces"]:
            supported[name] = item
    require(pack.required_indexes <= supported.keys(), "missing required registry entry")
    return supported, uncovered


def catalog_index_specs(
    registry: Mapping[str, Any], namespace: str, pack: Pack | None = None
) -> list[dict[str, str]]:
    """Project an incidence registry into canonical Membus `/v2/catalog/collections` IndexSpecs."""
    if pack is not None:
        supported, _ = registry_indexes(dict(registry), namespace, pack)
        rows = supported.items()
    else:
        require(
            positive(registry.get("edition"))
            and text(registry.get("provenance"))
            and isinstance(registry.get("entries"), list),
            "invalid registry",
        )
        seen: set[str] = set()
        selected: dict[str, Document] = {}
        for item in registry["entries"]:
            require(isinstance(item, Mapping), "incomplete registry")
            name = item.get("index_id")
            semantics = item.get("semantics")
            owners = item.get("owner_namespaces")
            require(
                text(name)
                and name not in seen
                and positive(item.get("edition"))
                and text(semantics)
                and isinstance(owners, list)
                and bool(owners)
                and all(map(text, owners)),
                "invalid registry entry",
            )
            seen.add(name)
            if item.get("retirement") is None and namespace in owners:
                selected[name] = dict(item)
        rows = selected.items()
    return [
        {"index_id": name, "kind": "Graph", "description": str(entry["semantics"])}
        for name, entry in sorted(rows)
    ]


def ensure_catalog_indexes(
    store: Any, namespace: str, specs: Sequence[Mapping[str, Any]]
) -> dict[str, Any] | None:
    """Register canonical index specs additively in Membus's collection catalog."""
    require(text(namespace), "invalid namespace")
    require(bool(specs), "declared indexes must not be empty")
    normalized: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw in specs:
        require(isinstance(raw, Mapping), "invalid index spec")
        index_id = raw.get("index_id")
        kind = raw.get("kind", "Graph")
        description = raw.get("description")
        require(
            text(index_id)
            and "*" not in index_id
            and not any(c.isspace() or ord(c) < 32 for c in index_id)
            and index_id not in seen
            and kind in ("Graph", "Ordered")
            and text(description)
            and len(description.encode("utf-8")) <= 1024,
            "invalid index spec",
        )
        seen.add(index_id)
        normalized.append({"index_id": index_id, "kind": str(kind), "description": description})

    if hasattr(store, "declare_indexes"):
        return dict(store.declare_indexes(namespace, normalized))
    if not (hasattr(store, "get_collection") and hasattr(store, "register_collection")):
        return None
    current = store.get_collection(namespace)
    if current is None:
        return None
    existing = list(current.get("declared_indexes") or ())
    by_id = {str(item["index_id"]): dict(item) for item in existing if isinstance(item, Mapping)}
    changed = False
    for spec in normalized:
        prior = by_id.get(spec["index_id"])
        if prior is not None:
            require(
                prior.get("kind") == spec["kind"]
                and prior.get("description") == spec["description"],
                f"conflicting declared index: {spec['index_id']}",
            )
        else:
            existing.append(spec)
            by_id[spec["index_id"]] = spec
            changed = True
    if not changed:
        return dict(current)
    schema_raw = current.get("schema_bytes", "")
    schema_bytes = (
        base64.b64decode(schema_raw)
        if isinstance(schema_raw, str)
        else bytes(schema_raw)
    )
    ver = int(current["schema_version"])
    return dict(
        store.register_collection(
            namespace,
            schema_version=ver + 1,
            schema_bytes=schema_bytes,
            store_profile=str(current.get("store_profile", "Mixed")),
            expected_version=ver,
            declared_indexes=existing,
        )
    )


def _record(entry: Any, publication: Any) -> tuple[Document, list[Any]]:
    require(
        entry and entry.visibility == "Public" and len(entry.value) <= MAX_VALUE,
        "owner unavailable or oversized",
    )
    row = publication.native_record(entry.value)
    require(
        row.get("visibility", "Public") == "Public"
        and entry.key == "records/" + row["id"]
        and row["active"] is True
        and positive(entry.version)
        and positive(row["revision"]),
        "inactive or mismatched owner",
    )
    return row, [
        entry.namespace,
        row["id"],
        entry.version,
        row["revision"],
        row["sha256"],
        sha(entry.value),
    ]


def occurrence(entry: Any, publication: Any) -> list[Any]:
    """Bind an accessible native envelope to both its logical and stored edition."""
    return _record(entry, publication)[1]


def _extent(row: Any, locator: str) -> None:
    """Check a content pointer without conflating missing values with JSON null."""
    require(
        isinstance(locator, str) and (locator == "/content" or locator.startswith("/content/")),
        "invalid extent",
    )
    for part in locator[1:].split("/"):
        require(not re.search(r"~(?![01])", part), "invalid pointer escape")
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(row, list):
            require(
                re.fullmatch("0|[1-9][0-9]*", key) and int(key) < len(row), "invalid array index"
            )
            row = row[int(key)]
        else:
            require(isinstance(row, dict) and key in row, "missing extent")
            row = row[key]


def _extras(row: Document, group: Document, slot: Document) -> Document:
    # Preserve the positional wire for plain slots. Add opaque fields without
    # repeating the group's entire slot array on every edge.
    extras = {
        "content": {k: v for k, v in row["content"].items() if k in ("qualifiers", "extensions")},
        "group": {
            k: v for k, v in group.items() if k not in ("index_id", "context", "type", "slots")
        },
        "slot": {
            k: v for k, v in slot.items() if k not in ("role", "ordinal", "polarity", "selector")
        },
    }
    return {key: value for key, value in extras.items() if value}


def _relation_namespace(rel: Any, default_namespace: str) -> str | None:
    if not isinstance(rel, Mapping):
        return None
    target = rel.get("target")
    if not isinstance(target, str) or not target.strip():
        return default_namespace
    if ":" in target:
        return target.split(":", 1)[0].strip()
    return default_namespace


def _pair_relations(home_ns: str, pins: list[Any], relations: list[Any]) -> list[Any]:
    """Pair basis pins with relations, allowing Option-B home-only relations for foreign pins."""
    if len(relations) == len(pins):
        return list(relations)
    local_indices = [
        j for j, pin in enumerate(pins) if isinstance(pin, Mapping) and pin.get("namespace") == home_ns
    ]
    has_foreign = len(local_indices) < len(pins)
    require(has_foreign and len(relations) == len(local_indices), "unpaired citation")
    for rel in relations:
        require(
            _relation_namespace(rel, home_ns) == home_ns,
            "foreign relation in home-only pairing",
        )
    paired: list[Any] = [None] * len(pins)
    for k, j in enumerate(local_indices):
        paired[j] = relations[k]
    return paired


def stream(
    entry: Any, resolve: Resolve, indexes: Mapping[str, Document], publication: Any, pack: Pack
) -> tuple[list[list[Any]], list[Posting]]:
    """Emit one H per ordered group and one H→V posting per slot, including repeats.

    V identifies an exact record edition and extent. Slot metadata retains
    [H, type, k, n, position, role, ordinal, polarity, V, selector, relation,
    pin, context] and an optional map of opaque qualifiers and extensions.
    """
    row, owner = _record(entry, publication)
    # Both the pack and the structural checks must see the same target bytes.
    resolved: dict[tuple[str, str], Any] = {}

    def lookup(namespace: str, key: str) -> Any:
        if (namespace, key) not in resolved:
            resolved[namespace, key] = resolve(namespace, key)
        return resolved[namespace, key]

    require(pack.verify(row, lookup) is not False, "pack verification failed")
    pins, relations = row["basis"], row["relations"]
    require(isinstance(pins, list) and isinstance(relations, list), "unpaired citation")
    paired_relations = _pair_relations(owner[0], pins, relations)
    vertices = []
    for pin in pins:
        coordinate = [pin[k] for k in EDITION]
        target = lookup(pin["namespace"], "records/" + pin["id"])
        document, actual = _record(target, publication)
        require(
            not is_forbidden_assertion_target(pin["id"], document.get("kind")),
            f"circular or forbidden assertion target: {pin['id']}",
        )
        require(encode(actual) == encode(coordinate), "target edition differs")
        _extent(document, pin["locator"])
        vertices.append([coordinate, pin["locator"]])

    records: list[Posting] = []
    inventory: list[list[Any]] = []
    for ordinal, group in enumerate(pack.groups(row)):
        index, context = group["index_id"], group["context"]
        require(index in indexes, "unsupported home index")
        require(text(group["type"]) and isinstance(group["slots"], list), "invalid group")
        _extent(row, context)
        h = [index, owner, ordinal]
        members = []
        for slot in group["slots"]:
            role, number, polarity = (slot[k] for k in ("role", "ordinal", "polarity"))
            require(
                text(role) and text(polarity) and type(number) is int and number >= 0,
                "invalid slot",
            )
            select = slot["selector"]
            require(
                isinstance(select, dict) and ("local" in select) != ("cite" in select),
                "invalid selector",
            )
            if "local" in select:
                _extent(row, select["local"])
                vertex, relation, pin = [owner, select["local"]], None, None
            else:
                j = select["cite"]
                require(type(j) is int and 0 <= j < len(pins), "invalid selector")
                vertex, relation, pin = vertices[j], paired_relations[j], pins[j]
            members.append((role, number, polarity, vertex, select, relation, pin))
        k, n = len({digest(v[3]) for v in members}), len(members)
        require(n >= k >= 3, "binary or padded incidence")
        inventory.append([h, k, n, context])
        src = digest(["H", h]).encode()
        for i, member in enumerate(members):
            v = member[3]
            dst = digest(["V", v])
            meta = [h, group["type"], k, n, i, *member, context]
            if extra := _extras(row, group, group["slots"][i]):
                meta.append(extra)
            edge = publication.GraphEdge(
                index, src, f"inc/{i}".encode(), dst.encode(), encode(meta), inbound_namespace=None
            )
            records.append((index.encode(), ordinal, i, edge, [index, v, dst, h, i]))
    return inventory, sorted(records)
