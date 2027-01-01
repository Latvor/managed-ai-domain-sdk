"""Guarded, disposable posting owners, directory and coverage watermark."""

from __future__ import annotations

import json
import re
from base64 import b64decode
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from secrets import token_hex
from typing import Any, Protocol

from ..types import sha256_bytes as sha
from ..types import strict_json_loads as strict_json
from .model import (
    MAX_POSTINGS_PER_KEY,
    MAX_VALUE,
    Document,
    Pack,
    Posting,
    Resolve,
    digest,
    encode,
    occurrence,
    positive,
    registry_indexes,
    require,
    stream,
    text,
)

type Expected = list[tuple[str, Any]]
type Indexes = dict[str, Document]


class _Emit(Protocol):
    def __call__(
        self, key: str, body: Document, edges: tuple[Any, ...] = (), prior: Any = None
    ) -> Any: ...


def _wire(edge: Any) -> list[Any]:
    return [
        edge.index_id,
        list(edge.source),
        list(edge.relation),
        list(edge.target),
        list(edge.metadata),
    ]


def _pages[T](rows: Iterable[T], size: Callable[[T], int], limit: int) -> Iterator[list[T]]:
    batch: list[T] = []
    total = 0
    for row in rows:
        length = size(row)
        require(length <= limit, "indivisible posting or catalogue row")
        if batch and (len(batch) == MAX_POSTINGS_PER_KEY or total + length > limit):
            yield batch
            batch, total = [], 0
        batch.append(row)
        total += length
    if batch:
        yield batch


def _edges(records: list[Posting], limit: int) -> Iterator[list[Posting]]:
    return _pages(records, lambda r: len(json.dumps(r[3].to_wire(), separators=(",", ":"))), limit)


def _pin(entry: Any) -> list[Any]:
    return [entry.key, entry.version, sha(entry.value)]


def _postings(
    store: Any, ns: str, index: str, node: bytes, direction: str, publication: Any
) -> Iterator[tuple[str, Any]]:
    seen: set[str] = set()
    cursor = snapshot = None
    retained = getattr(store, "retained_graph_postings", None)
    read = retained or store.graph_postings
    while True:
        page = read(
            ns, index, node, direction=direction, cursor=cursor, limit=256, max_bytes=MAX_VALUE
        )
        if retained:
            clock = (page["storage_epoch"], page["snapshot_seq"], page["snapshot_pin"])
            require(snapshot is None or snapshot == clock, "mixed posting snapshot")
            snapshot = clock
        require(not page.get("denied_frontier") and not page.get("redacted_views"), "denied page")
        for item in page["postings"]:
            edge, way = publication.GraphEdge.from_wire(index, item["edge"])
            require(
                way == direction and (edge.source if way == "Out" else edge.target) == node,
                "foreign posting",
            )
            key = item["owner_key"]
            yield (
                (b64decode(key, validate=True) if isinstance(key, str) else bytes(key)).decode(),
                edge,
            )
        cursor = page["next_cursor" if retained else "next_cursor_b64"]
        if page.get("truncated", cursor is not None) is False and cursor is None:
            return
        require(
            page.get("truncated", True) is True
            and page["postings"]
            and cursor
            and cursor not in seen,
            "stalled incidence walk",
        )
        seen.add(cursor)


@dataclass(frozen=True)
class Mount:
    """Receiver inputs from a single authenticated source inventory and permission cut."""

    namespace: str
    coverage_id: str
    registry_digest: str
    policy_digest: str
    store_generation: str
    source_cut: int
    inventory: tuple[Sequence[Any], ...]
    guards: tuple[Any, ...]
    mode: str = "DUAL"
    part_bytes: int = MAX_VALUE


class Projection:
    """The exclusive receiver owns one watermark per overlapping source scope.

    The cut reader checks access, generations and guarded source inventory on every
    call. The parity reader independently compares legacy answers and denials.
    Its proof binds the ordered metadata stream, mode, generation, source cut
    and complete positions for the legacy reader and every supported index.
    retained_basis maps each verified source occurrence to a citation lookup.
    The receiver must guard retained records and access with the cut. Historical
    matches establish structure only. Omit the factory to read current heads.

    A failed build leaves the scope fenced. Only derived keys may be withdrawn.
    """

    def __init__(
        self,
        store: Any,
        mount: Mount,
        check_cut: Callable[[Mount], bool],
        parity: Callable[[Mount, Expected], Document],
        *,
        publication: Any,
        pack: Pack,
        retained_basis: Callable[[tuple[Any, ...]], Resolve] | None = None,
    ) -> None:
        self.pack = pack
        self.retained_basis = retained_basis
        self.publication = publication
        self.store, self.mount = store, mount
        self.ns, self.check_cut, self.parity = mount.namespace, check_cut, parity
        self.scope = digest(["scope", self.ns, mount.coverage_id])
        self.watermark = self.pack.prefix + "watermark/" + self.scope
        self.registry_key = self.pack.prefix + "registry/" + mount.registry_digest

    def _guard(self, entry: Any) -> Any:
        return self.publication.ReadVersion(entry.namespace, entry.key, entry.version)

    def _get(self, key: str) -> Any:
        return self.store.get_record(self.ns, key)

    def _open(self, key: str) -> Any:
        entry = self._get(key)
        require(
            entry
            and entry.key == key
            and entry.namespace == self.ns
            and entry.visibility == "Public",
            "missing projection key",
        )
        return entry

    def _write(
        self,
        key: str,
        value: Document,
        prior: Any,
        guards: tuple[Any, ...],
        edges: tuple[Any, ...] = (),
    ) -> Any:
        raw = encode(value)
        require(
            key.startswith(self.pack.prefix)
            and len(raw) <= MAX_VALUE
            and len(edges) <= MAX_POSTINGS_PER_KEY,
            "projection limit",
        )
        row = self.publication.BackendRecord(
            self.ns, key, raw, prior.version if prior else 0, graph_edges=tuple(edges)
        )
        accepted = self.store.put_derived_owners_atomically([row], read_versions=tuple(guards))
        require(accepted, "compare-and-swap lost or uncertain, reconcile by readback")
        saved = self._open(key)
        require(saved.value == raw and saved.version > row.version, "uncertain projection readback")
        return saved

    def _checked_mount(self) -> Mount:
        # The receiver may supply a new inventory after fencing the old one.
        m = self.mount
        require(
            m.guards
            and text(m.namespace)
            and text(m.coverage_id)
            and text(m.mode)
            and positive(m.source_cut)
            and text(m.store_generation)
            and re.fullmatch("[0-9a-f]{64}", m.policy_digest)
            and re.fullmatch("[0-9a-f]{64}", m.registry_digest)
            and positive(m.part_bytes)
            and m.part_bytes <= MAX_VALUE
            and self.check_cut(m),
            "uncontrolled scope",
        )
        return m

    def fence(self, *, expected: int | None = None) -> Any:
        """Invalidate all heads before changing sources, permissions or the registry."""
        m = self._checked_mount()
        previous = self._get(self.watermark)
        require(expected is None or previous and previous.version == expected, "selection advanced")
        old = strict_json(previous.value) if previous else {}
        require(
            previous is None or (old["state"] == "READY" and old["scope"] == self.scope),
            "incomplete previous build",
        )
        body = dict(
            scope=self.scope,
            state="BUILDING",
            epoch=old.get("epoch", 0) + 1,
            prior=old.get("owner_map_root"),
            nonce=token_hex(32),
        )
        return self._write(self.watermark, body, previous, m.guards)

    def _walk(self, root: Document | None) -> list[Any]:
        if root is None:
            return []
        rows = []
        for i, desc in enumerate(root["pages"]):
            page = self._open(desc[0])
            body = strict_json(page.value)
            require(_pin(page) == desc and body["page"] == i, "catalogue page changed")
            rows.extend(body["rows"])
        require(
            len(rows) == root["count"] and digest(rows) == root["digest"], "incomplete catalogue"
        )
        return rows

    def _withdraw(self, epoch: Document, guards: tuple[Any, ...]) -> None:
        for a, g, manifest_pin in self._walk(epoch["prior"]):
            require(
                manifest_pin[0] == self.pack.prefix + f"owner/{a}/{g}/manifest", "foreign manifest"
            )
            manifest = self._open(manifest_pin[0])
            require(_pin(manifest) == manifest_pin, "prior manifest changed")
            old = strict_json(manifest.value)
            require(old["G"] == g and digest(["owner", *old["O"][:2]]) == a, "foreign owner")
            for key, version in [(p[1], p[2]) for p in old["parts"]] + [
                (p[0], p[1]) for p in old["directory"]
            ]:
                row = self._open(key)
                require(
                    key.startswith(self.pack.prefix + f"owner/{a}/{g}/part/")
                    or key.startswith(self.pack.prefix + "by-record/")
                    and f"/{a}/{g}/" in key,
                    "foreign withdrawal",
                )
                tombstone = dict(withdrawn=g, version=version, fence=epoch["nonce"])
                if row.value != encode(tombstone):
                    require(row.version == version, "withdrawal source changed")
                    self._write(key, tombstone, row, guards)
            head = self._open(self.pack.prefix + "head/" + a)
            state = strict_json(head.value)
            retired = dict(state="WITHDRAWN", G=g, fence=epoch["nonce"])
            if state == retired or (
                state.get("epoch") == epoch["epoch"] and state.get("prior_G") == g
            ):
                continue
            require(state["G"] == g and state["state"] == "ACTIVE", "prior generation differs")
            self._write(head.key, retired, head, guards)

    def _registry(self) -> tuple[Any, Indexes, list[str], set[str]]:
        reg = self._open(self.registry_key)
        registry = strict_json(reg.value)
        require(digest(registry) == self.mount.registry_digest, "registry digest")
        supported, uncovered = registry_indexes(registry, self.ns, self.pack)
        roster = {
            ns
            for item in registry["entries"]
            if item["index_id"] not in uncovered
            for ns in item["shards"]
        }
        return reg, supported, uncovered, roster

    def _owner(
        self, source: Any, o: list[Any], epoch: Document, indexes: Indexes, emit: _Emit
    ) -> tuple[list[Any], list[list[Any]], Expected]:
        m = self.mount
        a = digest(["owner", *o[:2]])
        g = digest(
            [
                "projection",
                m.store_generation,
                o,
                self.pack.decoder,
                m.registry_digest,
                epoch["nonce"],
            ]
        )
        base = self.pack.prefix + f"owner/{a}/{g}/"
        prior = self._get(self.pack.prefix + "head/" + a)
        old = strict_json(prior.value) if prior else {}
        prior_g = old.get("prior_G") if old.get("G") == g else old.get("G")
        resolve = (
            self.store.get_record if self.retained_basis is None else self.retained_basis(tuple(o))
        )
        inventory, records = stream(source, resolve, indexes, self.publication, self.pack)
        directory: dict[tuple[str, str], list[list[Any]]] = defaultdict(list)
        counts = dict.fromkeys(indexes, 0)
        parts: list[list[Any]] = []
        expected: Expected = []
        descriptors: list[list[Any]] = []
        first = 0
        for i, batch in enumerate(_edges(records, m.part_bytes)):
            edges = tuple(r[3] for r in batch)
            key = base + f"part/{i}"
            checksum = digest([_wire(e) for e in edges])
            body = dict(O=o, G=g, i=i, first=first, count=len(edges), edge_digest=checksum)
            part = emit(key, body, edges)
            parts.append([i, key, part.version, first, len(edges), checksum])
            first += len(edges)
            for *_, edge, item in batch:
                name, v = item[:2]
                counts[name] += 1
                directory[tuple(v[0][:2])].append([*item, i])
                expected.append((key, edge))
        for target, rows in sorted(directory.items()):
            b = digest(["record", *target])
            for j, page in enumerate(_pages(rows, lambda x: len(encode(x)) * 2, MAX_VALUE - 4096)):
                key = self.pack.prefix + f"by-record/{b}/{a}/{g}/{j}"
                doc = dict(b=b, target=list(target), A=a, G=g, page=j, rows=page)
                descriptors.append([*_pin(emit(key, doc)), b, len(page)])
        groups_root = self._catalogue(base + "groups/", inventory, emit)
        manifest = dict(
            O=o,
            G=g,
            prior_G=prior_g,
            source_cut=m.source_cut,
            store_generation=m.store_generation,
            projector=self.pack.decoder,
            registry_digest=m.registry_digest,
            policy_digest=m.policy_digest,
            groups=groups_root,
            group_count=len(inventory),
            totals=counts,
            parts=parts,
            shard_count=len(parts),
            directory=descriptors,
            stream_digest=digest([_wire(edge) for _, edge in expected]),
        )
        record = emit(base + "manifest", manifest)
        head = dict(
            O=o,
            G=g,
            prior_G=prior_g,
            state="ACTIVE",
            epoch=epoch["epoch"],
            manifest_key=record.key,
            manifest_version=record.version,
            manifest_digest=sha(record.value),
        )
        emit(self.pack.prefix + "head/" + a, head, (), prior)
        return [a, g, _pin(record)], descriptors, expected

    @staticmethod
    def _catalogue(prefix: str, rows: Sequence[Any], emit: _Emit) -> Document:
        pages = []
        for i, batch in enumerate(_pages(rows, lambda x: len(encode(x)) * 2, MAX_VALUE - 4096)):
            pages.append(_pin(emit(prefix + str(i), dict(page=i, rows=batch))))
        return dict(pages=pages, count=len(rows), digest=digest(rows))

    def _derive(self, epoch: Document, indexes: Indexes, emit: _Emit) -> tuple[Document, Expected]:
        m = self.mount
        owners: list[list[Any]] = []
        directory: list[list[Any]] = []
        expected: Expected = []
        inventory = sorted(list(o) for o in m.inventory)
        require(len({tuple(o[:2]) for o in inventory}) == len(inventory), "duplicate source")
        for o in inventory:
            require(o[0] == self.ns, "wrong source shard")
            source = self._open("records/" + o[1])
            require(encode(occurrence(source, self.publication)) == encode(o), "stale source")
            owner, pages, edges = self._owner(source, o, epoch, indexes, emit)
            owners.append(owner)
            directory.extend(pages)
            expected.extend(edges)
        base = self.pack.prefix + "cut/" + epoch["nonce"] + "/"
        return dict(
            source_inventory_root=self._catalogue(base + "sources/", inventory, emit),
            owner_map_root=self._catalogue(base + "owners/", sorted(owners), emit),
            directory_root=self._catalogue(
                base + "directory/", sorted(directory, key=lambda p: p[3]), emit
            ),
        ), expected

    def _verify(self, epoch: Document, indexes: Indexes, roots: Document) -> Expected:
        def reopen(key: str, body: Document, edges: tuple[Any, ...] = (), prior: Any = None) -> Any:
            saved = self._open(key)
            require(saved.value == encode(body), "manifest, head, part or directory drift")
            return saved

        rebuilt, expected = self._derive(epoch, indexes, reopen)
        require(encode(rebuilt) == encode(roots), "incomplete projection")
        for direction in ("In", "Out"):
            nodes: dict[tuple[str, bytes], Counter[tuple[str, Any]]] = defaultdict(Counter)
            for key, edge in expected:
                node = edge.target if direction == "In" else edge.source
                nodes[edge.index_id, node][key, edge] += 1
            for (index, node), wanted in nodes.items():
                actual = Counter(
                    _postings(self.store, self.ns, index, node, direction, self.publication)
                )
                require(actual == wanted, "posting multiset differs")
        return expected

    def _coverage(self, expected: Expected, indexes: Indexes) -> Document:
        m = self.mount
        proof = self.parity(m, expected)
        require(
            proof
            and positive(proof["source_cut"])
            and proof["source_cut"] == m.source_cut
            and proof["generation"] == m.store_generation
            and proof["mode"] == m.mode
            and proof["denials_equal"] is True
            and proof["answers_equal"] is True
            and proof["legacy_equal"] is True
            and proof["complete"] is True
            and set(proof["index_cuts"]) == set(indexes)
            and proof["stream"] == digest([[key, sha(edge.metadata)] for key, edge in expected]),
            "legacy or incidence coverage unproved",
        )
        for cut in [proof["legacy_cut"], *proof["index_cuts"].values()]:
            require(
                positive(cut["complete_through"])
                and cut["complete_through"] == m.source_cut
                and positive(cut["position"])
                and cut["generation"] == m.store_generation,
                "mixed cuts",
            )
        return dict(
            legacy_cut=proof["legacy_cut"],
            index_cuts=proof["index_cuts"],
            parity_digest=digest(proof),
        )

    def build(self, fence: Any) -> Any:
        """Resume only the same plan and publish READY after readback and parity."""
        m = self._checked_mount()
        epoch = strict_json(fence.value)
        require(
            epoch["state"] == "BUILDING"
            and epoch["scope"] == self.scope
            and fence.namespace == self.ns
            and fence.key == self.watermark
            and _pin(self._open(self.watermark)) == _pin(fence),
            "stale fence",
        )
        registry, indexes, uncovered, _ = self._registry()
        # Small inventories also guard every source directly. The receiver's
        # inventory root guard fences the complete set, including absences.
        sources = (
            tuple(self._guard(self._open("records/" + o[1])) for o in m.inventory)
            if len(m.inventory) <= 64
            else ()
        )
        guards = (*m.guards, *sources, self._guard(registry), self._guard(fence))

        def stage(key: str, body: Document, edges: tuple[Any, ...] = (), prior: Any = None) -> Any:
            # A timeout after a durable part is not permission to replace it. Only
            # resume the exact plan. Both native posting directions are rechecked below.
            saved = self._get(key)
            if saved and saved.value == encode(body):
                require(saved.visibility == "Public", "pending projection hidden")
                return saved
            require(
                not saved or prior and strict_json(saved.value).get("state") == "WITHDRAWN",
                "conflicting pending projection",
            )
            return self._write(key, body, prior, guards, edges)

        plan = stage(
            self.pack.prefix + "cut/" + epoch["nonce"] + "/plan",
            dict(
                source_cut=m.source_cut,
                inventory=digest(sorted(list(o) for o in m.inventory)),
                generation=m.store_generation,
                policy=m.policy_digest,
                registry=m.registry_digest,
                mode=m.mode,
                part_bytes=m.part_bytes,
                projector=self.pack.decoder,
                guards=digest(sorted([g.namespace, g.key, g.version] for g in guards)),
            ),
        )
        guards = (*guards[:-1], self._guard(plan), guards[-1])
        self._withdraw(epoch, guards)
        roots, _ = self._derive(epoch, indexes, stage)
        expected = self._verify(epoch, indexes, roots)
        coverage = self._coverage(expected, indexes)
        require(self.check_cut(m), "permission or source change")
        ready = dict(
            epoch,
            state="READY",
            mode=m.mode,
            store_generation=m.store_generation,
            source_cut=m.source_cut,
            registry_digest=m.registry_digest,
            policy_digest=m.policy_digest,
            uncovered=uncovered,
            **roots,
            **coverage,
        )
        return self._write(self.watermark, ready, fence, guards[:-1])

    def read(
        self, target: Sequence[str] | None = None, edition: Sequence[Any] | None = None
    ) -> Any:
        """Reconstruct all manifests and both directions, including explicit empty partitions."""
        m = self._checked_mount()
        mark = self._open(self.watermark)
        body = strict_json(mark.value)
        require(
            body["state"] == "READY"
            and body["scope"] == self.scope
            and (
                body["mode"],
                body["store_generation"],
                body["source_cut"],
                body["registry_digest"],
                body["policy_digest"],
            )
            == (m.mode, m.store_generation, m.source_cut, m.registry_digest, m.policy_digest),
            "stale or building",
        )
        reg, indexes, uncovered, _ = self._registry()
        roots = {k: body[k] for k in ("owner_map_root", "directory_root", "source_inventory_root")}
        expected = self._verify(body, indexes, roots)
        proof = self._coverage(expected, indexes)
        require(
            all(body[k] == v for k, v in proof.items()) and body["uncovered"] == uncovered,
            "coverage changed",
        )
        result: list[Any] = []
        if target is not None:
            b = digest(["record", *target])
            for key, version, checksum, name, count in self._walk(body["directory_root"]):
                if name == b:
                    page = self._open(key)
                    require(_pin(page) == [key, version, checksum], "directory page changed")
                    rows = strict_json(page.value)["rows"]
                    require(len(rows) == count, "incomplete directory page")
                    result.extend(
                        r for r in rows if edition is None or encode(r[1][0]) == encode(edition)
                    )
        require(
            self.check_cut(m)
            and self._open(self.watermark).version == mark.version
            and self._open(self.registry_key).version == reg.version,
            "cut advanced",
        )
        return result if target is not None else (mark, expected)


def inbound(
    views: Sequence[Projection], target: Sequence[str], edition: Sequence[Any] | None = None
) -> list[Any]:
    """Resolve all authorized owner shards. An incomplete roster cannot prove absence."""
    require(views, "no owner coverage")
    expected: set[str] = set()
    results: list[Any] = []
    guards: list[tuple[Projection, int]] = []
    first = views[0].mount
    for view in views:
        m = view.mount
        require(
            m.mode == first.mode
            and (m.registry_digest, m.policy_digest, m.source_cut, m.store_generation)
            == (
                first.registry_digest,
                first.policy_digest,
                first.source_cut,
                first.store_generation,
            ),
            "shard cut differs",
        )
        _, _, _, roster = view._registry()
        require(not guards or expected == roster, "shard registry differs")
        expected = roster
        guards.append((view, view._open(view.watermark).version))
        results.extend(view.read(target, edition))
    require(len(views) == len(expected) and expected == {v.ns for v in views}, "missing shard")
    require(
        all(
            v._open(v.watermark).version == version and v.check_cut(v.mount)
            for v, version in guards
        ),
        "shard coverage advanced",
    )
    return results
