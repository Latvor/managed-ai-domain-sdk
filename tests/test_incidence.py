"""The same projector accepts independent vocabularies and opaque edge data."""

import json
from dataclasses import dataclass, replace

import pytest

from managed_ai_domain_sdk import incidence as inc
from managed_ai_domain_sdk.incidence.projection import _pages
from managed_ai_domain_sdk.types import DomainSdkError, sha256_bytes


@dataclass(frozen=True)
class Guard:
    namespace: str
    key: str
    version: int


@dataclass(frozen=True)
class Entry:
    namespace: str
    key: str
    value: bytes
    version: int
    graph_edges: tuple = ()
    visibility: str = "Public"


@dataclass(frozen=True)
class Edge:
    index_id: str
    source: bytes
    relation: bytes
    target: bytes
    metadata: bytes
    inbound_namespace: str | None = None

    def to_wire(self):
        return dict(
            source=list(self.source),
            relation=list(self.relation),
            target=list(self.target),
            metadata=list(self.metadata),
        )

    @classmethod
    def from_wire(cls, index, doc):
        return cls(
            index, *(bytes(doc[k]) for k in ("source", "relation", "target", "metadata"))
        ), doc["direction"]


class FixtureWire:
    BackendRecord, GraphEdge, ReadVersion = Entry, Edge, Guard
    native_record = staticmethod(json.loads)


class Memory:
    """No ordinary publication method. A derived replacement owns its entire edge set."""

    def __init__(self):
        self.data = {}
        self.version = 0
        self.fault = None

    def get_record(self, ns, key):
        return self.data.get((ns, key))

    def seed(self, ns, key, doc):
        self.version += 1
        row = Entry(ns, key, inc.encode(doc), self.version)
        self.data[ns, key] = row
        return row

    def source(self, ns, name, content, pins=(), relations=()):
        return self.seed(
            ns,
            "records/" + name,
            dict(
                id=name,
                active=True,
                revision=1,
                sha256=inc.digest(content),
                content=content,
                basis=pins,
                relations=relations,
            ),
        )

    def put_derived_owners_atomically(self, writes, *, read_versions):
        assert read_versions and all(w.key.startswith("joint/") for w in writes)
        for guard in (*writes, *read_versions):
            old = self.get_record(guard.namespace, guard.key)
            if (old.version if old else 0) != guard.version:
                return False
        self.version += 1
        for row in writes:
            self.data[row.namespace, row.key] = replace(row, version=self.version)
        return True

    def retained_graph_postings(self, ns, index, node, *, direction, cursor, **kwargs):
        hits = [
            dict(owner_key=list(key.encode()), edge=dict(edge.to_wire(), direction=direction))
            for (shard, key), row in self.data.items()
            for edge in row.graph_edges
            if ns == shard
            and edge.index_id == index
            and (edge.source if direction == "Out" else edge.target) == node
        ]
        start = int(cursor or "0")
        if self.fault == direction:
            hits = hits[:-1]
        if self.fault == "extra":
            hits += hits[:1]
        return dict(
            postings=hits[start : start + 1],
            denied_frontier=self.fault == "denied",
            redacted_views=int(self.fault == "redacted"),
            next_cursor=str(start + 1) if start + 1 < len(hits) else None,
            storage_epoch=1,
            snapshot_seq=self.version,
            snapshot_pin=start if self.fault == "mixed" else 1,
        )


def verify(row, resolve):
    for edge, pin in zip(row["relations"], row["basis"], strict=True):
        if edge["paired"] != pin["ordinal"]:
            raise ValueError("pack rejected pairing")


PACK = inc.Pack(
    "joint/v1/",
    "slots/1",
    "reader/1",
    lambda row: row["content"].get("sets", []),
    verify,
    frozenset({"alpha"}),
)


def definition(name, ns="left", **changes):
    item = dict(
        index_id=name,
        edition=1,
        owner_namespaces=[ns],
        shards=[ns],
        wire=PACK.wire,
        decoder=PACK.decoder,
        semantics="joint",
        access_policy="public",
        coverage=["all"],
        required_uses=["local"],
        predecessor=None,
        retirement=None,
    )
    return {**item, **changes}


def registry(*entries):
    return dict(edition=1, provenance="fixture", entries=list(entries))


def proof(m, expected, names):
    cut = dict(generation=m.store_generation, complete_through=m.source_cut, position=m.source_cut)
    return dict(
        source_cut=m.source_cut,
        generation=m.store_generation,
        mode=m.mode,
        complete=True,
        legacy_equal=True,
        denials_equal=True,
        answers_equal=True,
        stream=inc.digest([[key, sha256_bytes(edge.metadata)] for key, edge in expected]),
        index_cuts={name: cut for name in names},
        legacy_cut=cut,
    )


def projection(
    store, sources, reg=None, *, pack=PACK, ns="left", cut=None, limit=9600, retained_basis=None
):
    if reg is None:
        reg = registry(
            definition("alpha"),
            definition("extra"),
            definition("empty"),
            definition("later", decoder="unknown", required_uses=[]),
        )
    store.seed(ns, pack.prefix + "registry/" + inc.digest(reg), reg)
    root = store.seed(ns, "root", [])
    mount = inc.Mount(
        ns,
        "scope",
        inc.digest(reg),
        "a" * 64,
        "edition",
        cut or root.version,
        tuple(inc.occurrence(s, FixtureWire) for s in sources),
        (Guard(ns, root.key, root.version),),
        mode="open",
        part_bytes=limit,
    )
    names = inc.registry_indexes(reg, ns, pack)[0]
    return inc.Projection(
        store,
        mount,
        lambda m: m == mount,
        lambda m, e: proof(m, e, names),
        publication=FixtureWire,
        pack=pack,
        retained_basis=retained_basis,
    )


OPAQUE = {"unknown": [None, False, 0, "", {}, [], {"λ": "×"}]}


def example():
    store = Memory()
    target = store.source("remote", "t", {"x/y": [None, False]})
    pins = [
        dict(
            zip(inc.EDITION, inc.occurrence(target, FixtureWire), strict=True),
            ordinal=i,
            locator="/content/x~1y/" + str(i),
            extensions=OPAQUE,
        )
        for i in range(2)
    ]
    edges = [dict(paired=i, qualifiers=OPAQUE, future=None) for i in range(2)]
    slots = [
        dict(role="arbitrary", ordinal=9 - i, polarity="?", selector=selector, future=OPAQUE)
        for i, selector in enumerate(
            [dict(local="/content"), dict(cite=1), dict(cite=0), dict(cite=0)]
        )
    ]
    sets = [
        dict(context="/content", index_id=index, type="joint", slots=slots, qualifiers=OPAQUE)
        for index in ("extra", "alpha")
    ]
    owner = store.source("left", "one", dict(sets=sets, extensions=OPAQUE), pins, edges)
    return store, owner, target


def test_retained_basis_is_scoped_to_each_source_and_fails_closed():
    store, first, old = example()
    new = store.source("remote", "t", {"x/y": [True, None]})
    row = json.loads(first.value)
    edition = inc.occurrence(new, FixtureWire)
    pins = [dict(pin, **dict(zip(inc.EDITION, edition, strict=True))) for pin in row["basis"]]
    second = store.source("left", "two", row["content"], pins, row["relations"])
    retained = {
        tuple(inc.occurrence(first, FixtureWire)): old,
        tuple(inc.occurrence(second, FixtureWire)): new,
    }

    def factory(owner):
        def resolve(ns, key):
            assert (ns, key) == ("remote", "records/t")
            return retained.get(owner)

        return resolve

    view = projection(store, [first, second], retained_basis=factory)
    view.build(view.fence())
    assert len(view.read(("remote", "t"), inc.occurrence(old, FixtureWire))) == 6
    assert len(view.read(("remote", "t"), edition)) == 6

    key = tuple(inc.occurrence(second, FixtureWire))
    del retained[key]
    with pytest.raises(DomainSdkError, match="owner unavailable"):
        view.read()
    retained[key] = old
    with pytest.raises(DomainSdkError, match="target edition differs"):
        view.read()
    retained[key] = new
    store.source("left", "one", {})
    with pytest.raises(DomainSdkError, match="stale source"):
        view.read()


def test_lossless_open_indexes_directory_empty_partition_and_withdrawal():
    store, owner, target = example()
    empty = store.source("left", "none", {})
    view = projection(store, [owner, empty])
    mark = view.build(view.fence())
    assert json.loads(mark.value)["uncovered"] == ["later"]
    _, actual = view.read()
    assert len({key for key, _ in actual}) > 1
    assert all(e.inbound_namespace is None for _, e in actual)
    assert [e.index_id for _, e in actual] == ["alpha"] * 4 + ["extra"] * 4
    source = json.loads(owner.value)
    for i, (_, edge) in enumerate(actual[:4]):
        meta = json.loads(edge.metadata)
        assert meta[2:8] == [3, 4, i, "arbitrary", 9 - i, "?"]
        assert meta[13] == dict(
            content=dict(extensions=OPAQUE), group=dict(qualifiers=OPAQUE), slot=dict(future=OPAQUE)
        )
        if i:
            j = [1, 0, 0][i - 1]
            assert inc.encode(meta[10:12]) == inc.encode(
                [source["relations"][j], source["basis"][j]]
            )
        else:
            assert meta[10:12] == [None, None]
    manifests = [
        json.loads(row.value) for (_, k), row in store.data.items() if k.endswith("/manifest")
    ]
    assert all(m["totals"]["empty"] == 0 for m in manifests)
    assert sorted(m["group_count"] for m in manifests) == [0, 2]
    edition = inc.occurrence(target, FixtureWire)
    rows = inc.inbound([view], ("remote", "t"), tuple(edition))
    assert len(rows) == 6 and len({r[2] for r in rows}) == 2
    assert view.read(("remote", "t"), [*edition[:-1], "stale"]) == []
    assert view.read(("remote", "missing")) == []
    fence = view.fence(expected=mark.version)
    with pytest.raises(DomainSdkError):
        view.read()
    replacement = projection(store, [empty])
    replacement.build(fence)
    assert replacement.read()[1] == []
    assert all(not store.get_record("left", key).graph_edges for key, _ in actual)
    assert store.get_record("left", "records/one") == owner


@pytest.mark.parametrize(
    "fault",
    ["page", "source", "pin", "In", "Out", "extra", "denied", "redacted", "mixed", "cut", "proof"],
)
def test_refuse_incomplete_or_stale_read(fault):
    store, owner, _ = example()
    view = projection(store, [owner])
    view.build(view.fence())
    store.fault = fault
    if fault == "page":
        del store.data[next(k for k in store.data if "by-record/" in k[1])]
    if fault == "source":
        store.source("left", "one", {})
    if fault == "pin":
        store.source("remote", "t", {"x/y": [None, False]})
    if fault == "cut":
        view.check_cut = lambda m: False
    if fault == "proof":
        valid = view.parity
        view.parity = lambda m, e: dict(valid(m, e), denials_equal=False)
    with pytest.raises(DomainSdkError):
        view.read()


@pytest.mark.parametrize("stage", ["part", "directory", "head", "withdrawal"])
def test_uncertain_write_resumes_only_the_fenced_plan(stage):
    store, owner, _ = example()
    view = projection(store, [owner])
    view.build(view.fence())
    fence = view.fence()
    put = store.put_derived_owners_atomically
    failed = []

    def interrupt(writes, *, read_versions):
        ok = put(writes, read_versions=read_versions)
        (row,) = writes
        value = json.loads(row.value)
        match = dict(
            part="edge_digest" in value,
            directory="by-record/" in row.key and "rows" in value,
            head=value.get("state") == "ACTIVE",
            withdrawal="withdrawn" in value,
        )
        if ok and not failed and match[stage]:
            failed.append(row.key)
            return False
        return ok

    store.put_derived_owners_atomically = interrupt
    with pytest.raises(DomainSdkError, match="compare-and-swap"):
        view.build(fence)
    assert failed
    with pytest.raises(DomainSdkError):
        view.read()
    changed = replace(view.mount, part_bytes=12000)
    other = inc.Projection(
        store, changed, lambda m: True, view.parity, publication=FixtureWire, pack=PACK
    )
    with pytest.raises(DomainSdkError, match="conflicting pending"):
        other.build(fence)
    view.build(fence)
    assert len(view.read()[1]) == 8
    with pytest.raises(DomainSdkError, match="stale fence"):
        view.build(fence)


def test_pack_supplied_groups_and_verifier():
    store, owner, _ = example()
    synthetic = dict(json.loads(owner.value)["content"]["sets"][0], index_id="new")
    pack = replace(PACK, required_indexes=frozenset(), groups=lambda row: [synthetic])
    view = projection(store, [owner], registry(definition("new")), pack=pack)
    view.build(view.fence())
    assert {e.index_id for _, e in view.read()[1]} == {"new"}
    invalid = json.loads(owner.value)
    invalid["relations"].reverse()
    with pytest.raises(ValueError, match="pack rejected"):
        inc.stream(
            replace(owner, value=inc.encode(invalid)), store.get_record, {}, FixtureWire, pack
        )


@pytest.mark.parametrize("fault", ["padded", "boolean", "pointer", "home", "overflow"])
def test_invalid_stream_cannot_advance_watermark(fault):
    store, owner, _ = example()
    row = json.loads(owner.value)
    group = row["content"]["sets"][0]
    if fault == "padded":
        group["slots"][1]["selector"] = dict(cite=0)
    if fault == "boolean":
        group["slots"][1]["selector"] = dict(cite=True)
    if fault == "pointer":
        group["slots"][0]["selector"] = dict(local="/content/~9")
    if fault == "home":
        group["index_id"] = "unknown"
    owner = store.seed("left", "records/one", row)
    view = projection(store, [owner], limit=1 if fault == "overflow" else 9600)
    with pytest.raises(DomainSdkError):
        view.build(view.fence())
    assert json.loads(store.get_record("left", view.watermark).value)["state"] == "BUILDING"


def test_open_registry_requires_known_mandatory_indexes_and_accounted_shards():
    alpha = definition("alpha")
    for entries in (
        [],
        [alpha, alpha],
        [dict(alpha, retirement=2, required_uses=[])],
        [dict(alpha, shards=["elsewhere"])],
        [alpha, definition("other", wire="unknown")],
    ):
        with pytest.raises(DomainSdkError):
            inc.registry_indexes(registry(*entries), "left", PACK)
    assert [len(p) for p in _pages(range(4097), lambda _: 1, 5000)] == [4096, 1]


def test_disjoint_shards_cannot_claim_absence_alone():
    store = Memory()
    reg = registry(definition("alpha"), definition("beta", "right"))
    views = [
        projection(store, [], reg, ns=ns, pack=replace(PACK, required_indexes=frozenset()), cut=1)
        for ns in ("left", "right")
    ]
    for view in views:
        view.build(view.fence())
    with pytest.raises(DomainSdkError, match="missing shard"):
        inc.inbound(views[:1], ("remote", "t"))
    assert inc.inbound(views, ("remote", "t")) == []


def test_rebuild_requires_a_guarded_mount_and_the_exact_fence():
    store, owner, _ = example()
    view = projection(store, [owner])
    fence = view.fence()
    unguarded = inc.Projection(
        store,
        replace(view.mount, guards=()),
        lambda m: True,
        view.parity,
        publication=FixtureWire,
        pack=PACK,
    )
    with pytest.raises(DomainSdkError, match="uncontrolled scope"):
        unguarded.build(fence)
    altered = dict(json.loads(fence.value), nonce="0" * 64)
    with pytest.raises(DomainSdkError, match="stale fence"):
        view.build(replace(fence, value=inc.encode(altered)))
    assert store.get_record("left", view.watermark) == fence
    view.build(fence)


def test_lost_root_guard_at_ready_leaves_projection_fenced():
    store, owner, _ = example()
    view = projection(store, [owner])
    fence = view.fence()
    valid = view.parity

    def advance(mount, expected):
        store.seed(mount.namespace, "root", ["new"])
        return valid(mount, expected)

    view.parity = advance
    with pytest.raises(DomainSdkError, match="compare-and-swap"):
        view.build(fence)
    assert store.get_record("left", view.watermark) == fence
    with pytest.raises(DomainSdkError, match="building"):
        view.read()


@pytest.mark.parametrize(
    "forbidden",
    [
        "code-graph-health-witness-v2",
        "business-graph-health-witness-v3",
        "products-claim-health-v2",
        "presentation-claim-health",
        "graph-flow-barriers",
        "graph-flow-barrier-proposal",
        "graph-flow-signals",
        "codegraph-main-manifest",
        "codegraph-manifest",
        "mv-main-manifest",
        "module-heads-main-manifest",
        "code-incidence-premise-v1",
        "business-incidence-operand-v1",
        "repo-demo:code-graph-health-witness-v2",
        "records/graph-flow-barriers",
    ],
)
def test_is_forbidden_assertion_target_blocks_witnesses_barriers_manifests_and_stubs(forbidden):
    assert inc.is_forbidden_assertion_target(forbidden) is True
    assert inc.is_forbidden_assertion_target("opaque-alias", forbidden) is True


def test_is_forbidden_assertion_target_permits_genuine_domain_records():
    for allowed in (
        "mod-coordination-graph_witness-py",
        "mod-src-managed_ai_domain_sdk-incidence-model-py",
        "records/mod-src-managed_ai_domain_sdk-incidence-model-py",
        "repo-managed-ai-domain-sdk:mod-src-managed_ai_domain_sdk-incidence-model-py",
        "business-26858bc064c1-acceptance",
        "fixture-source",
        "operation",
        "t",
    ):
        assert inc.is_forbidden_assertion_target(allowed, "code-module") is False
        assert inc.is_forbidden_assertion_target(allowed) is False

    # A mod-* target ID still fails closed if its resolved kind is forbidden.
    assert (
        inc.is_forbidden_assertion_target(
            "mod-src-managed_ai_domain_sdk-incidence-model-py", "health-witness"
        )
        is True
    )
    # Scoped/suffixed manifest variants are also caught by the regex guard.
    assert inc.is_forbidden_assertion_target("scoped-codegraph-main-manifest-v2") is True
    assert inc.is_forbidden_assertion_target("scoped-mv-main-manifest-v2") is True


def test_pack_verify_and_stream_forbid_circular_basis_relations_and_kinds():
    store, owner, _ = example()
    permissive_pack = inc.Pack(
        "joint/v1/",
        "slots/1",
        "reader/1",
        lambda row: row["content"].get("sets", []),
        lambda row, resolve: True,
        frozenset({"alpha"}),
    )

    # 1. Forbidden target ID in basis is refused directly by Pack.verify() and stream().
    for bad_id in (
        "business-graph-health-witness-v3",
        "products-claim-health-v2",
        "graph-flow-barriers",
        "codegraph-main-manifest",
        "mv-main-manifest",
        "module-heads-main-manifest",
        "code-incidence-premise-v1",
        "code-incidence-operand-v1",
    ):
        bad_target = store.source("remote", bad_id, {"x/y": [None, False]})
        bad_occ = inc.occurrence(bad_target, FixtureWire)
        row = json.loads(owner.value)
        row["basis"][0].update(zip(inc.EDITION, bad_occ, strict=True))
        with pytest.raises(DomainSdkError, match="circular or forbidden assertion target"):
            permissive_pack.verify(row, store.get_record)
        bad_owner = store.seed("left", "records/one", row)
        with pytest.raises(DomainSdkError, match="circular or forbidden assertion target"):
            inc.stream(bad_owner, store.get_record, {"alpha": {}}, FixtureWire, permissive_pack)

    # 2. Forbidden target smuggled only in relations is also refused by Pack.verify().
    row_rel = json.loads(owner.value)
    row_rel["relations"][0]["target"] = "remote:graph-flow-barriers"
    with pytest.raises(DomainSdkError, match="circular or forbidden assertion target"):
        permissive_pack.verify(row_rel, store.get_record)

    # 3. Aliased record whose stored kind is a health witness is refused via resolve() in Pack.verify().
    alias_doc = dict(
        id="innocent-alias",
        kind="code-graph-health-witness",
        active=True,
        revision=1,
        sha256=inc.digest({"x/y": [None, False]}),
        content={"x/y": [None, False]},
        basis=[],
        relations=[],
    )
    alias_rec = store.seed("remote", "records/innocent-alias", alias_doc)
    alias_occ = inc.occurrence(alias_rec, FixtureWire)
    row_alias = json.loads(owner.value)
    row_alias["basis"][0].update(zip(inc.EDITION, alias_occ, strict=True))
    with pytest.raises(DomainSdkError, match="circular or forbidden assertion target"):
        permissive_pack.verify(row_alias, store.get_record)

    # 4. dataclasses.replace() preserves the anti-circularity wrapper without double-wrapping.
    replaced = replace(permissive_pack, required_indexes=frozenset())
    with pytest.raises(DomainSdkError, match="circular or forbidden assertion target"):
        replaced.verify(row_alias, store.get_record)


def test_option_b_home_only_relations_for_cross_namespace_basis_pins():
    """SelectedWrites Option-B: cross-namespace basis pins omit foreign relations cleanly."""
    store = Memory()
    foreign = store.source("oulipoly-products", "portfolio-1", {"items": ["a", "b"]})
    local = store.source("left", "local-claim", {"wording": "qualified"})

    home_only_pack = inc.Pack(
        "joint/v1/",
        "slots/1",
        "reader/1",
        lambda row: row["content"].get("sets", []),
        lambda row, resolve: True,
        frozenset({"alpha"}),
    )

    f_pin0 = dict(
        zip(inc.EDITION, inc.occurrence(foreign, FixtureWire), strict=True),
        ordinal=0,
        locator="/content/items/0",
    )
    f_pin1 = dict(
        zip(inc.EDITION, inc.occurrence(foreign, FixtureWire), strict=True),
        ordinal=1,
        locator="/content/items/1",
    )
    l_pin = dict(
        zip(inc.EDITION, inc.occurrence(local, FixtureWire), strict=True),
        ordinal=0,
        locator="/content/wording",
    )
    slots_all_foreign = [
        dict(role="local_ctx", ordinal=0, polarity="+", selector={"local": "/content"}),
        dict(role="foreign_a", ordinal=0, polarity="+", selector={"cite": 0}),
        dict(role="foreign_b", ordinal=1, polarity="+", selector={"cite": 1}),
    ]
    owner_all_foreign = store.source(
        "left",
        "all-foreign",
        dict(sets=[dict(context="/content", index_id="alpha", type="joint", slots=slots_all_foreign)]),
        [f_pin0, f_pin1],
        [],
    )
    inv, postings = inc.stream(
        owner_all_foreign, store.get_record, {"alpha": {}}, FixtureWire, home_only_pack
    )
    assert len(inv) == 1 and len(postings) == 3
    metas = [json.loads(edge.metadata) for *_p, edge, _d in postings]
    # Foreign slots retain full basis pin with relation=None (zero foreign relations emitted).
    assert metas[1][10] is None and metas[1][11]["namespace"] == "oulipoly-products"
    assert metas[2][10] is None and metas[2][11]["namespace"] == "oulipoly-products"

    # Full Projection.build() round-trip with all-foreign basis and relations=[].
    view = projection(store, [owner_all_foreign], pack=home_only_pack)
    fence = view.fence()
    view.build(fence)
    _mark, edges = view.read()
    assert len(edges) == 3

    # Mixed local + foreign pins with home-only relation paired strictly to the local pin.
    local_rel = {"relation": "derived-from", "target": "left:local-claim", "role": "local_claim"}
    slots_mixed = [
        dict(role="foreign_a", ordinal=0, polarity="+", selector={"cite": 0}),
        dict(role="local_claim", ordinal=0, polarity="+", selector={"cite": 1}),
        dict(role="foreign_b", ordinal=1, polarity="+", selector={"cite": 2}),
    ]
    owner_mixed = store.source(
        "left",
        "mixed-pins",
        dict(sets=[dict(context="/content", index_id="alpha", type="joint", slots=slots_mixed)]),
        [f_pin0, l_pin, f_pin1],
        [local_rel],
    )
    _inv2, postings2 = inc.stream(
        owner_mixed, store.get_record, {"alpha": {}}, FixtureWire, home_only_pack
    )
    metas2 = [json.loads(edge.metadata) for *_p, edge, _d in postings2]
    assert metas2[0][10] is None and metas2[0][11]["namespace"] == "oulipoly-products"
    assert metas2[1][10] == local_rel and metas2[1][11]["namespace"] == "left"
    assert metas2[2][10] is None and metas2[2][11]["namespace"] == "oulipoly-products"

    # Fail-closed 1: dropping a local pin's relation still fails with "unpaired citation".
    owner_missing_local = store.source(
        "left",
        "missing-local-rel",
        dict(sets=[dict(context="/content", index_id="alpha", type="joint", slots=slots_mixed)]),
        [f_pin0, l_pin, f_pin1],
        [],
    )
    with pytest.raises(DomainSdkError, match="unpaired citation"):
        inc.stream(owner_missing_local, store.get_record, {"alpha": {}}, FixtureWire, home_only_pack)

    # Fail-closed 2: smuggling a foreign relation while omitting a local relation fails closed.
    bad_rel = {"relation": "derived-from", "target": "oulipoly-products:portfolio-1"}
    owner_bad_rel = store.source(
        "left",
        "bad-rel",
        dict(sets=[dict(context="/content", index_id="alpha", type="joint", slots=slots_mixed)]),
        [f_pin0, l_pin, f_pin1],
        [bad_rel],
    )
    with pytest.raises(DomainSdkError, match="foreign relation in home-only pairing"):
        inc.stream(owner_bad_rel, store.get_record, {"alpha": {}}, FixtureWire, home_only_pack)

    # Fail-closed 3: anti-circularity guard still blocks forbidden foreign basis pins when relations=[].
    bad_witness = store.source("oulipoly-products", "products-claim-health-v2", {"items": ["a", "b"]})
    bad_pin = dict(
        zip(inc.EDITION, inc.occurrence(bad_witness, FixtureWire), strict=True),
        ordinal=0,
        locator="/content/items/0",
    )
    owner_circular = store.source(
        "left",
        "circular-foreign",
        dict(sets=[dict(context="/content", index_id="alpha", type="joint", slots=slots_all_foreign)]),
        [bad_pin, f_pin1],
        [],
    )
    with pytest.raises(DomainSdkError, match="circular or forbidden assertion target"):
        inc.stream(owner_circular, store.get_record, {"alpha": {}}, FixtureWire, home_only_pack)


def test_forbidden_assertion_targets_block_aisb_and_media_witnesses_and_stubs():
    for target in (
        "aisb-discovery-residual-witness",
        "media-rendered-readback",
        "aisb-incidence-model-v1",
        "aisb-incidence-policy-v1",
        "media-incidence-premise-v1",
        "repo-managed-ai-domain-media:records/media-rendered-readback",
    ):
        assert inc.is_forbidden_assertion_target(target) is True
        with pytest.raises(DomainSdkError, match="circular or forbidden assertion target"):
            inc.require_non_circular_assertion({"basis": [{"id": target}], "relations": []})
    for allowed in (
        "discovery-residual-semantic-graph-input",
        "art-brief-rva16",
        "media-canvas-export-oulipoly-brand-assets",
        "aisb-verification-output-600a342df405",
    ):
        assert inc.is_forbidden_assertion_target(allowed) is False


def test_catalog_index_specs_and_ensure_catalog_indexes():
    registry = {
        "edition": 1,
        "provenance": "sample-prov/1",
        "entries": [
            {
                "index_id": "sample-beta-v1",
                "edition": 1,
                "owner_namespaces": ["ns-home"],
                "shards": ["ns-home"],
                "wire": "sample/1",
                "decoder": "sample-dec/1",
                "semantics": "Beta semantic hypergraph",
                "access_policy": "home-only",
                "coverage": "home/main",
                "required_uses": ["joint"],
                "predecessor": None,
                "retirement": None,
            },
            {
                "index_id": "sample-retired-v0",
                "edition": 1,
                "owner_namespaces": ["ns-home"],
                "shards": ["ns-home"],
                "wire": "sample/1",
                "decoder": "sample-dec/1",
                "semantics": "Retired index",
                "access_policy": "home-only",
                "coverage": "home/main",
                "required_uses": [],
                "predecessor": None,
                "retirement": {"at": 1},
            },
            {
                "index_id": "sample-alpha-v1",
                "edition": 1,
                "owner_namespaces": ["ns-home"],
                "shards": ["ns-home"],
                "wire": "sample/1",
                "decoder": "sample-dec/1",
                "semantics": "Alpha semantic hypergraph",
                "access_policy": "home-only",
                "coverage": "home/main",
                "required_uses": ["joint"],
                "predecessor": None,
                "retirement": None,
            },
        ],
    }
    specs = inc.catalog_index_specs(registry, "ns-home")
    assert specs == [
        {"index_id": "sample-alpha-v1", "kind": "Graph", "description": "Alpha semantic hypergraph"},
        {"index_id": "sample-beta-v1", "kind": "Graph", "description": "Beta semantic hypergraph"},
    ]

    # Prefer native declare_indexes endpoint when available on the store client.
    calls = []

    class NativeStore:
        def declare_indexes(self, ns, items):
            calls.append((ns, list(items)))
            return {"namespace": ns, "schema_version": 2, "declared_indexes": list(items)}

    res = inc.ensure_catalog_indexes(NativeStore(), "ns-home", specs)
    assert res == {"namespace": "ns-home", "schema_version": 2, "declared_indexes": specs}
    assert calls == [("ns-home", specs)]

    # Fallback additive merge via get_collection + register_collection is idempotent and fail-closed on conflict.
    class LegacyStore:
        def __init__(self):
            self.col = {
                "namespace": "ns-home",
                "store_profile": "Mixed",
                "schema_version": 1,
                "schema_bytes": "e30=",
                "declared_indexes": [specs[0]],
            }
            self.writes = 0

        def get_collection(self, ns):
            return self.col if ns == "ns-home" else None

        def register_collection(self, ns, **kwargs):
            self.writes += 1
            self.col = {
                "namespace": ns,
                "store_profile": kwargs["store_profile"],
                "schema_version": kwargs["schema_version"],
                "schema_bytes": "e30=",
                "declared_indexes": list(kwargs["declared_indexes"]),
            }
            return self.col

    legacy = LegacyStore()
    updated = inc.ensure_catalog_indexes(legacy, "ns-home", specs)
    assert updated["schema_version"] == 2
    assert len(updated["declared_indexes"]) == 2
    assert legacy.writes == 1
    # Idempotent repeat makes zero writes.
    again = inc.ensure_catalog_indexes(legacy, "ns-home", specs)
    assert again["schema_version"] == 2
    assert legacy.writes == 1
    # Conflicting kind fails closed.
    with pytest.raises(DomainSdkError, match="conflicting declared index"):
        inc.ensure_catalog_indexes(
            legacy,
            "ns-home",
            [{"index_id": "sample-alpha-v1", "kind": "Ordered", "description": "Conflict"}],
        )

