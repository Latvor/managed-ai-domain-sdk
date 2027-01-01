"""Exercise the native publisher and derived-owner transactions on a disposable server.

Set MEMBUS_BIN and expose the native publication tools on the test import path.
"""

import json
import os
import socket
import subprocess
from dataclasses import replace
from time import monotonic, sleep

import pytest

from managed_ai_domain_sdk import incidence as inc
from managed_ai_domain_sdk.types import DomainSdkError, sha256_bytes


def wait_for_server(proc, addr):
    deadline = monotonic() + 20
    while True:
        assert proc.poll() is None and monotonic() < deadline
        try:
            with socket.create_connection(addr, timeout=0.2):
                return
        except OSError:
            sleep(0.05)


@pytest.fixture
def native(tmp_path):
    binary = os.environ.get("MEMBUS_BIN")
    if not binary:
        pytest.skip("Set MEMBUS_BIN to run the disposable native integration")
    from tools import graph_publication as publisher

    class Store(publisher.MembusV2Backend):
        def _request_raw(self, method, path, **kwargs):
            if (method, path) == ("POST", "/v2/tx"):
                self.transactions.append(json.loads(kwargs["body"]))
            return super()._request_raw(method, path, **kwargs)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = sock.getsockname()
    endpoint = f"{addr[0]}:{addr[1]}"
    proc = subprocess.Popen(
        [binary, "serve", "--data-dir", str(tmp_path / "store"), "--http-listen", endpoint],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        wait_for_server(proc, addr)
        with Store("http://" + endpoint) as store:
            store.transactions = []
            yield store, publisher
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def projection_fixture(store, pub, source, pack, locators_expected):
    ns = source.namespace
    (index,) = pack.required_indexes
    entry = dict(
        index_id=index,
        edition=1,
        owner_namespaces=[ns],
        shards=[ns],
        wire=pack.wire,
        decoder=pack.decoder,
        semantics="set",
        access_policy="public",
        coverage=["all"],
        required_uses=["query"],
        predecessor=None,
        retirement=None,
    )
    registry = dict(edition=1, provenance="native", entries=[entry])
    assert inc.encode(registry) == pub.encode(registry)
    registry_key = pack.prefix + "registry/" + inc.digest(registry)
    root_key = pack.prefix + "root"
    inventory = (inc.occurrence(source, pub),)
    assert store.put_derived_owners_atomically(
        [
            pub.BackendRecord(ns, registry_key, inc.encode(registry), 0),
            pub.BackendRecord(ns, root_key, inc.encode(inventory), 0),
        ]
    )

    def postings(direction, node):
        return store.retained_graph_postings(
            ns, index, node, direction=direction, limit=8, max_bytes=65536
        )

    def mounted(inventory, retained_basis=None):
        root = store.get_record(ns, root_key)
        generation = str(postings("In", b"probe")["storage_epoch"])
        mount = inc.Mount(
            ns,
            "scope",
            inc.digest(registry),
            "b" * 64,
            generation,
            root.version,
            inventory,
            (pub.ReadVersion(ns, root_key, root.version),),
        )

        def current(m):
            saved = store.get_record(ns, root_key)
            return saved.version == m.source_cut and saved.value == inc.encode(m.inventory)

        def parity(m, expected):
            values = [json.loads(edge.metadata) for _, edge in expected]
            locators = [v[8][1] for v in values]
            wanted = locators_expected if m.inventory else []
            cut = dict(generation=generation, complete_through=root.version, position=root.version)
            return dict(
                source_cut=root.version,
                generation=generation,
                mode=m.mode,
                complete=True,
                legacy_equal=True,
                answers_equal=locators == wanted,
                denials_equal=True,
                stream=inc.digest([[key, sha256_bytes(e.metadata)] for key, e in expected]),
                index_cuts={index: cut},
                legacy_cut=cut,
            )

        return inc.Projection(
            store, mount, current, parity, publication=pub, pack=pack, retained_basis=retained_basis
        )

    return mounted, inventory, postings, root_key


def test_native_derived_projection_roundtrip_and_withdrawal(native):
    store, pub = native
    ns, index = "local", "custom-v1"
    content = {"values": [None, False, "λ"], "extensions": {"arbitrary": [{}, 0]}}
    changes = pub.head_changes(
        store,
        ns,
        [dict(id="sample", kind="sample", content=content, relations=[], basis=[])],
        updated_at="2026-01-01T00:00:00Z",
    )
    (source,) = pub.publish_graph_heads(store, ns, changes, emit_receipt=False)
    store.transactions.clear()

    def groups(row):
        slots = [
            dict(
                role="item",
                ordinal=i,
                polarity="present",
                selector=dict(local=f"/content/values/{i}"),
            )
            for i in range(3)
        ]
        return [dict(type="set", index_id=index, context="/content", slots=slots)]

    pack = inc.Pack(
        "joint/v1/",
        "wire/1",
        "projector/1",
        groups,
        lambda row, resolve: row["content"] == content,
        frozenset({index}),
    )
    mounted, inventory, postings, root_key = projection_fixture(
        store, pub, source, pack, [f"/content/values/{i}" for i in range(3)]
    )
    view = mounted(inventory)
    view.build(view.fence())
    _, expected = view.read()
    assert len(inc.inbound([view], (ns, "sample"), inventory[0])) == 3
    assert len(expected) == 3 and all(e.inbound_namespace is None for _, e in expected)
    assert json.loads(expected[0][1].metadata)[13]["content"]["extensions"] == content["extensions"]
    fence = view.fence()
    root = store.get_record(ns, root_key)
    assert store.put_derived_owners_atomically([replace(root, value=inc.encode([]))])
    with pytest.raises(DomainSdkError):
        view.build(fence)
    empty = mounted(())
    empty.build(fence)
    assert empty.read()[1] == []
    for _, edge in expected:
        assert not postings("Out", edge.source)["postings"]
        assert not postings("In", edge.target)["postings"]
    assert store.get_record(ns, source.key).value == source.value
    families = set()
    for tx in store.transactions:
        assert tx["ack"] == "Flush"
        for op in tx["mutations"]:
            key = bytes(op["mutation"]["key"]).decode()
            assert key.startswith(pack.prefix) and "search_op" not in op
            families.add(key.removeprefix(pack.prefix).split("/")[0])
    assert {"owner", "head", "by-record", "registry", "cut", "watermark"} <= families


def test_native_read_retains_cited_edition_after_target_advances(native):
    store, pub = native
    ns, index = "local", "custom-v1"

    def publish(name, value, *, revise=False, basis=(), relations=()):
        head = dict(
            id=name, kind="sample", content={"value": value}, basis=basis, relations=relations
        )
        changes = pub.head_changes(
            store, ns, [head], revise=revise, updated_at="2026-01-01T00:00:00Z"
        )
        (record,) = pub.publish_graph_heads(store, ns, changes, emit_receipt=False)
        return record

    original = publish("target", "before")
    edition = inc.occurrence(original, pub)
    pin = dict(zip(inc.EDITION, edition, strict=True), locator="/content/value")
    source = publish("source", 1, basis=[pin], relations=[dict(relation="cites", target="target")])
    slots = [
        dict(role="item", ordinal=i, polarity="present", selector=selector)
        for i, selector in enumerate(
            [dict(local="/content"), dict(local="/content/value"), dict(cite=0)]
        )
    ]
    group = dict(type="set", index_id=index, context="/content", slots=slots)
    pack = inc.Pack(
        "joint/v1/",
        "wire/1",
        "projector/1",
        lambda row: [group],
        lambda row, resolve: resolve(ns, original.key).value == original.value,
        frozenset({index}),
    )
    mounted, inventory, _, _ = projection_fixture(
        store, pub, source, pack, ["/content", "/content/value", pin["locator"]]
    )
    archive = {tuple(inventory[0]): {(ns, original.key): original}}

    def retained_basis(owner):
        return lambda namespace, key: archive[owner][namespace, key]

    view = mounted(inventory, retained_basis)
    view.build(view.fence())
    before = view.read()
    latest = publish("target", "after", revise=True)
    assert latest.version > original.version
    assert store.get_record(ns, original.key).value == latest.value
    assert view.read() == before
    assert len(view.read((ns, "target"), edition)) == 1
    assert view.read((ns, "target"), inc.occurrence(latest, pub)) == []
    with pytest.raises(DomainSdkError, match="pack verification failed"):
        mounted(inventory).read()
