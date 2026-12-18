"""Universal Tier 0 / 1 / 2 incremental O(delta) coverage state machine and 5 coverage meters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .types import (
    COVERAGE_SCHEMA,
    DEFAULT_MAX_CHUNK_BYTES,
    DEFAULT_OVERLAP_BYTES,
    AttestationKey,
    CalibratedScoutSpec,
    CoverageMeters,
    qualify_probe_evidence,
    require,
    seal_document,
    sha256_bytes,
)


@dataclass(frozen=True)
class BlobChunk:
    """One contiguous, UTF-8-safe, content-addressed byte span."""

    chunk_index: int
    start_byte: int
    end_byte: int
    chunk_blob_hash: str
    text: str


@dataclass(frozen=True)
class CoverageTarget:
    """One addressable domain artifact submitted to incremental O(delta) coverage."""

    anchor_id: str
    content: str
    domain: str
    interface_slice_sha256: str = ""


def _align_utf8(raw: bytes, offset: int, *, forward: bool) -> int:
    n = len(raw)
    pos = max(0, min(n, offset))
    if forward:
        while pos < n and (raw[pos] & 0xC0) == 0x80:
            pos += 1
    else:
        while pos > 0 and (raw[pos] & 0xC0) == 0x80:
            pos -= 1
    return pos


def chunk_blob(
    content: str | bytes,
    *,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    overlap_bytes: int = DEFAULT_OVERLAP_BYTES,
) -> list[BlobChunk]:
    """Split >12 KB blobs into contiguous overlapping UTF-8 chunks (No-Middle-Truncation Law)."""
    require(
        64 <= max_chunk_bytes <= DEFAULT_MAX_CHUNK_BYTES, "max_chunk_bytes must be in [64, 12288]"
    )
    require(
        0 <= overlap_bytes < max_chunk_bytes,
        "overlap_bytes must satisfy 0 <= overlap < max_chunk_bytes",
    )

    raw = content.encode("utf-8") if isinstance(content, str) else content
    total = len(raw)
    if total <= max_chunk_bytes:
        return [
            BlobChunk(
                chunk_index=0,
                start_byte=0,
                end_byte=total,
                chunk_blob_hash=sha256_bytes(raw),
                text=raw.decode("utf-8", errors="replace"),
            )
        ]

    chunks: list[BlobChunk] = []
    start = 0
    prev_end = 0
    idx = 0
    while start < total:
        hard_end = min(total, start + max_chunk_bytes)
        if hard_end < total:
            aligned = _align_utf8(raw, hard_end, forward=False)
            # A newline before the previous end would repeat that end; search past it.
            nl = raw.rfind(b"\n", max(start + max_chunk_bytes // 2, prev_end), aligned)
            end = (nl + 1) if nl != -1 else aligned
            # start <= prev_end after the first chunk, so this also covers end <= start.
            if end <= prev_end:
                end = _align_utf8(raw, hard_end, forward=True)
        else:
            end = total
        span = raw[start:end]
        chunks.append(
            BlobChunk(
                chunk_index=idx,
                start_byte=start,
                end_byte=end,
                chunk_blob_hash=sha256_bytes(span),
                text=span.decode("utf-8", errors="replace"),
            )
        )
        if end >= total:
            break
        prev_end = end
        nxt = _align_utf8(raw, max(start + 1, end - overlap_bytes), forward=False)
        start = nxt if nxt > start else end
        # The next chunk can end no later than the forward-aligned start + max_chunk_bytes;
        # step start forward by whole characters until that bound passes prev_end.
        while (
            start < prev_end
            and start + max_chunk_bytes < total
            and _align_utf8(raw, start + max_chunk_bytes, forward=True) <= prev_end
        ):
            start = _align_utf8(raw, start + 1, forward=True)
        idx += 1
    return chunks


def verify_chunk_coverage(chunks: Sequence[BlobChunk], total_bytes: int) -> bool:
    """Return True iff chunks cover [0, total_bytes) contiguously with zero excised middle spans."""
    if not chunks:
        return total_bytes == 0
    if chunks[0].start_byte != 0 or chunks[-1].end_byte != total_bytes:
        return False
    covered = chunks[0].end_byte
    for prev, cur in zip(chunks, chunks[1:], strict=False):
        if cur.start_byte > prev.end_byte:
            return False
        if cur.end_byte <= prev.end_byte and total_bytes > 0:
            return False
        covered = max(covered, cur.end_byte)
    return covered == total_bytes


@dataclass(frozen=True)
class CoverageBatchPolicy:
    """Physical batching policy supplied by the enrolled capability owner."""

    limit: int
    default_size: int

    def __post_init__(self) -> None:
        require(type(self.limit) is int and type(self.default_size) is int,
                "batch policy requires integers")
        require(1 <= self.default_size <= self.limit, "invalid batch policy")


GENERAL_BATCH_POLICY = CoverageBatchPolicy(10, 10)


def validate_tier1_policy(
    *,
    domain: str,
    scout: CalibratedScoutSpec | None,
    mechanism: str,
    batch_size: int,
    policy: CoverageBatchPolicy | None = None,
) -> None:
    """Validate structural coverage batching parameters without model or tier bans."""
    if scout is not None:
        scout.validate()
    require(isinstance(mechanism, str) and bool(mechanism.strip()), "mechanism must be non-empty")
    require(bool(domain.strip()), "domain must be nonempty")
    require(isinstance(policy, CoverageBatchPolicy), "unbound coverage batch policy")
    require(type(batch_size) is int and 1 <= batch_size <= policy.limit,
            f"batch_size must be in [1, {policy.limit}]")


def compute_coverage_meters(
    *,
    total_anchors: int,
    indexed_anchors: int,
    static_flags_open: int,
    stage5_hits: int,
    total_chunks: int,
    fresh_chunks: int,
    escalations_open: int,
    empty_span_chunks: int = 0,
    probe_evidence: Mapping[str, Any] | None = None,
    min_anchors_pct: float = 100.0,
    min_fresh_pct: float = 95.0,
) -> dict[str, Any]:
    """Compute coverage; when supplied, probe evidence must also qualify for completion."""
    require(total_anchors >= 0 and 0 <= indexed_anchors <= total_anchors, "invalid anchor counts")
    require(total_chunks >= 0 and 0 <= fresh_chunks <= total_chunks, "invalid chunk counts")
    require(
        type(empty_span_chunks) is int and 0 <= empty_span_chunks <= total_chunks,
        "invalid empty_span_chunks count",
    )
    fresh_chunks = min(fresh_chunks, total_chunks - empty_span_chunks)
    probe = None if probe_evidence is None else qualify_probe_evidence(probe_evidence)
    require(
        static_flags_open >= 0 and stage5_hits >= 0 and escalations_open >= 0, "counts must be >= 0"
    )

    anchors_pct = 0.0 if total_anchors == 0 else (100.0 * indexed_anchors / total_anchors)
    fresh_pct = 0.0 if total_chunks == 0 else (100.0 * fresh_chunks / total_chunks)
    has_eligible_units = total_anchors > 0 and total_chunks > 0
    has_empty_spans = empty_span_chunks > 0
    done = (
        has_eligible_units
        and not has_empty_spans
        and (probe is None or "incomplete_reason" not in probe)
        and anchors_pct >= min_anchors_pct
        and fresh_pct >= min_fresh_pct
        and static_flags_open == 0
        and stage5_hits == 0
        and escalations_open == 0
    )
    meters = CoverageMeters(
        anchors_pct=anchors_pct,
        static_flags_open=static_flags_open,
        stage5_hits=stage5_hits,
        attestations_fresh_pct=fresh_pct,
        escalations_open=escalations_open,
        ingestion_done=done,
    )
    report: dict[str, Any] = {
        "meters": meters.to_dict(),
        "schema": COVERAGE_SCHEMA,
        "sensor_layer": "sdk_coverage",
        "thresholds": {
            "min_anchors_pct": min_anchors_pct,
            "min_fresh_pct": min_fresh_pct,
        },
        "totals": {
            "fresh_chunks": fresh_chunks,
            "indexed_anchors": indexed_anchors,
            "total_anchors": total_anchors,
            "total_chunks": total_chunks,
            "empty_span_chunks": empty_span_chunks,
        },
    }
    if not has_eligible_units:
        report["incomplete_reason"] = "no_eligible_units"
    elif has_empty_spans:
        report["incomplete_reason"] = "empty_byte_span"
    if probe is not None:
        report["probe_evidence"] = probe
        if "incomplete_reason" in probe:
            report.setdefault("incomplete_reason", probe["incomplete_reason"])
    return seal_document(report)


@dataclass(frozen=True)
class _ChunkAccounting:
    """Chunk counts and the stale-chunk delta gathered across all coverage targets."""

    indexed_anchors: int
    total_chunks: int
    fresh_chunks: int
    empty_span_chunks: int
    delta_items: list[dict[str, Any]]


def _account_chunks(
    targets: Sequence[CoverageTarget],
    cached_set: set[str],
    *,
    sensor_version: str,
    policy_context_sha: str,
    max_chunk_bytes: int,
    overlap_bytes: int,
) -> _ChunkAccounting:
    """Chunk every target, count fresh and empty spans, and collect the stale delta."""
    indexed_anchors = 0
    total_chunks = 0
    fresh_chunks = 0
    empty_span_chunks = 0
    delta_items: list[dict[str, Any]] = []
    for target in targets:
        raw_len = len(target.content.encode("utf-8"))
        indexed_anchors += int(raw_len > 0)
        chunks = chunk_blob(
            target.content, max_chunk_bytes=max_chunk_bytes, overlap_bytes=overlap_bytes
        )
        require(verify_chunk_coverage(chunks, raw_len), f"{target.anchor_id}: chunk coverage gap")
        for ch in chunks:
            total_chunks += 1
            is_empty_span = ch.start_byte == ch.end_byte
            if is_empty_span:
                empty_span_chunks += 1
            key = AttestationKey(
                anchor_id=target.anchor_id,
                chunk_index=ch.chunk_index,
                chunk_blob_hash=ch.chunk_blob_hash,
                interface_slice_sha256=target.interface_slice_sha256,
                sensor_version=sensor_version,
                policy_context_sha=policy_context_sha,
            )
            if not is_empty_span and key.digest() in cached_set:
                fresh_chunks += 1
            else:
                delta_items.append(
                    {
                        "attestation_key": key.to_dict(),
                        "byte_span": [ch.start_byte, ch.end_byte],
                        "domain": target.domain,
                    }
                )
    return _ChunkAccounting(
        indexed_anchors, total_chunks, fresh_chunks, empty_span_chunks, delta_items
    )


def _build_batches(
    delta_items: list[dict[str, Any]],
    batch_size: int,
    mechanism: str,
    scout_dict: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Slice the stale delta into ordered batches carrying the mechanism and scout."""
    return [
        {
            "batch_index": idx // batch_size,
            "item_count": len(delta_items[idx : idx + batch_size]),
            "items": delta_items[idx : idx + batch_size],
            "mechanism": mechanism,
            **({"scout": scout_dict} if scout_dict is not None else {}),
        }
        for idx in range(0, len(delta_items), batch_size)
    ]


def plan_incremental_coverage(
    targets: Sequence[CoverageTarget],
    cached_key_digests: Mapping[str, Any] | set[str] | frozenset[str],
    *,
    sensor_version: str,
    policy_context_sha: str,
    domain: str,
    scout: CalibratedScoutSpec | None = None,
    mechanism: str = "direct",
    batch_size: int | None = None,
    policy: CoverageBatchPolicy | None = None,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    overlap_bytes: int = DEFAULT_OVERLAP_BYTES,
    static_flags_open: int = 0,
    stage5_hits: int = 0,
    escalations_open: int = 0,
    probe_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an O(delta) chunked coverage plan plus the 5 universal Ingestion-Done meters."""
    norm_dom = domain.strip().lower()
    require(isinstance(policy, CoverageBatchPolicy), "unbound coverage batch policy")
    eff_batch = policy.default_size if batch_size is None else batch_size
    validate_tier1_policy(domain=norm_dom, scout=scout, mechanism=mechanism,
                          batch_size=eff_batch, policy=policy)
    cached_set = (
        set(cached_key_digests.keys())
        if isinstance(cached_key_digests, Mapping)
        else set(cached_key_digests)
    )

    accounting = _account_chunks(
        targets,
        cached_set,
        sensor_version=sensor_version,
        policy_context_sha=policy_context_sha,
        max_chunk_bytes=max_chunk_bytes,
        overlap_bytes=overlap_bytes,
    )
    delta_items = accounting.delta_items
    scout_dict = scout.to_dict() if scout is not None else None
    batches = _build_batches(delta_items, eff_batch, mechanism, scout_dict)
    meter_doc = compute_coverage_meters(
        total_anchors=len(targets),
        indexed_anchors=accounting.indexed_anchors,
        static_flags_open=static_flags_open,
        stage5_hits=stage5_hits,
        total_chunks=accounting.total_chunks,
        fresh_chunks=accounting.fresh_chunks,
        escalations_open=escalations_open,
        empty_span_chunks=accounting.empty_span_chunks,
        probe_evidence=probe_evidence,
    )
    policy_doc: dict[str, Any] = {
        "batch_size": eff_batch,
        "domain": norm_dom,
        "max_chunk_bytes": max_chunk_bytes,
        "mechanism": mechanism,
        "no_middle_truncation": True,
        "overlap_bytes": overlap_bytes,
        "policy_context_sha": policy_context_sha,
        "sensor_version": sensor_version,
    }
    if scout_dict is not None:
        policy_doc["scout"] = scout_dict
    plan: dict[str, Any] = {
        "batches": batches,
        "delta_chunks": len(delta_items),
        "meters": meter_doc["meters"],
        "policy": policy_doc,
        "schema": COVERAGE_SCHEMA,
        "sensor_layer": meter_doc["sensor_layer"],
        "totals": meter_doc["totals"],
        "total_chunks": accounting.total_chunks,
    }
    if "incomplete_reason" in meter_doc:
        plan["incomplete_reason"] = meter_doc["incomplete_reason"]
    if "probe_evidence" in meter_doc:
        plan["probe_evidence"] = meter_doc["probe_evidence"]
    return seal_document(plan)
