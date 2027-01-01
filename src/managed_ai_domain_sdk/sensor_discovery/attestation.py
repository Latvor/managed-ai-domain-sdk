"""Content-addressed chunked transducer attestation (O(delta) planner).

Enforces:
1. No-Middle-Truncation Law: blobs larger than 12 KB (12,288 bytes) are split
   into contiguous overlapping chunks with 100% byte coverage and zero excised
   middle spans.
2. Content-Addressed Keying: every chunk is keyed by
   (anchor_id, chunk_index, chunk_blob_hash, sensor_version, policy_context_sha)
   plus optional S1 1-hop exported interface-signature slice hash.
3. Batch-Density & Model-Floor Law: Code batches are capped at <= 5 targets per
   call; solo low-tier models (flash_lite) are prohibited; Mechanism A on flash
   (or higher validated tier) is required.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

DEFAULT_MAX_CHUNK_BYTES = 12288
DEFAULT_OVERLAP_BYTES = 1024
CODE_MAX_BATCH_SIZE = 5
GENERAL_MAX_BATCH_SIZE = 10

PROHIBITED_SOLO_MODELS: frozenset[str] = frozenset(
    {
        "flash_lite",
        "flash-lite",
    }
)
ALLOWED_MECHANISMS: frozenset[str] = frozenset(
    {
        "A_direct_triad",
        "A_direct_triad_with_repo_invariants",
        "mechanism_a",
    }
)


class AttestationPolicyError(ValueError):
    """Raised when an attestation plan violates model-floor, batch-density, or chunking invariants."""


@dataclass(frozen=True)
class BlobChunk:
    """One contiguous, content-addressed byte span of a source blob."""

    chunk_index: int
    start_byte: int
    end_byte: int
    chunk_blob_hash: str
    text: str


@dataclass(frozen=True)
class AttestationKey:
    """Canonical content-addressed attestation cache key."""

    anchor_id: str
    chunk_index: int
    chunk_blob_hash: str
    sensor_version: str
    policy_context_sha: str
    interface_slice_sha256: str = ""

    def as_tuple(self) -> tuple[str, int, str, str, str, str]:
        return (
            self.anchor_id,
            self.chunk_index,
            self.chunk_blob_hash,
            self.sensor_version,
            self.policy_context_sha,
            self.interface_slice_sha256,
        )

    def digest(self) -> str:
        payload = "|".join(
            (
                self.anchor_id,
                str(self.chunk_index),
                self.chunk_blob_hash,
                self.sensor_version,
                self.policy_context_sha,
                self.interface_slice_sha256,
            )
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "anchor_id": self.anchor_id,
            "chunk_blob_hash": self.chunk_blob_hash,
            "chunk_index": self.chunk_index,
            "key_sha256": self.digest(),
            "policy_context_sha": self.policy_context_sha,
            "sensor_version": self.sensor_version,
        }
        if self.interface_slice_sha256:
            out["interface_slice_sha256"] = self.interface_slice_sha256
        return out


@dataclass(frozen=True)
class AttestationTarget:
    """One artifact/file submitted for chunked O(delta) attestation."""

    anchor_id: str
    content: str
    domain: str
    interface_slice_sha256: str = ""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def validate_model_and_batch_policy(
    *,
    domain: str,
    model: str,
    mechanism: str,
    batch_size: int,
) -> None:
    """Enforce Model-Floor Law (prohibit flash_lite solo) and Batch-Density Law (<=5 for code)."""
    norm_model = model.strip().lower()
    if not norm_model or norm_model in PROHIBITED_SOLO_MODELS or "flash_lite" in norm_model or "flash-lite" in norm_model:
        raise AttestationPolicyError(
            f"model {model!r} is prohibited for solo transducer attestation; minimum validated floor is 'flash'"
        )
    if mechanism not in ALLOWED_MECHANISMS:
        raise AttestationPolicyError(
            f"mechanism {mechanism!r} is not an allowed Mechanism A contract ({sorted(ALLOWED_MECHANISMS)})"
        )
    if batch_size < 1:
        raise AttestationPolicyError("batch_size must be >= 1")
    norm_domain = domain.strip().lower()
    if norm_domain == "code" and batch_size > CODE_MAX_BATCH_SIZE:
        raise AttestationPolicyError(
            f"code domain batch_size={batch_size} violates Batch-Density Law (max {CODE_MAX_BATCH_SIZE})"
        )
    if norm_domain != "code" and batch_size > GENERAL_MAX_BATCH_SIZE:
        raise AttestationPolicyError(
            f"{norm_domain} domain batch_size={batch_size} exceeds max {GENERAL_MAX_BATCH_SIZE}"
        )


def _align_utf8_boundary(raw: bytes, offset: int, *, forward: bool) -> int:
    """Adjust byte offset so it never splits a multi-byte UTF-8 character."""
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
    """Split content into contiguous overlapping UTF-8 chunks with zero middle truncation."""
    if max_chunk_bytes < 64:
        raise AttestationPolicyError("max_chunk_bytes must be >= 64")
    if overlap_bytes < 0 or overlap_bytes >= max_chunk_bytes:
        raise AttestationPolicyError("overlap_bytes must satisfy 0 <= overlap_bytes < max_chunk_bytes")

    raw = content.encode("utf-8") if isinstance(content, str) else content
    n = len(raw)
    if n <= max_chunk_bytes:
        text = raw.decode("utf-8", errors="replace")
        return [
            BlobChunk(
                chunk_index=0,
                start_byte=0,
                end_byte=n,
                chunk_blob_hash=sha256_bytes(raw),
                text=text,
            )
        ]

    chunks: list[BlobChunk] = []
    start = 0
    prev_end = 0
    idx = 0
    while start < n:
        hard_end = min(n, start + max_chunk_bytes)
        if hard_end < n:
            aligned_end = _align_utf8_boundary(raw, hard_end, forward=False)
            # A newline before the previous end would repeat that end; search past it.
            nl = raw.rfind(b"\n", max(start + max_chunk_bytes // 2, prev_end), aligned_end)
            end = (nl + 1) if nl != -1 else aligned_end
            # start <= prev_end after the first chunk, so this also covers end <= start.
            if end <= prev_end:
                end = _align_utf8_boundary(raw, hard_end, forward=True)
        else:
            end = n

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
        if end >= n:
            break
        prev_end = end
        next_start = _align_utf8_boundary(raw, max(start + 1, end - overlap_bytes), forward=False)
        if next_start <= start:
            next_start = end
        start = next_start
        # The next chunk can end no later than the forward-aligned start + max_chunk_bytes;
        # step start forward by whole characters until that bound passes prev_end.
        while (
            start < prev_end
            and start + max_chunk_bytes < n
            and _align_utf8_boundary(raw, start + max_chunk_bytes, forward=True) <= prev_end
        ):
            start = _align_utf8_boundary(raw, start + 1, forward=True)
        idx += 1

    return chunks


def verify_chunk_coverage(chunks: Sequence[BlobChunk], total_bytes: int) -> bool:
    """Return True iff chunks cover [0, total_bytes) contiguously with zero middle gaps."""
    if not chunks:
        return total_bytes == 0
    if chunks[0].start_byte != 0 or chunks[-1].end_byte != total_bytes:
        return False
    covered_end = chunks[0].end_byte
    for prev, cur in zip(chunks, chunks[1:]):
        if cur.start_byte > prev.end_byte:
            return False
        if cur.end_byte <= prev.end_byte and total_bytes > 0:
            return False
        covered_end = max(covered_end, cur.end_byte)
    return covered_end == total_bytes


def strip_rust_cfg_test(source: str) -> str:
    """Remove inline #[cfg(test)] mod ... { ... } blocks for production-only signature/sensor scans."""
    lines = source.splitlines(keepends=True)
    out: list[str] = []
    skipping = False
    brace_depth = 0
    seen_brace = False
    for line in lines:
        if not skipping and re.match(r"^\s*#\[cfg\(\s*test\s*\)\]", line):
            skipping = True
            brace_depth = 0
            seen_brace = False
            continue
        if skipping:
            opens = line.count("{")
            closes = line.count("}")
            if opens > 0:
                seen_brace = True
            brace_depth += opens - closes
            if seen_brace and brace_depth <= 0:
                skipping = False
            elif not seen_brace and line.strip().endswith(";"):
                skipping = False
            continue
        out.append(line)
    return "".join(out)


def compute_interface_sig_sha256(language: str, source: str) -> str:
    """Compute S1 exported interface-signature hash excluding private implementation bodies."""
    lang = language.strip().lower()
    sigs: list[str] = []
    if lang == "rust":
        prod = strip_rust_cfg_test(source)
        pattern = re.compile(r"^\s*pub(?:\([^)]*\))?\s+(?:async\s+)?(?:fn|struct|enum|trait|type|const)\s+[A-Za-z0-9_<>:(),\s&'*-]+")
        for line in prod.splitlines():
            m = pattern.match(line)
            if m:
                sigs.append(re.sub(r"\s+", " ", m.group(0).split("{")[0].strip()))
    elif lang == "go":
        pattern = re.compile(r"^\s*(?:func\s+(?:\([^)]*\)\s*)?[A-Z][A-Za-z0-9_]*\s*\([^)]*\)[^{]*|type\s+[A-Z][A-Za-z0-9_]*\b[^{]*)")
        for line in source.splitlines():
            m = pattern.match(line)
            if m:
                sigs.append(re.sub(r"\s+", " ", m.group(0).strip()))
    elif lang == "python":
        pattern = re.compile(r"^(?:async\s+def|def|class)\s+[A-Za-z][A-Za-z0-9_]*[^:]*:")
        for line in source.splitlines():
            if line.startswith(("def _", "async def _", "class _")):
                continue
            m = pattern.match(line)
            if m:
                sigs.append(re.sub(r"\s+", " ", m.group(0).strip()))
    elif lang in ("typescript", "javascript", "ts", "js"):
        pattern = re.compile(r"^\s*export\s+(?:default\s+)?(?:async\s+)?(?:function|class|interface|type|const|enum)\s+[A-Za-z0-9_<>:(),\s=&|]+")
        for line in source.splitlines():
            m = pattern.match(line)
            if m:
                sigs.append(re.sub(r"\s+", " ", m.group(0).split("{")[0].split("=")[0].strip()))
    else:
        sigs.append(sha256_text(source))
    canonical = "\n".join(sorted(set(sigs))).encode("utf-8")
    return sha256_bytes(canonical)


def compute_interface_slice_sha256(neighbor_sigs: Sequence[tuple[str, str, str]]) -> str:
    """Compute S1 1-hop neighbor interface-signature slice hash from (neighbor_path, edge_kind, sig_sha)."""
    rows = sorted((str(p), str(k), str(s)) for p, k, s in neighbor_sigs)
    canonical = "\n".join(f"{p}|{k}|{s}" for p, k, s in rows).encode("utf-8")
    return sha256_bytes(canonical)


def plan_delta_batches(
    targets: Sequence[AttestationTarget],
    cached_key_digests: Mapping[str, Any] | set[str] | frozenset[str],
    *,
    sensor_version: str,
    policy_context_sha: str,
    domain: str,
    model: str = "flash",
    mechanism: str = "A_direct_triad_with_repo_invariants",
    batch_size: int | None = None,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    overlap_bytes: int = DEFAULT_OVERLAP_BYTES,
) -> dict[str, Any]:
    """Build an O(delta) chunked dispatch manifest honoring No-Middle-Truncation and Batch-Density laws."""
    norm_domain = domain.strip().lower()
    effective_batch = batch_size if batch_size is not None else (
        CODE_MAX_BATCH_SIZE if norm_domain == "code" else GENERAL_MAX_BATCH_SIZE
    )
    validate_model_and_batch_policy(
        domain=norm_domain,
        model=model,
        mechanism=mechanism,
        batch_size=effective_batch,
    )
    cached_set = set(cached_key_digests.keys()) if isinstance(cached_key_digests, Mapping) else set(cached_key_digests)

    total_chunks = 0
    cache_hits = 0
    delta_items: list[dict[str, Any]] = []
    chunk_summaries: list[dict[str, Any]] = []

    for target in targets:
        raw_bytes = len(target.content.encode("utf-8"))
        chunks = chunk_blob(target.content, max_chunk_bytes=max_chunk_bytes, overlap_bytes=overlap_bytes)
        if not verify_chunk_coverage(chunks, raw_bytes):
            raise AttestationPolicyError(f"{target.anchor_id}: chunk coverage check failed")
        chunk_summaries.append(
            {
                "anchor_id": target.anchor_id,
                "bytes": raw_bytes,
                "chunk_count": len(chunks),
                "full_coverage_verified": True,
            }
        )
        for ch in chunks:
            total_chunks += 1
            key = AttestationKey(
                anchor_id=target.anchor_id,
                chunk_index=ch.chunk_index,
                chunk_blob_hash=ch.chunk_blob_hash,
                sensor_version=sensor_version,
                policy_context_sha=policy_context_sha,
                interface_slice_sha256=target.interface_slice_sha256,
            )
            kdig = key.digest()
            if kdig in cached_set:
                cache_hits += 1
                continue
            delta_items.append(
                {
                    "attestation_key": key.to_dict(),
                    "byte_span": [ch.start_byte, ch.end_byte],
                    "chunk_bytes": ch.end_byte - ch.start_byte,
                    "domain": target.domain,
                }
            )

    batches: list[dict[str, Any]] = []
    for i in range(0, len(delta_items), effective_batch):
        group = delta_items[i : i + effective_batch]
        batches.append(
            {
                "batch_index": len(batches),
                "item_count": len(group),
                "items": group,
                "mechanism": mechanism,
                "model": model,
            }
        )

    delta_count = len(delta_items)
    hit_ratio = (cache_hits / total_chunks) if total_chunks > 0 else 1.0
    delta_frac = (delta_count / total_chunks) if total_chunks > 0 else 0.0
    return {
        "format": "delta-dispatch-manifest/1",
        "policy": {
            "batch_size": effective_batch,
            "domain": norm_domain,
            "max_chunk_bytes": max_chunk_bytes,
            "mechanism": mechanism,
            "model": model,
            "no_middle_truncation": True,
            "overlap_bytes": overlap_bytes,
            "policy_context_sha": policy_context_sha,
            "sensor_version": sensor_version,
        },
        "summary": {
            "batch_count": len(batches),
            "cache_hit_chunks": cache_hits,
            "cache_hit_ratio": round(hit_ratio, 6),
            "delta_chunks": delta_count,
            "delta_fraction": round(delta_frac, 6),
            "target_count": len(targets),
            "total_chunks": total_chunks,
        },
        "target_chunks": chunk_summaries,
        "batches": batches,
    }
