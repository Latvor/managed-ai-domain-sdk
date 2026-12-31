"""Structural checks for a Graph-Flow promotion declaration.

The runtime compiles bounded regular expressions and WebAssembly modules,
checks export signatures and evaluates predicates against the issuing graph.
"""

from __future__ import annotations

import re
from typing import Any

from .types import require, strict_json_loads

_NAME = re.compile(r"[a-zA-Z0-9_-]{1,96}")
_REQUIRED = {"witness", "namespace", "reference", "base", "signals"}


def _name(value: Any) -> bool:
    return isinstance(value, str) and _NAME.fullmatch(value) is not None


def _pointer(path: Any) -> None:
    require(
        isinstance(path, str)
        and path.startswith("/")
        and len(path.encode()) <= 1024
        and not re.search(r"~(?![01])", path),
        "invalid signal JSON pointer",
    )


def validate_signals(raw: bytes) -> bool:
    """Validate the declaration and return whether it needs a WebAssembly module."""
    require(len(raw) <= 128 * 1024, "signal declaration exceeds 128 KiB")
    doc = strict_json_loads(raw, label="graph-flow-signals.json")
    require(
        doc.get("id") == "graph-flow-signals" and doc.get("active") is True,
        "expected active graph-flow-signals declaration",
    )
    binding = doc.get("content")
    require(
        isinstance(binding, dict)
        and binding.keys() >= _REQUIRED
        and binding.keys() <= _REQUIRED | {"namespace_prefix", "target"},
        "invalid signal binding fields",
    )
    require(_name(binding["witness"]) and binding["witness"] != doc["id"], "invalid signal witness")
    require(
        isinstance(binding.get("namespace_prefix", ""), str)
        and ("target" not in binding or _name(binding["target"])),
        "invalid signal scope",
    )
    for key in ("namespace", "reference", "base"):
        _pointer(binding[key])
    signals = binding["signals"]
    require(isinstance(signals, list) and 1 <= len(signals) <= 128, "expected 1..128 signals")
    ids: set[str] = set()
    nodes = patterns = wasm = 0

    def check(expr: Any, depth: int) -> None:
        nonlocal nodes, patterns, wasm
        nodes += 1
        require(nodes <= 512 and depth <= 16, "signal evaluator budget exceeded")
        require(isinstance(expr, dict) and len(expr) == 1, "expected one evaluator")
        op, arg = next(iter(expr.items()))
        if op in ("all", "any"):
            require(isinstance(arg, list) and 1 <= len(arg) <= 64, "invalid signal operands")
            for child in arg:
                check(child, depth + 1)
        elif op in ("not", "graph_health_labels", "secret_shape_count"):
            check(arg, depth + 1)
        elif op == "at":
            require(isinstance(arg, dict) and arg.keys() == {"path", "evaluator"}, "invalid at")
            _pointer(arg["path"])
            check(arg["evaluator"], depth + 1)
        elif op == "wasm":
            wasm += 1
            require(wasm <= 16, "wasm evaluator budget exceeded")
            require(
                isinstance(arg, dict) and arg.keys() == {"export"} and _name(arg["export"]),
                "invalid wasm export",
            )
        elif op == "regex_bounded":
            patterns += 1
            if isinstance(arg, str):
                arg = {"pattern": arg, "max_bytes": 4096}
            require(
                patterns <= 16
                and isinstance(arg, dict)
                and arg.keys() == {"pattern", "max_bytes"}
                and isinstance(arg["pattern"], str)
                and len(arg["pattern"].encode()) <= 256
                and type(arg["max_bytes"]) is int
                and 1 <= arg["max_bytes"] <= 4096,
                "invalid bounded pattern",
            )
        elif op in ("uint_at_least", "uint_at_most", "len_eq", "len_gte"):
            require(type(arg) is int and 0 <= arg < 2**64, "expected unsigned signal operand")
        elif op in ("number_equals", "gt", "gte", "lt", "lte"):
            require(type(arg) in (int, float), "expected numeric signal operand")
        elif op == "exists":
            require(type(arg) is bool, "expected boolean signal operand")
        elif op == "in":
            require(isinstance(arg, list) and 1 <= len(arg) <= 128, "invalid signal choices")
        else:
            require(op == "equals", f"unknown signal evaluator {op!r}")

    for signal in signals:
        require(
            isinstance(signal, dict) and signal.keys() == {"id", "path", "evaluator"},
            "invalid signal fields",
        )
        name = signal["id"]
        require(_name(name) and name not in ids, "invalid or duplicate signal id")
        ids.add(name)
        _pointer(signal["path"])
        check(signal["evaluator"], 1)
    return wasm > 0
