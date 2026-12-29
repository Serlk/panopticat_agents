"""Trusted local backends. No runtime name, URL or model path comes from clients."""

import base64
import time
from typing import Protocol

from . import embedding_profiles as ep
from . import lab_workloads, local_order, retrieval
from .local_encoder import LIMIT, REVISION
from .policy import require


class EmbeddingBackend(Protocol):
    def capabilities(self) -> dict: ...
    def health(self, e) -> str: ...
    async def embed_batch(self, inputs: list[dict], *, space: str) -> list[bytes]: ...


class XdnaBackend:
    """A single-use system socket owns load/unload. Cancelling the caller closes its stream."""

    def __init__(self, transport=None):
        self.transport = transport

    def capabilities(self) -> dict:
        return {
            "space": ep.SPACE,
            "tasks": list(ep.MANIFEST["tasks"]),
            "batch_limit": ep.MANIFEST["request_limit"],
            "lifecycle": "single_request" if self.transport is None else "warm-v1",
            "optional_session": "warm-v1",
            "explicit_load": "UNSUPPORTED",
            "explicit_unload": "UNSUPPORTED",
            "cancel": "disconnect",
            "utilization": None,
        }

    def health(self, e) -> str:
        if not ep.compatible(e):
            return "INCOMPATIBLE"
        if not local_order.enabled(e):
            return "DISABLED"
        if local_order.NPU.locked():
            return "BUSY"
        return "LISTENING" if local_order.present() else "OFFLINE"

    async def embed_batch(self, inputs, *, space):
        from .memory import safe, unpack

        require(lab_workloads.DEVICE.get() is not None, "hardware lease required")
        caps = self.capabilities()
        require(
            space == caps["space"] == ep.LEGACY_SPACE
            and type(inputs) is list
            and 0 < len(inputs) <= caps["batch_limit"]
            and all(
                type(r) is dict
                and set(r) == {"text", "task"}
                and r["task"] in caps["tasks"]
                and type(r["text"]) is str
                and len(r["text"]) <= ep.MANIFEST["input_chars"]
                and safe(r["text"])
                for r in inputs
            ),
            "unsupported embedding inputs",
        )
        send = self.transport or local_order.exchange
        result = await send({"op": "memory-v1", "inputs": inputs})
        require(
            isinstance(result, dict)
            and set(result) == {"revision", "vectors", "peak"}
            and result["revision"] == REVISION
            and type(result["peak"]) is int
            and 0 < result["peak"] <= LIMIT
            and isinstance(result["vectors"], list)
            and len(result["vectors"]) == len(inputs),
            "bad embeddings",
        )
        out = []
        for encoded in result["vectors"]:
            require(
                isinstance(encoded, str) and len(encoded) == 1368, "invalid embedding"
            )
            blob = base64.b64decode(encoded, validate=True)
            unpack(blob)
            out.append(blob)
        return out


class RerankerBackend(Protocol):
    name: str

    def select(self, rows: list, rank: list, parsed, scores: dict) -> list[int]: ...


class Evidence:
    name = "evidence-v1"

    def select(self, rows, rank, parsed, scores):
        return retrieval.select_evidence(rows, rank, parsed, scores)


ENCODER: EmbeddingBackend = XdnaBackend()
EVIDENCE: RerankerBackend = Evidence()


def rerank(rows, rank, parsed, scores, backend: RerankerBackend = EVIDENCE):
    """External scores cannot invent sources. Preserve proof requirements on failure."""
    started = time.perf_counter()
    # Mandatory evidence constraints apply even to a more selective backend.
    allowed = EVIDENCE.select(rows, rank, parsed, scores)
    chosen = allowed
    name = EVIDENCE.name
    if backend is not EVIDENCE and allowed:
        try:
            candidate = backend.select(
                [dict(r) for r in rows], allowed.copy(), parsed, dict(scores)
            )
            require(
                type(candidate) is list
                and all(type(i) is int for i in candidate)
                and sorted(candidate) == sorted(allowed),
                "invalid ranking",
            )
            chosen = candidate
            name = backend.name
        except (ValueError, TypeError, KeyError, IndexError, RuntimeError, OSError):
            name = "fallback:" + EVIDENCE.name
    return chosen, {
        "backend": name,
        "input": len(rank),
        "kept": len(chosen),
        "ms": round(1000 * (time.perf_counter() - started), 3),
    }
