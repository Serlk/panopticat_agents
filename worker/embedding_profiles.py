"""Read-only encoder manifests. No path, model or instruction from project text."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass

from .local_encoder import ASSETS, LIMIT, MODEL, REVISION
from .policy import require


def digest(data):
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


MANIFEST = {
    "schema": 1,
    "id": MODEL,
    "version": REVISION,
    "assets": ASSETS,
    "architecture": "Gemma3TextModel",
    "backend": "FastFlowLM / AMD XDNA",
    "tokenizer": "BPE",
    "max_positions": 2048,
    "input_chars": 320,
    "batch": 8,
    "request_limit": 32,
    "precision": "q4nx",
    "pooling": "runtime-managed / UNKNOWN",
    "dimensions": 768,
    "projection": "first-256",
    "normalization": "L2 then project then L2",
    "metric": "cosine",
    "format": "float32-le",
    "tasks": ["query", "document", "code_retrieval"],
    "protocol": "memory-v1",
    "runtime_options": {"pmode": "balanced", "model": MODEL},
    "license": "UNVERIFIED",
    "memory_limit": LIMIT,
}
SPACE = digest(MANIFEST)
# Separate a vector space from the two existing ways of constructing document labels.
INDEXES = {
    k: digest([SPACE, k]) for k in ("memory-v3:sections-v2", "structure-v1:memory-v3")
}


# Frozen contract of the two pre-migration tables. Never assign a new
# fingerprint to their existing rows based on the currently installed model.
LEGACY_SPACE = "ae2e918f0948c9cc82b502989c27a369895577aa50e43f58d29a868006d5bbb6"


def bind_legacy(db):
    db.execute(
        "CREATE TABLE IF NOT EXISTS embedding_spaces(namespace TEXT PRIMARY KEY,encoder TEXT NOT NULL, fingerprint TEXT NOT NULL)"
    )
    for name in ("memory-v3:sections-v2", "structure-v1:memory-v3"):
        db.execute(
            "INSERT OR IGNORE INTO embedding_spaces VALUES(?,?,?)",
            (name, LEGACY_SPACE, digest([LEGACY_SPACE, name])),
        )


def compatible(e):
    return SPACE == LEGACY_SPACE and all(
        e.db.execute(
            "SELECT 1 FROM embedding_spaces WHERE namespace=? AND encoder=? AND fingerprint=?",
            (name, SPACE, fp),
        ).fetchone()
        for name, fp in INDEXES.items()
    )


@dataclass(frozen=True)
class Profile:
    id: str
    description: str
    preferred: tuple[str, ...]
    schema: int = 1
    model: str = MODEL
    model_version: str = REVISION
    namespace: str = SPACE
    preprocess: str = "preserve-query-v1"
    documents: str = "path-section-text-v3 / structure-v1"
    chunking: str = "heading, definition or bounded passage"
    max_chars: int = 320
    query_task: str = "query"
    document_task: str = "document"
    strategy: str = "hybrid"
    reranker: str = "evidence-v1"
    metric: str = "cosine"
    ttl: int = 120
    evaluation_k: int = 3

    def summary(self):
        return {**asdict(self), "fingerprint": digest(asdict(self))}


CATALOG = {
    item.id: item
    for item in (
        Profile("generic", "Mixed project evidence", ()),
        Profile("source-code", "Definitions, tests and callers", ("code", "test")),
        Profile(
            "documentation", "Headings, sections and tables", ("doc", "architecture")
        ),
        Profile(
            "architecture",
            "Architecture and design decisions",
            ("architecture", "decision", "doc"),
        ),
        Profile(
            "reverse-engineering",
            "Documented observations and provenance",
            ("doc", "decision"),
        ),
        Profile("binary-analysis", "Recorded binary metadata", ("asset", "doc")),
        Profile("assembly", "Symbols and assembly notes", ("code", "doc")),
        Profile(
            "error-analysis", "Reported errors and issue history", ("issue", "test")
        ),
        Profile("stack-trace", "Exception names and call sites", ("issue", "code")),
        Profile("system-logs", "Sanitized incident records", ("issue", "decision")),
        Profile("task-similarity", "Related task and card titles", ("task", "card")),
        Profile(
            "experience-memory", "Task and decision references", ("task", "decision")
        ),
        Profile("negative-memory", "Recorded failures", ("issue",)),
        Profile("decision-memory", "Decision records", ("decision",)),
        Profile("skill-discovery", "Allowed skill descriptions", ("skill",)),
        Profile(
            "dependency-search",
            "Calls, references and imports",
            ("code", "architecture"),
        ),
        Profile(
            "optimization-discovery",
            "Operational improvement candidates",
            ("issue", "task"),
        ),
        Profile("research", "Relevant references", ("doc", "decision", "task")),
        Profile("asset-metadata", "Tracked asset metadata", ("asset", "doc")),
        Profile(
            "tool-discovery", "Tool descriptions in scoped material", ("skill", "doc")
        ),
    )
}
SPECIAL = {
    "reverse-engineering": {"reverse_engineering"},
    "assembly": {"reverse_engineering", "embedded"},
    "binary-analysis": {"reverse_engineering", "embedded"},
    "system-logs": {
        "infrastructure",
        "system_administration",
        "devops",
        "backend_service",
    },
    "asset-metadata": {"custom_game_engine", "godot_game", "unreal_game", "unity_game"},
}
ACTIONS = {
    "skills": "skill-discovery",
    "similar_issues": "negative-memory",
    "decisions": "decision-memory",
    "related": "task-similarity",
    "symbol": "source-code",
    "dependencies": "dependency-search",
    "impact": "dependency-search",
}
CATEGORIES = {
    "architecture": "architecture",
    "documentation": "documentation",
    "debugging": "error-analysis",
    "log_analysis": "system-logs",
    "binary_analysis": "binary-analysis",
    "source_analysis": "source-code",
    "reverse_engineering": "reverse-engineering",
    "research": "research",
    "optimization": "optimization-discovery",
    "asset_creation": "asset-metadata",
    "testing": "source-code",
    "routine_implementation": "source-code",
    "complex_implementation": "source-code",
}


def available(project_type):
    return {
        k: v
        for k, v in CATALOG.items()
        if k not in SPECIAL or project_type in SPECIAL[k]
    }


def resolve(p, action, query="", override=None):
    from .query_stats import family

    allowed = available(p.project_type)
    requested = override or p.embedding_profiles.get(action)
    if requested:
        require(requested in allowed, "unavailable embedding profile")
        return allowed[requested]
    key = ACTIONS.get(action) or CATEGORIES.get(action)
    if not key:
        if re.search(r"Traceback|Exception\b|\bat \w+\(.*:\d+\)", query):
            key = "stack-trace"
        elif re.search(
            r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b|\.(py|cpp|ts|rs|gd)\b", query
        ):
            key = "source-code"
        else:
            key = {
                "tests": "source-code",
                "architecture": "architecture",
                "performance": "optimization-discovery",
                "dependencies": "dependency-search",
                "debug": "error-analysis",
            }.get(family(action, query))
    return allowed.get(key, allowed["generic"])
