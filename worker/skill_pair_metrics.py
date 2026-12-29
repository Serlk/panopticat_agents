"""Owner-only, transient evidence of one actual daily skill prefilter pass."""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Annotated

from pydantic import Field

from . import embedding_profiles, trees
from .policy import Strict, require

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class Label(Strict):
    a: Digest
    b: Digest
    similar: bool


class Sample(Strict):
    independent: bool
    rights_verified: bool
    cases: list[Label] = Field(min_length=2, max_length=48)


def key(a, b):
    return min(a, b), max(a, b)


@dataclass
class Evidence:
    """One bit per ordered version pair, never vectors, scores or descriptions."""

    generation: int
    checked_at: float
    records: list
    vectors: int
    threshold: float
    space: str = embedding_profiles.SPACE
    queue_ms: int | None = None
    ids: dict = field(init=False)
    scopes: dict = field(init=False)
    passed: list = field(init=False)
    shortlist: set = field(default_factory=set)

    def __post_init__(self):
        # The scheduler also counts an unordered digest pair only once. The
        # same bytes may be available in more than one agent scope.
        self.scopes = defaultdict(set)
        for record in self.records:
            self.scopes[record[2]].add(record[3])
        self.ids = {d: i for i, d in enumerate(self.scopes)}
        self.passed = [0] * len(self.ids)

    def hit(self, a, b):
        left, right = key(a, b)
        self.passed[self.ids[left]] |= 1 << self.ids[right]

    def summary(self):
        return {
            "checked_at": self.checked_at,
            "skills": len(self.records),
            "vectors": self.vectors,
            **({"queue_ms": self.queue_ms} if self.queue_ms is not None else {}),
            "passed": sum(bits.bit_count() for bits in self.passed),
            "shortlisted": len(self.shortlist),
            "threshold": self.threshold,
        }


def current(e):
    from . import skill_duplicates as dup

    data = getattr(e, "skill_prefilter", None)
    if data is None:
        return None
    state = e.providers.read(dup.STATE)
    if (
        dup.mode(state) != "OFF"
        and state.get("generation") == data.generation
        and state.get("checked_at") == data.checked_at
        and state.get("state") in ("READY", "PARTIAL")
        and data.space == embedding_profiles.SPACE
        and data.threshold == dup.MIN_SCORE
    ):
        return data
    return None


def matrix(truth, predicted):
    tp = len(truth & predicted)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / len(predicted) if predicted else None,
        "recall": tp / len(truth) if truth else None,
    }


async def evaluate(e, sample, checked_at):
    from . import skill_duplicates as dup

    require(
        sample.independent and sample.rights_verified, "independent labels required"
    )
    evidence = current(e)
    require(evidence and evidence.checked_at == checked_at, "scan changed")
    dup.guard(e, evidence.generation)
    # A missing or changed competitor could have altered the entire shortlist.
    await dup.validate_records(e, evidence.records, evidence.generation)
    truth, passed, seen = set(), set(), set()
    for case in sample.cases:
        a, b = pair = key(case.a, case.b)
        require(
            a != b
            and pair not in seen
            and a in evidence.ids
            and b in evidence.ids
            and evidence.scopes[a] & evidence.scopes[b],
            "invalid comparison",
        )
        seen.add(pair)
        if case.similar:
            truth.add(pair)
        if evidence.passed[evidence.ids[a]] & (1 << evidence.ids[b]):
            passed.add(pair)
    require(0 < len(truth) < len(seen), "both classes required")
    chosen = seen & evidence.shortlist
    require(chosen <= passed, "inconsistent selection")
    require(current(e) is evidence, "scan changed")
    return {
        "cases": len(seen),
        "sample": trees.digest(sorted((a, b, (a, b) in truth) for a, b in seen)),
        "space": evidence.space,
        "checked_at": evidence.checked_at,
        "threshold": evidence.threshold,
        "filter": matrix(truth, passed),
        "shortlist": matrix(truth, chosen),
        "lost_to_cap": len(truth & (passed - chosen)),
    }
