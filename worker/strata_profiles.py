"""One fixed Strata origin and lease. Deployment identity is not a request option."""

from dataclasses import dataclass
from types import MappingProxyType

QWEN = "qwen4-35b-a3b-compact"
# Candidate node contract. Not an observation of /v1/models.
GLIMMER = "glimmer-gsq-rco-iq3_xxs"


@dataclass(frozen=True)
class Deployment:
    model: str
    manual: str
    automatic: str

    def filename(self, auto):
        return self.automatic if auto else self.manual

    def accepts(self, status):
        return (
            status.get("model") == self.model
            and status.get("context") == 32768
            and type(status.get("auto")) is bool
            and status.get("profile") == self.filename(status["auto"])
        )


DEPLOYMENTS = MappingProxyType(
    {
        QWEN: Deployment(QWEN, "compact-32.json", "auto-32.json"),
        GLIMMER: Deployment(GLIMMER, "glimmer-32.json", "auto-glimmer-32.json"),
    }
)
FILES = tuple(name for p in DEPLOYMENTS.values() for name in (p.manual, p.automatic))


def binding(options):
    # Snapshot all checked operations. Never retain a mutable Settings object.
    if options.model == QWEN and options.glimmer is None:
        return (QWEN, frozenset())
    if options.model != GLIMMER or not options.glimmer:
        raise ValueError("invalid Strata profile")
    proof = type(options.glimmer).model_validate(options.glimmer.model_dump())
    return (GLIMMER, frozenset(proof.verified_efforts))
