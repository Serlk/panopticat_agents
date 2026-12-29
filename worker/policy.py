import re
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .strata_profiles import GLIMMER, QWEN

Mode = Literal["SAFE", "BALANCED", "AGGRESSIVE"]
ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path.home() / ".config/kimi-worker/config.toml"
KHOME = Path.home() / ".kimi-code"
KIMI = KHOME / "bin/kimi"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Limits(Strict):
    cpu_percent: int = Field(ge=10, le=800)
    memory_mb: int = Field(ge=256, le=16384)
    disk_mb: int = Field(ge=8, le=4096)
    processes: int = Field(ge=8, le=512)
    snapshot_mb: int = Field(ge=1, le=128)


class Project(Strict):
    strata_readonly: bool = False
    strata_codex_fallback: bool = False
    providers: list[str] = ["kimi"]
    identity: str | None = None
    path: str
    test: list[str] = Field(min_length=1)
    require_user_approval: bool = False
    safe_only: bool = False
    exclude: list[str] = []

    @property
    def root(self):
        p = Path(self.path).expanduser()
        if (
            not p.is_absolute()
            or p.resolve() != p
            or not (p / ".git").is_dir()
            or (p / ".git").is_symlink()
        ):
            raise ValueError("plain repository required")
        return p


class GlimmerChecks(Strict):
    """Owner attestation in private daemon settings, never a project override."""

    observed_model: Literal[GLIMMER]
    context: Literal[32768]
    slots: Literal[1]
    vision: Literal[False]
    generation: Literal[True]
    object_schema: Literal[True]
    sequential_tools: Literal[True]
    verified_efforts: list[Literal["low", "low_tools", "high"]] = []


class StrataOptions(Strict):
    admission_bridge: bool = False
    fence_node_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    enabled: bool = False
    model: Literal[QWEN, GLIMMER] = QWEN
    glimmer: GlimmerChecks | None = None

    @model_validator(mode="after")
    def checked_model(self):
        if (self.model == GLIMMER) != (self.glimmer is not None):
            raise ValueError("Glimmer requires separate owner validation")
        return self

    request_timeout_seconds: int = Field(default=300, ge=5, le=300)
    max_turns: int = Field(default=6, ge=1, le=8)


class Settings(Strict):
    registered_cloud_providers: list[Literal["kimi", "codex"]] = []
    agent_rag: bool = True
    mcp_embedding_policy: Literal["standard", "measure", "share"] = "standard"
    rag_advisor_until: int = Field(default=0, ge=0)
    local_order: bool = False
    npu_warm_seconds: int = Field(default=0, ge=0, le=10)
    local_order_codex_fallback: bool = False
    _titles_only: bool = False
    adaptive_routing: bool = True
    codex_supervision: bool = False
    quota_refresh_seconds: int = Field(default=0, ge=0, le=86400)

    @model_validator(mode="after")
    def quota_period(self):
        require(
            self.quota_refresh_seconds == 0 or self.quota_refresh_seconds >= 300,
            "quota refresh too frequent",
        )
        return self

    strata: StrataOptions = Field(default_factory=StrataOptions)
    codex_included_only_confirmed: bool = False
    codex_request_metrics: bool = False
    local_gguf: str = ""
    _tools: list[str] | None = None
    _discard_workspace_changes: bool = False
    _proposal: bool = False
    _static_read: bool = False
    _skill_copies: str | None = None
    default_mode: Mode = "BALANCED"
    max_parallel_tasks: int = Field(ge=1, le=8)
    max_review_iterations: int = Field(ge=1, le=3)
    task_timeout: int = Field(ge=5, le=7200)
    max_output_size: int = Field(ge=4096, le=1048576)
    allowed_projects: dict[str, Project]
    isolation_backend: Literal["bubblewrap-systemd"]
    resource_limits: Limits
    network_policy: Literal["offline-executor"]
    dependency_policy: Literal["offline"]
    workspace_root: str
    log_retention: int = Field(ge=1)
    workspace_retention: int = Field(ge=1)
    require_user_approval: bool
    model_preferences: list[str] = Field(min_length=1, max_length=1)
    quota_cooldown: int = Field(ge=60)
    retry_base: int = Field(ge=5)

    @property
    def state(self):
        return Path(self.workspace_root).expanduser()

    @property
    def bound(self):
        return self.resource_limits.snapshot_mb * 1024**2

    @model_validator(mode="after")
    def check(self):
        if (
            not self.state.is_absolute()
            or self.state.resolve() != self.state
            or not all(
                re.fullmatch("[a-zA-Z0-9_-]{1,48}", k) for k in self.allowed_projects
            )
        ):
            raise ValueError("unsafe config")
        for p in self.allowed_projects.values():
            path = Path(p.path).expanduser()
            if (
                self.state.is_relative_to(path)
                or path.is_relative_to(self.state)
                or ROOT.is_relative_to(path)
            ):
                raise ValueError("project overlaps trusted storage")
        return self


def load(path=CONFIG):
    return Settings.model_validate(tomllib.loads(path.read_text()))


def managed(model):
    # Check provider metadata only. The official CLI alone opens the credential store.
    c = tomllib.loads((KHOME / "config.toml").read_text())
    providers = c.get("providers", {})
    p = providers.get("managed:kimi-code", {})
    m = c.get("models", {}).get(model, {})
    if (
        set(providers) != {"managed:kimi-code"}
        or p.get("api_key")
        or not p.get("oauth")
        or p.get("type") != "kimi"
        or p.get("base_url", "").rstrip("/")
        not in {"https://api.kimi.ai/coding/v1", "https://api.kimi.com/coding/v1"}
        or m.get("provider") != "managed:kimi-code"
        or not re.fullmatch("kimi-code/[a-z0-9.-]+", model)
        or not KIMI.is_file()
        or not (KHOME / "credentials").is_dir()
    ):
        raise ValueError("managed login required")
    # Pass only the official OAuth storage reference and selected model metadata.
    import json

    def section(key, values):
        return (
            "["
            + key
            + "]\n"
            + "".join(
                k + " = " + json.dumps(v, ensure_ascii=False) + "\n"
                for k, v in values.items()
            )
        )

    if set(p["oauth"]) - {"storage", "key", "oauth_host"} or not re.fullmatch(
        r"https://(?:auth\.|www\.)?kimi\.(?:ai|com)/?", p["oauth"].get("oauth_host", "")
    ):
        raise ValueError("unexpected OAuth provider")
    return (
        "default_model = "
        + json.dumps(model)
        + '\n[tools]\nenabled = ["mcp__workspace__*"]\n'
        + section(
            'providers."managed:kimi-code"', {k: p[k] for k in ("type", "base_url")}
        )
        + section('providers."managed:kimi-code".oauth', p["oauth"])
        + section(
            "models." + json.dumps(model),
            {
                k: m[k]
                for k in ("provider", "model", "max_context_size", "capabilities")
                if k in m
            },
        )
    )


SENSITIVE_PATTERN = re.compile(
    rb"(?i)-----BE"
    rb'GIN [^-\n]*PRIVATE KEY|(?:password|passwd|secret|token|api[_-]?key|authorization)\s*[:=]\s*["\x27]?[^\s"\x27]{5,}|(?:sk-|ghp_|AKIA|github_pat_)[a-zA-Z0-9_-]{12,}|Bearer\s+\S+|://[^/\s:]+:[^/\s]+@'
)


def clean(s, n=2000):
    return "".join(
        c
        for c in SENSITIVE_PATTERN.sub(
            b"[redacted]", str(s).encode(errors="replace")
        ).decode(errors="replace")
        if c.isprintable() or c in "\n\t"
    )[:n]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)
