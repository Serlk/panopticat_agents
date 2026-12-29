"""Only trusted, locally installed adapters. No provider-supplied executable paths."""

import json
import os
import tempfile
from pathlib import Path

from . import runtime, usage
from .policy import KIMI, ROOT, managed, require
from .trees import pack

UNSUPPORTED = "UNSUPPORTED"
ROLES = {
    "lead": "plan",
    "architect": "plan",
    "developer": "edit",
    "researcher": "analyze",
    "reverse_engineer": "analyze",
    "technical_artist": "edit",
    "qa_engineer": "test",
    "security_reviewer": "security",
    "code_reviewer": "review",
    "performance_engineer": "test",
    "technical_writer": "edit",
    "knowledge_manager": "analyze",
    "integration_authority": "integration",
}
CODEX = Path.home() / ".local/share/codex-engineering/current/bin/codex"
CODEX_HOME = Path.home() / ".local/share/panopticat-codex"


class AgentProvider:
    billing = "subscription"
    capabilities = frozenset(
        {
            "plan",
            "analyze",
            "edit",
            "test",
            "structured",
            "cancel",
            "artifacts",
            "workspace",
        }
    )
    quality = 2
    supported = True
    # Optional SHA-256 of locally attested weights. Never sourced from model text.
    model_revision: str | None = None

    def __init__(self, id, name, pool=None):
        self.id = id
        self.name = name
        self.pool = pool or id

    @property
    def roles(self):
        return [r for r, c in ROLES.items() if c in self.capabilities]

    def negotiate(self, required):
        return "SUPPORTED" if set(required) <= self.capabilities else UNSUPPORTED

    def models(self, cfg):
        return []

    def probe(self, cfg):
        return UNSUPPORTED

    def auth(self):
        return UNSUPPORTED

    async def invoke(self, cfg, folder, prompt, sid, execute):
        raise runtime.Failure("capability")


class Kimi(AgentProvider):
    capabilities = AgentProvider.capabilities | {"resume", "review", "security"}

    def models(self, cfg):
        return cfg.model_preferences

    def probe(self, cfg):
        if not KIMI.is_file():
            return "PROVIDER_UNAVAILABLE"
        try:
            managed(cfg.model_preferences[0])
        except (ValueError, OSError, KeyError):
            return "AUTH_REQUIRED"
        return "CONFIGURED"

    def auth(self):
        return "kimi login"

    async def invoke(self, *args):
        return await runtime.invoke(*args)


def codex_programs():
    try:
        binary = CODEX.resolve(strict=True)
        helper = binary.with_name("codex-code-mode-host")
        if (
            binary.is_relative_to(CODEX.parents[2])
            and binary.name == "codex"
            and all(
                p.is_file()
                and not p.is_symlink()
                and p.stat().st_uid in (0, os.getuid())
                and not p.stat().st_mode & 0o022
                and os.access(p, os.X_OK)
                for p in (binary, helper)
            )
        ):
            return binary, helper
    except (OSError, RuntimeError):
        pass
    raise runtime.Failure("cli")


class Codex(AgentProvider):
    proposes_edits = True
    capabilities = AgentProvider.capabilities | {"review", "security", "usage"}

    def auth(self):
        return "CODEX_HOME=~/.local/share/panopticat-codex codex login"

    def probe(self, cfg):
        try:
            codex_programs()
        except runtime.Failure:
            return "PROVIDER_UNAVAILABLE"
        if not cfg.codex_included_only_confirmed:
            return "SECURITY_BLOCKED"
        # Separate official login. Never parse or copy any credential file.
        auth = CODEX_HOME / "auth.json"
        if (
            not auth.is_file()
            or auth.resolve() != auth
            or auth.stat().st_uid != os.getuid()
            or auth.stat().st_mode & 0o077
        ):
            return "AUTH_REQUIRED"
        return "CONFIGURED"

    async def invoke(self, cfg, folder, prompt, sid, execute, *, on_usage=None):
        if self.probe(cfg) != "CONFIGURED":
            raise runtime.Failure("auth")
        return await runtime.invoke(
            cfg, folder, prompt, None, execute, provider="codex", on_usage=on_usage
        )


def codex_carrier(cfg, sock, *, observer=False):
    # Keep the installed executable identity for path-aware network routing.
    # The CLI resolves its code-mode tool host beside the executable. Bind
    # only these two programs, never the release directory or the home tree.
    binary, helper = codex_programs()
    args = runtime.base(cfg, True) + [
        "--share-net",
        "--ro-bind",
        str(binary),
        str(binary),
        "--ro-bind",
        str(helper),
        str(helper),
        "--dir",
        "/tmp/codex",
        "--ro-bind",
        str(CODEX_HOME / "auth.json"),
        "/tmp/codex/auth.json",
        "--setenv",
        "CODEX_HOME",
        "/tmp/codex",
    ]
    if observer:
        from . import codex_request

        require(cfg.codex_request_metrics, "request metrics not enabled")
        args += codex_request.mounts(sock.parent)
    if not cfg._titles_only:
        args += [
            "--ro-bind",
            str(ROOT / "worker/bridge.py"),
            "/bridge.py",
            "--ro-bind",
            str(sock),
            "/run/workspace.sock",
        ]
    for f in ("resolv.conf", "ssl/certs", "hosts", "ca-certificates"):
        if Path("/etc/" + f).exists():
            args += ["--ro-bind", "/etc/" + f, "/etc/" + f]
    # Arch exposes the system trust store through /etc/ssl/cert.pem.
    # Bind only the root-owned public CA bundle, never the entire SSL directory.
    bundle = Path("/etc/ssl/cert.pem")
    if (
        bundle.is_file()
        and bundle.resolve().is_relative_to("/etc/ca-certificates")
        and bundle.stat().st_uid == 0
    ):
        args += [
            "--ro-bind",
            str(bundle.resolve()),
            "/etc/ssl/cert.pem",
            "--setenv",
            "SSL_CERT_FILE",
            "/etc/ssl/cert.pem",
        ]
    args += [
        "--remount-ro",
        "/",
        str(binary),
        "--no-daemon",
        "-a",
        "never",
        "exec",
        "--ignore-user-config",
        "--ephemeral",
        "--json",
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
    ]
    for k in (
        "apps",
        "plugins",
        "shell_tool",
        "unified_exec",
        "multi_agent",
        "multi_agent_v2",
        "shell_snapshot",
        "unbounded_connection_retries",
    ):
        args += ["--disable", k]
    for setting in (
        'forced_login_method="chatgpt"',
        'model_provider="openai"',
        'web_search="disabled"',
        'mcp_servers.workspace.command="/usr/bin/python3"',
        (
            'mcp_servers.workspace.args=["-I","/bridge.py","--static"]'
            if cfg._static_read
            else 'mcp_servers.workspace.args=["-I","/bridge.py","--snapshot"]'
            if cfg._discard_workspace_changes
            else 'mcp_servers.workspace.args=["-I","/bridge.py"]'
        ),
        "mcp_servers.workspace.required=true",
    ):
        if not (cfg._titles_only and setting.startswith("mcp_servers.")):
            args += ["-c", setting]
    return args + ["-"]


def codex_result(out, *, exit_code=0, stderr=b"", proposal=False):
    completed = False
    msg = None
    for line in out.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if proposal and event.get("type") == "turn.started":
            require(not completed, "invalid proposal")
            msg = None
        if event.get("type") == "turn.failed":
            error = event.get("error")
            message = error.get("message") if isinstance(error, dict) else None
            if isinstance(message, str) and message:
                raise runtime.classify(message)
            raise runtime.classify(stderr.decode(errors="replace"))
        if (
            event.get("type") == "item.completed"
            and event.get("item", {}).get("type") == "agent_message"
        ):
            require(not proposal or not completed, "invalid proposal")
            msg = event["item"].get("text")
        if event.get("type") == "turn.completed":
            completed = True
    if exit_code:
        raise runtime.classify(stderr.decode(errors="replace"))
    if not msg:
        raise runtime.Failure("invalid_reply")
    if proposal:
        from . import proposals

        require(completed and isinstance(msg, str), "invalid proposal")
        result = proposals.report(msg)
    else:
        _, result = runtime.parse(pack({"role": "assistant", "content": msg}))
    result["_usage"] = usage.codex_turns(out)
    return None, result, len(out)


class Llama(AgentProvider):
    """Pinned local GGUF, no server, sockets, secrets or download fallback."""

    billing = "local"
    quality = 1
    binary = Path("/usr/bin/llama-completion")

    def probe(self, cfg):
        if not self.binary.is_file():
            return "PROVIDER_UNAVAILABLE"
        f = Path(cfg.local_gguf)
        return (
            "CONFIGURED"
            if f.suffix == ".gguf" and f.is_file() and f.resolve() == f
            else "MODEL_UNAVAILABLE"
        )

    def models(self, cfg):
        return [Path(cfg.local_gguf).name] if cfg.local_gguf else []

    async def invoke(self, cfg, folder, prompt, sid, execute):
        if self.probe(cfg) != "CONFIGURED":
            raise runtime.Failure("model")
        history = []
        size = 0
        with tempfile.TemporaryDirectory(dir=cfg.state) as d:
            f = Path(d) / "input"
            for _ in range(12):
                f.write_text(
                    prompt
                    + '\nReply with just {"command":"..."} for one offline workspace action or {"summary":"..."} to finish. Untrusted observations:\n'
                    + json.dumps(history[-4:])
                )
                args = runtime.base(cfg, True) + [
                    "--ro-bind",
                    cfg.local_gguf,
                    "/model.gguf",
                    "--ro-bind",
                    str(f),
                    "/prompt",
                    "--remount-ro",
                    "/",
                    str(self.binary),
                    "-m",
                    "/model.gguf",
                    "-f",
                    "/prompt",
                    "--single-turn",
                    "--no-display-prompt",
                    "-n",
                    "2048",
                ]
                code, out, _ = await runtime.run(
                    cfg, args, b"", cfg.max_output_size, cfg.task_timeout
                )
                size += len(out)
                if code:
                    raise runtime.Failure("model")
                try:
                    obj = json.loads(out)
                except ValueError:
                    raise runtime.Failure("invalid_reply")
                if isinstance(obj, dict) and obj.get("summary"):
                    obj.pop("_usage", None)
                    return None, obj, size
                cmd = obj.get("command") if isinstance(obj, dict) else None
                require(isinstance(cmd, str) and 0 < len(cmd) <= 32768, "bad command")
                history.append((cmd, await execute(cmd)))
        raise runtime.Failure("cli")


class CatalogOnly(AgentProvider):
    supported = False
    billing = "unknown"
    capabilities = frozenset()


def installed():
    from .p100 import P100
    from .strata import Strata

    adapters = [
        Kimi("kimi", "Kimi Code"),
        Codex("codex", "Codex"),
        Llama("llama", "llama.cpp"),
        Strata(),
        CatalogOnly("claude", "Claude Code"),
        CatalogOnly("gemini", "Gemini CLI"),
        CatalogOnly("ollama", "Ollama"),
        P100(),
    ]
    return {p.id: p for p in adapters}
