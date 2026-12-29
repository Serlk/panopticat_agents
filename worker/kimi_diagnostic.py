"""Small observations about a failed local invocation. Never a dispatch decision."""

import json
import re

# Diagnostic hints are not a verdict about the provider or the request.
_HINTS = {
    "DNS": r"ENOTFOUND|EAI_AGAIN|name resolution|could not resolve",
    "TLS": r"certificate verify|certificate has expired|TLS handshake|CERT_HAS_EXPIRED|unable to verify the first certificate",
    "TIMEOUT": r"ETIMEDOUT|timed? ?out|deadline exceeded",
    "CONNECT": r"ECONN|ENETUNREACH|fetch failed|connection (?:refused|reset|closed)|unable to connect",
    "SANDBOX": r"^bwrap:|failed to start transient service|failed to connect to bus",
    "RESOURCE": r"out of memory|no space left on device|cannot allocate memory",
    "SESSION": r"SESSION_OCCUPIED|session (?:is )?(?:occupied|already in use)",
    "CONFIG": r"invalid agent file|failed to read agent file|unknown option|unrecognized argument",
}
_LIMIT = 8192


def terminal(raw):
    """Only complete, bounded terminal lines. Never join arbitrary tool output."""
    tail = raw[-_LIMIT:]
    if len(raw) > _LIMIT:
        tail = tail.partition(b"\n")[2]
    lines = tail.rstrip(b" \r\n").split(b"\n")
    if len(lines) > 1 and re.fullmatch(
        rb"[ \t]*retry-after:[ \t]*[0-9]{1,7}[ \t]*", lines[-1], re.IGNORECASE
    ):
        lines.pop()
    return lines[-1].decode("utf-8", "replace").strip()


def hint(raw, *, structured):
    line = terminal(raw)
    if line.startswith("{"):
        try:
            frame = json.loads(line)
        except (ValueError, RecursionError):
            return None
        if (
            not isinstance(frame, dict)
            or frame.get("type") != "error"
            or "role" in frame
        ):
            return None
        if frame.get("code") == "SESSION_OCCUPIED":
            return "SESSION"
        line = frame.get("message")
        if not isinstance(line, str):
            return None
    elif structured or line.startswith(("[", "$")):
        return None
    return next(
        (name for name, rx in _HINTS.items() if re.search(rx, line, re.IGNORECASE)),
        None,
    )


def observe(code, out, err, bridge):
    # This is systemd-run's return code. It may also reflect bwrap or the CLI.
    return {
        "stage": "EXIT" if code else "PARSE",
        "code": code,
        "stdout": bool(out),
        "stderr": bool(err),
        "bridge": bridge,
        "hint": hint(err, structured=False) or hint(out, structured=True) or "UNKNOWN",
    }


def valid(value):
    return (
        type(value) is dict
        and value.keys() == {"stage", "code", "stdout", "stderr", "bridge", "hint"}
        and type(value["code"]) is int
        and 0 <= value["code"] <= 255
        and value["stage"] == ("EXIT" if value["code"] else "PARSE")
        and all(type(value[k]) is bool for k in ("stdout", "stderr", "bridge"))
        and type(value["hint"]) is str
        and (value["hint"] == "UNKNOWN" or value["hint"] in _HINTS)
    )


def fields(attempt):
    detail = attempt.get("kimi_diagnostic")
    if (
        attempt.get("provider") == "kimi"
        and attempt.get("failed") is True
        and valid(detail)
    ):
        return {"kimi_diagnostic": detail.copy()}
    return {}
