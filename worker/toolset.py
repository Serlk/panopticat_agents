"""Distribution commands available to all offline jobs."""

import os
import re
from pathlib import Path

BASELINE = [
    "bash",
    "sh",
    "env",
    "git",
    "python3",
    "awk",
    "sed",
    "grep",
    "rg",
    "cat",
    "head",
    "tail",
    "cut",
    "tr",
    "sort",
    "uniq",
    "find",
    "xargs",
    "ls",
    "wc",
    "printf",
    "echo",
    "test",
    "true",
    "false",
    "file",
    "stat",
    "mkdir",
    "rmdir",
    "rm",
    "cp",
    "mv",
    "ln",
    "touch",
    "chmod",
    "pwd",
    "date",
    "sleep",
    "readlink",
    "realpath",
    "dirname",
    "basename",
    "mktemp",
    "diff",
    "patch",
    "tee",
    "od",
    "base64",
    "sha256sum",
    "timeout",
    "seq",
    "which",
    "id",
    "uname",
    "du",
    "df",
    "tar",
    "gzip",
]


def command(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,62}", name):
        return None
    f = Path("/usr/bin") / name
    if not f.is_file() or not os.access(f, os.X_OK):
        return None
    resolved = f.resolve()
    if resolved.is_relative_to("/usr") and not resolved.is_relative_to("/usr/local"):
        return resolved
    return None
