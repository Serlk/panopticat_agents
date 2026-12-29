"""Shell-free access to a pinned text snapshot. No host paths in requests."""

import copy
import hashlib
from contextlib import contextmanager

from . import context, trees
from .policy import require

PAGE = 8192
MAX_FILE = 131072


def validate_request(obj):
    require(type(obj) is dict, "invalid static request")
    if obj.get("tool") == "read_file":
        require(
            set(obj) in ({"tool", "path"}, {"tool", "path", "offset"})
            and isinstance(obj["path"], str)
            and 0 < len(obj["path"]) <= 512
            and type(obj.get("offset", 0)) is int
            and 0 <= obj.get("offset", 0) <= MAX_FILE,
            "invalid file request",
        )
    else:
        require(
            obj.keys() == {"tool", "name"}
            and obj["tool"] == "read_skill"
            and isinstance(obj["name"], str)
            and 0 < len(obj["name"]) <= 63,
            "invalid skill request",
        )


class Reader:
    def __init__(self, t, files, skills):
        require(
            t.get("shared_scope")
            and t["kind"] == t["phase"] == "analyze"
            and t["base_revision"] == t["expected_revision"]
            and set(files) == set(t["paths"])
            and files
            and t["result_revision"] == t["base_hash"] == trees.digest(files),
            "static scope mismatch",
        )
        self.sources = {}
        for name, entry in files.items():
            raw = trees.raw(entry)
            require(
                len(raw) <= MAX_FILE and b"\x00" not in raw, "unsupported static file"
            )
            try:
                self.sources[name] = raw.decode()
            except UnicodeDecodeError:
                raise ValueError("unsupported static file") from None
        self.skills = skills
        self.required = context.required_reads(t["profile"], t.get("owner"))
        require(self.required <= skills.keys(), "missing skill")
        self.pages = {k: set() for k in files}
        self.record = t["attempts"][-1]["inspection"]
        self.revision = t["base_revision"]
        self.calls = 0

    def pending(self, obj):
        # Charge before waiting for a writer. Only enter the returned context
        # after authorization, and keep it open through the database commit.
        validate_request(obj)
        self.calls += 1
        require(self.calls <= 256 + len(self.skills) + 32, "read budget exceeded")
        return self._pending(obj.copy())

    @contextmanager
    def _pending(self, obj):
        # The bridge can refuse an operation and keep serving the same client.
        # Roll back unpublished coverage, but still charge the read budget.
        pages = copy.deepcopy(self.pages)
        record = copy.deepcopy(self.record)
        try:
            yield self._read(obj)
        except BaseException:
            self.pages = pages
            self.record.clear()
            self.record.update(record)
            raise

    def _read(self, obj):
        if obj["tool"] == "read_skill":
            name = obj["name"]
            require(name in self.skills, "unknown skill")
            body = self.skills[name]
            reads = self.record["skills_read"]
            if name not in reads:
                reads.append(name)
            return {
                "name": name,
                "text": body,
                "sha256": hashlib.sha256(body.encode()).hexdigest(),
            }
        name = obj["path"]
        require(name in self.sources, "unknown input")
        text = self.sources[name]
        start = obj.get("offset", 0)
        require(start % PAGE == 0 and (start == 0 or start < len(text)), "invalid page")
        end = start + PAGE
        self.pages[name].add(start)
        if len(self.pages[name]) == max(1, (len(text) + PAGE - 1) // PAGE):
            self.record["files_read"][name] = hashlib.sha256(text.encode()).hexdigest()
        return {
            "path": name,
            "text": text[start:end],
            "revision": self.revision,
            "next_offset": end if end < len(text) else None,
        }

    def check_complete(self):
        require(
            self.required <= set(self.record["skills_read"])
            and self.sources.keys() == self.record["files_read"].keys(),
            "incomplete static read",
        )
