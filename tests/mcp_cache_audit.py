"""Independent recount of one offline MCP replay, including under python -I."""

import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from worker.cache_evidence import audit, pinned, require, unique


def main():
    try:
        # A failed experiment followed by its control emits two lines. Never
        # accept only the final successful line or print an untrusted message.
        raw = sys.stdin.buffer.read(65537)
        require(len(raw) <= 65536)
        report = json.loads(raw, object_pairs_hook=unique)
        result = audit(report, pinned("control"))
    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OSError,
        RecursionError,
        OverflowError,
    ):
        print("INVALID_EVIDENCE", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
