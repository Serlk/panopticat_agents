"""Local Strata worker observations. No messages, file names or model text."""

from dataclasses import asdict, dataclass, fields


@dataclass(slots=True)
class Metrics:
    attempts: int = 1
    budget_peak: int = 0
    budget_refusals: int = 0
    posts: int = 0
    replies: int = 0
    length_stops: int = 0
    final_tool_requests: int = 0
    pages: int = 0
    page_bytes: int = 0
    pending_pages: int = 0
    pending_bytes: int = 0
    reasoning_reports: int = 0
    reasoning_tokens: int = 0

    def page(self, text):
        # Count sanitized UTF-8 once, even if later prompts repeat this page.
        size = len(text.encode())
        self.pages += 1
        self.page_bytes += size
        self.pending_pages += 1
        self.pending_bytes += size

    def posting(self):
        # Just before HTTP transport. Neither delivery nor consumption is implied.
        self.posts += 1
        self.pending_pages = self.pending_bytes = 0

    def reply(self, envelope):
        self.replies += 1
        choices = envelope.get("choices")
        if (
            isinstance(choices, list)
            and len(choices) == 1
            and isinstance(choices[0], dict)
        ):
            self.length_stops += int(choices[0].get("finish_reason") == "length")
        raw = envelope.get("usage")
        if not isinstance(raw, dict):
            return
        details = raw.get("completion_tokens_details")
        if not isinstance(details, dict):
            return
        total, subset = raw.get("completion_tokens"), details.get("reasoning_tokens")
        if (
            type(total) is int
            and type(subset) is int
            and 0 <= subset <= total <= 10**12
        ):
            self.reasoning_reports += 1
            self.reasoning_tokens += subset

    def counters(self):
        out = asdict(self)
        if not self.reasoning_reports:
            out["reasoning_tokens"] = None
        return out


KEYS = frozenset(f.name for f in fields(Metrics))


def observed(attempt):
    """Only numeric, version-known fields may cross the monitor boundary."""
    raw = attempt.get("strata_metrics")
    if (
        attempt.get("provider") != "strata"
        or not isinstance(raw, dict)
        or raw.keys() != KEYS
    ):
        return None
    if not all(
        type(n) is int and 0 <= n <= 8 * 10**12
        for k, n in raw.items()
        if k != "reasoning_tokens" or raw["reasoning_reports"] != 0
    ):
        return None
    if raw["attempts"] != 1 or (
        not raw["reasoning_reports"] and raw["reasoning_tokens"] is not None
    ):
        return None
    return raw.copy()


def accumulate(row, attempt):
    current = observed(attempt)
    if current is None:
        return
    total = row.setdefault("strata_metrics", {})
    for name, value in current.items():
        prev = total.get(name)
        if value is None:
            total.setdefault(name, None)
        elif name == "budget_peak":
            total[name] = max(prev or 0, value)
        else:
            total[name] = (prev or 0) + value
