"""Conservative checks on exact technical names and values. No generative calls."""

import re
from pathlib import PurePosixPath

from .policy import require

# Include qualified names, command flags and filenames as a single reference.
TOKEN = re.compile(r"(?:--)?[\w]+(?:[./:-][\w]+)*(?:\+\+|#)?")
NEGATED = re.compile(
    r"\b(?:not|never|no|cannot|unsupported|unavailable|disabled|false|forbidden|не|нет|нельзя|невозмож\w*|отключ\w*|запрещ\w*|недоступ\w*)\b|n['’]t\b",
    re.IGNORECASE,
)
NUMBER = re.compile(r"[-+]?\d+(?:[.,]\d+)?")
MARKED = re.compile(r"`([^`\s]+)`")
# Include unknown units rather than ignoring an unsupported spelling. If this
# captures an adjacent noun, require the same wording or withhold the claim.
MEASURE = re.compile(
    r"(?<![\w.,+-])([-+]?\d+(?:[.,]\d+)?)\s*"
    r"(%|°?[a-zA-Zа-яА-ЯёЁµμ]+(?:/[a-zA-Zа-яА-ЯёЁµμ]+)*)(?![\w/])"
)


def negated(text):
    return bool(NEGATED.search(re.sub(r"--[\w-]+", "", text)))


def names(text):
    """Only high-signal identifiers. Ordinary prose may be a cross-language paraphrase."""
    selected = set(MARKED.findall(text))
    for token in TOKEN.findall(text):
        if not any(c.isalpha() for c in token):
            continue
        if (
            "_" in token
            or token.startswith("--")
            or token.endswith(("++", "#"))
            or re.search(r"[a-z][A-Z]|[A-Z]{2}[a-z]", token)
            or (
                token.isupper()
                and len(token) >= 2
                and token
                not in {
                    "I",
                    "A",
                    "THE",
                    "IN",
                    "OF",
                    "IS",
                    "ON",
                    "OR",
                    "AND",
                    "HOW",
                    "TO",
                    "DO",
                    "ЧТО",
                    "КАК",
                    "ИЛИ",
                    "ГДЕ",
                }
            )
            or any(c.isdigit() for c in token)
            or ("." in token and token.isascii())
        ):
            selected.add(token)
    return {value.casefold() for value in selected}


def contains(name, text):
    return any(token.casefold() == name for token in TOKEN.findall(text)) or (
        TOKEN.fullmatch(name) is None
        and bool(re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text.casefold()))
    )


def supports(row, name):
    path = row.get("path", "").casefold()
    # Only a qualified file or complete relative path can be supplied by metadata.
    return (
        ("." in name or "/" in name)
        and name in (path, PurePosixPath(path).name)
        or contains(name, row.get("quote", row.get("text", "")))
    )


def relevant(query, evidence):
    """Omit passages that cannot supply a required name. Rebind wire source IDs."""
    targets = names(query)
    if not targets:
        return evidence
    kept = []
    found = set()
    for row in evidence:
        present = {name for name in targets if supports(row, name)}
        if present:
            kept.append(row | {"source": len(kept) + 1})
            found.update(present)
    return kept if found == targets else []


def verified_span(text, quote, offsets=()):
    # Reject partial tokens (e.g. 'WAL' inside 'WALLET' or '50' inside '150').
    cuts = {
        offset
        for pattern in (NUMBER, TOKEN)
        for match in pattern.finditer(text)
        for offset in range(match.start() + 1, match.end())
    }
    # Do not let a short quote omit an explicit negation from its source
    # statement. Respect original line offsets even after excerpt flattening.
    boundaries = {0, len(text), *(pos for pos, _ in offsets)}
    boundaries.update(m.end() for m in re.finditer(r"[;!?]|\.(?=\s|$)", text))
    for hit in re.finditer(re.escape(quote), text):
        if hit.start() in cuts or hit.end() in cuts:
            continue
        left = max(p for p in boundaries if p <= hit.start())
        right = min(p for p in boundaries if p >= hit.end())
        if negated(text[left:right]) == negated(quote):
            return hit.start()
    raise ValueError("partial quote")


def measures(text):
    return {(n, unit.casefold()) for n, unit in MEASURE.findall(text)}


def check(query, answer, citations):
    target = names(query)
    require(
        all(any(supports(row, t) for row in citations) for t in target | names(answer)),
        "missing identifier",
    )
    if target:
        require(
            all(any(supports(row, t) for t in target) for row in citations),
            "unrelated quote",
        )
    # Polarity and numeric checks are conservative rejection rules, not entailment.
    for clause in re.split(r"[;!?\n]|\.(?=\s|$)", answer):
        if not clause.strip():
            continue
        amounts = NUMBER.findall(clause)
        subjects = names(clause) or target
        if not amounts and not subjects:
            continue
        require(
            any(
                all(supports(row, t) for t in subjects)
                and negated(row["quote"]) == negated(clause)
                and (
                    not amounts
                    or (
                        amounts == NUMBER.findall(row["quote"])
                        and measures(clause) == measures(row["quote"])
                    )
                )
                for row in citations
            ),
            "unverified claim",
        )
