"""Small extractive search helpers. Only report quantities with explicit units."""

import re
from dataclasses import dataclass

STOP = {
    "сколько",
    "как",
    "какая",
    "какой",
    "какое",
    "чего",
    "почему",
    "что",
    "где",
    "для",
    "при",
    "это",
    "есть",
    "на",
    "у",
    "по",
    "из",
    "и",
    "в",
    "с",
    "к",
    "во",
    "how",
    "many",
    "much",
    "what",
    "is",
    "the",
    "of",
    "does",
    "have",
    "a",
}
POWER = re.compile(
    r"\b(?:лошад\w*(?:\s+сил\w*)?|мощн(?:ост\w*|ый|ая|ое|ее)|horsepower|hp|power|квт|kw|л\s*\.?\s*с|кобыл\w*)\b",
    re.IGNORECASE,
)
TRANSLIT = dict(
    zip(
        "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
        [
            "a",
            "b",
            "v",
            "g",
            "d",
            "e",
            "e",
            "zh",
            "z",
            "i",
            "y",
            "k",
            "l",
            "m",
            "n",
            "o",
            "p",
            "r",
            "s",
            "t",
            "u",
            "f",
            "kh",
            "ts",
            "ch",
            "sh",
            "shch",
            "_",
            "y",
            "_",
            "e",
            "yu",
            "ya",
        ],
        strict=True,
    )
)
WORDS = re.compile(r"[^\W_]+")
NUM = r"(\d{1,9}(?:\.\d{1,6})?)"
FIELD = re.compile(
    r"""(?<!\w)(wheel_watts|rated_w|power_w|power_kw|rated_kw|engine_power_kw)["']?\s*[:=]\s*"""
    + NUM
    + r"\.?(?=\s*(?:[,;}]|$))",
    re.IGNORECASE,
)
METRIC = re.compile(
    r"(?<![\w.,+\-])" + NUM + r"\s*(квт|kw|л\.\s*с\.?)(?![\w·/])", re.IGNORECASE
)
HEADER = re.compile(r"""^\s*["'][\w.-]+["']\s*:\s*\{[^{}]*$""")
ENDINGS = re.compile(r"(?<=[а-яё]{4})(?:ами|ями|ого|ему|ом|ов|ей|ах|ях|а|я|у|е|ы|и|ю)$")


# Candidate labels serve two purposes: explicit unit lookup and semantic
# retrieval. Only fields actually present in a matched record become candidates.
DESCRIPTIONS = {
    "other": "Описание, внешний вид, устройство, расход топлива, как работает и что делает",
    "power": "Мощность двигателя, сколько лошадиных сил под капотом, л.с. и кВт",
    "torque": "Пиковый крутящий момент на валу, тяга двигателя, ньютон-метры",
    "mass": "Сколько весит машина, масса и вес в килограммах",
    "speed": "Максимальная скорость, до скольки разгоняется автомобиль, км/ч",
    "tank": "Какой объём топливного бака, сколько вмещает литров топлива",
    "rpm": "Сколько оборотов в минуту, частота вращения RPM",
    "voltage": "Рабочее напряжение питания в вольтах",
    "energy": "Энергия, ёмкость аккумулятора в ватт-часах",
    "current": "Максимальная сила тока в амперах",
}
FIELDS = {
    "torque": ("Н·м", ("peak_nm", "max_torque_nm", "torque_nm", "peak_torque_nm")),
    "mass": ("кг", ("mass_kg", "weight_kg", "curb_mass_kg")),
    "speed": ("км/ч", ("max_kmh", "top_speed_kmh", "max_speed_kmh", "max_speed_kph")),
    "tank": ("л", ("tank_l", "tank_liters", "fuel_tank_l", "fuel_capacity_l")),
    "rpm": ("об/мин", ("max_rpm", "rated_rpm")),
    "voltage": ("В", ("volts", "voltage_v")),
    "energy": ("Вт·ч", ("capacity_wh", "energy_wh")),
    "current": ("А", ("max_a", "max_current_a")),
}
UNITS = {key: (kind, unit) for kind, (unit, keys) in FIELDS.items() for key in keys}
PROPERTY = re.compile(
    r"""(?<!\w)("""
    + "|".join(UNITS)
    + r""")["']?\s*[:=]\s*"""
    + NUM
    + r"\.?(?=\s*(?:[,;}]|$))",
    re.IGNORECASE,
)
PATTERNS = {
    "power": POWER,
    "torque": r"(?:крутящ\w*\s+)?момент\w*|ньютон(?:ов)?[ -]?метр\w*|н[·.]?м|torque",
    "mass": r"масса|масс[уы]|вес(?:а|ит|ят|ом)?|килограмм\w*|кг|weight|mass|kg",
    "speed": r"(?:максимальн\w*\s+)?скорост\w*|максималк\w*|км/ч|top speed|speed|km/h",
    "tank": r"(?:(?:ёмкост\w*|вместимост\w*|объём\w*)\s+)?(?:топливн\w*\s+)?бак[аеу]?|fuel tank",
    "rpm": r"оборот\w*|об/мин|rpm",
    "voltage": r"напряжени\w*|вольт\w*|voltage",
    "energy": r"ёмкост\w* аккумулятор\w*|ватт[ -]?час\w*|вт·ч|wh",
    "current": r"(?:сил[аыу]\s+)?ток[ау]?|ампер\w*",
}
PATTERNS = {
    k: re.compile(r"\b(?:" + v + r")\b") if isinstance(v, str) else v
    for k, v in PATTERNS.items()
}
QUESTION = re.compile(
    r"\b(?:сколько|скольки|насколько|како\w*|какая|какие|что|как|где|почему|зачем|когда|чем|чему|расскажи|покажи|подскажи|объясни|how|what|where|why|explain)\b|[?]"
)
# Match intent separately from subject words. Removing whole conversational
# phrases preserves literal lookups for "game", "project" or a file name.
ENUMERATION = re.compile(
    r"\b(?:какие|каких|какими|перечисли(?:те)?|назови(?:те)?|список|перечень|"
    r"что за|что входит|покажи все|list|which|enumerate|what (?:are|types|kinds|\w{3,}s\b))\b"
)
COUNT = re.compile(
    r"\b(?:сколько|количество|количестве|посчитай(?:те)?|сосчитай(?:те)?|подсчитай(?:те)?|"
    r"how many|number of|count(?: the)?)\b"
)
MEASURE = re.compile(
    r"\b(?:стоит|стоят|стоила|времени|дней|час\w*|минут\w*|секунд\w*|раз|"
    r"километр\w*|метр\w*|ватт\w*|вольт\w*|рубл\w*|процент\w*|места|памяти|"
    r"занима\w*|трат\w*|потребля\w*|сил|hours?|minutes?|seconds?|bytes?|liters?|km|gb|mb)\b"
)
CONTAINER = re.compile(
    r"\b(?:(?:в|на|для|из|у)\s+(?:(?:наш|эт|данн)\w*\s+)?"
    r"(?:игр[еы]|проект[еа]|систем[еы]|приложении|репозитории|нас)|"
    r"(?:in|of|for) (?:the |our |this )?(?:game|project|app|repository|system))\b"
)
QUERY_FILLER = re.compile(
    r"\b(?:есть|быва(?:ет|ют)|имеются|предусмотрены|поддерживаются|существуют|"
    r"доступны|есть ли|были|все|каких|какими|что за|что входит|ли|сейчас|"
    r"реализованы|использу(?:ет|ют|ются|ется)|можно|найти|нам|мы|мне|тут|"
    r"are|can|i|do|we|you|available|supported|there|all|our|in|this|use[ds]?|please)\b"
)


RESTRICTIVE = re.compile(
    r"предусмотрены|поддерживаются|доступны|реализованы|использу\w*|available|supported|use[ds]?"
)


def subject(text, inventory, count):
    text = re.sub(
        r"\b(есть|имеются|бывают|доступны|поддерживаются)(в|на|у|для)\b", r"\1 \2", text
    )
    text = CONTAINER.sub(" ", text)
    if inventory:
        text = re.sub(
            r"\b(?:перечисли(?:те)?|назови(?:те)?|список|перечень|list|which|enumerate|покажи)\b",
            " ",
            text,
        )
        text = re.sub(r"\b(?:виды|типы|варианты|types of|kinds of)\s+(?=\w)", " ", text)
        text = re.sub(
            r"\b(?:проекта|игры|приложения|системы|репозитория)\s*[?!.]*$", " ", text
        )

    def filler(m):
        return m[0] if count and RESTRICTIVE.fullmatch(m[0]) else " "

    return QUERY_FILLER.sub(filler, text)


FORCE = re.compile(
    r"\b(?:трени\w*|тяжест\w*|сцеплен\w*|сопротивлен\w*|торможен\w*|прижимн\w*|магнитн\w*|удар\w*|пружин\w*|тяги|ветра|тока|ньютон\w*)\b"
)
FILLER = {
    "подскажи",
    "расскажи",
    "объясни",
    "explain",
    "скажи",
    "покажи",
    "узнать",
    "хочу",
    "пожалуйста",
    "какая",
    "какие",
    "какого",
    "какой",
    "сколько",
    "скольки",
    "насколько",
    "чему",
    "чем",
    "там",
    "него",
    "неё",
    "данный",
    "этого",
    "этой",
    "has",
    "tell",
    "me",
}


@dataclass(frozen=True)
class Terms:
    groups: tuple
    metric: str
    question: bool
    infer: bool
    inventory: bool = False
    count: bool = False

    @property
    def power(self):
        return self.metric == "power"

    def coverage(self, text):
        if not self.groups:
            return 0
        tokens = WORDS.findall(text.casefold())
        return sum(
            any(token.startswith(group) for token in tokens) for group in self.groups
        )


def terms(query):
    text = query.casefold()
    literal = not any(c.isspace() for c in text) and any(c in text for c in "/._")
    inventory = (
        not literal
        and len(WORDS.findall(text)) > 1
        and bool(ENUMERATION.search(text))
        and not re.search(
            r"\b(?:об[ае]|обои[хм]|обеи[хм]|both|сравни\w*|отлич\w*|почему|зачем|why)\b",
            text,
        )
    )
    prefix = re.sub(
        r"^(?:(?:подскажи|покажи|скажи|пожалуйста|какое|please|tell me|what is the)[ ,]+)+",
        "",
        CONTAINER.sub(" ", text).strip(),
    )
    count = not literal and len(WORDS.findall(text)) > 1 and bool(COUNT.match(prefix))
    question = inventory or count or (not literal and bool(QUESTION.search(text)))
    unclear_unit = bool(re.search(r"\b(?:литр\w*|ньютон\w*)\b", text))
    force = bool(FORCE.search(text) and re.search(r"\bсил\w*\b", text))
    kinds = [key for key, pattern in PATTERNS.items() if pattern.search(text)]
    # Colloquial horsepower is ambiguous outside a quantitative question.
    if (
        not kinds
        and not force
        and not unclear_unit
        and re.search(r"\bсколько\b.*\bсил\b", text)
    ):
        kinds = ["power"]
        text = re.sub(r"\bсил\b", " ", text)
    # Resolve measurement questions *before* inventory intent. An ambiguous
    # pair of units does not become a request to count the surrounding records.
    count = count and not (kinds or force or unclear_unit or MEASURE.search(text))
    if count:
        inventory = True
        text = COUNT.sub(" ", text)
        text = re.sub(
            r"\b(?:видов|типов|вариантов|разных|всего|различных|уникальных|different|distinct|unique|kinds of|types of)\b",
            " ",
            text,
        )
    metric = kinds[0] if len(kinds) == 1 else ""
    if metric == "tank":
        text = re.sub(r"\bлитр\w*\b", " ", text)
    if metric:
        text = PATTERNS[metric].sub(" ", text)
        text = re.sub(
            r"\b(?:двигател\w*|мотор[ау]?|движк\w*|engine|выда[её]т|имеет|составляет|равен|равна|под капотом|машин[аыуе]|автомобил[ьяею])\b",
            " ",
            text,
        )
    if question:
        text = subject(text, inventory, count)
    words = WORDS.findall(text)
    groups = []
    for word in dict.fromkeys(words):
        if (
            word in STOP
            or (question and word in FILLER)
            or (len(word) < 2 and not word.isdigit())
        ):
            continue
        stem = ENDINGS.sub("", word)
        roman = "".join(TRANSLIT.get(c, c) for c in stem)
        groups.append(tuple(dict.fromkeys((stem, roman))))
        if len(groups) == 8:
            break
    return Terms(
        tuple(groups),
        metric,
        question,
        question and not inventory and not force and not unclear_unit and not kinds,
        inventory and not metric,
        count,
    )


def quantities(line):
    if any(token in line for token in ("#", "//", "/*", "*/", ";", "->")):
        return
    for match in FIELD.finditer(line):
        key = match[1].lower()
        yield key, float(match[2]) * (1000 if key.endswith("_kw") else 1)
    for match in METRIC.finditer(line):
        if line[match.end() :].lstrip().startswith(("/", "·", "*")) or not re.search(
            r"(?:мощность(?: двигателя)?|engine power|rated power)\s*[:=—-]?\s*$",
            line[: match.start()],
            re.IGNORECASE,
        ):
            continue
        if match[2].casefold().startswith("л"):
            yield "л.с.", float(match[1]) * 735.49875
        else:
            yield "kW", float(match[1]) * 1000


# Mask string values, retaining only syntactic keys. A description mentioning
# an example field is not evidence that the object has that property.
QUOTED = re.compile(r"""(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')""")
NAME = re.compile(
    r"""(?:^|[{,])\s*["']?(?:name|title|id)["']?\s*:\s*["']([^"'\\]+)["']"""
)
RECORD = re.compile(r"""^\s*["']([\w.-]+)["']\s*:\s*\{""")


def masked(evidence):
    def replace(m):
        return m[0][1:-1] if evidence[m.end() :].lstrip().startswith(":") else " "

    return QUOTED.sub(replace, evidence)


def identity(evidence, parsed):
    # Prefix hits are useful for retrieval only. Require whole owner words
    # (including model numbers) for quantities and semantic suggestions.
    name = NAME.search(evidence) or RECORD.match(evidence)
    if name:
        # A middle dot often separates the name from a numeric specification.
        owner = name[1].partition("·")[0]
    elif "{" in evidence or parsed.infer:
        return False
    else:
        owner = (
            METRIC.split(masked(evidence), maxsplit=1)[0]
            .split(":", 1)[0]
            .split("=", 1)[0]
        )
    words = WORDS.findall(owner.casefold())
    if any(w.isdigit() and (w,) not in parsed.groups for w in words):
        return False
    stems = {ENDINGS.sub("", w) for w in words}
    stems |= {"".join(TRANSLIT.get(c, c) for c in stem) for stem in stems}
    matches = [any(g in stems for g in group) for group in parsed.groups]
    return any(matches) if parsed.infer else all(matches)


def attributes(evidence):
    if evidence.count("{") > 1 or any(
        token in evidence for token in ("#", "//", "/*", "*/", ";", "->")
    ):
        return {}
    evidence = masked(evidence)
    if any(c in evidence for c in ("'", '"', "[", "]")) or (
        "}" in evidence and evidence.split("}", 1)[1].strip(" ,}")
    ):
        return {}
    values = list(quantities(evidence))
    result = {}
    if len(values) == 1 and 0 < values[0][1] <= 1e9:
        key, watts = values[0]
        result["power"] = {
            "field": key,
            "watts": round(watts, 3),
            "metric_hp": round(watts / 735.49875, 1),
        }
    for match in PROPERTY.finditer(evidence):
        field = match[1].casefold()
        kind, unit = UNITS[field]
        result[kind] = (
            None
            if kind in result
            else {"field": field, "value": float(match[2]), "unit": unit}
        )
    return {k: v for k, v in result.items() if v}


def passages(lines, query, parsed):
    """Match inside code and long paragraphs before any per-file sampling."""
    if not parsed.groups and not parsed.metric:
        return []
    found = []
    for n, raw in enumerate(lines):
        line = raw.strip()
        if not line or line.startswith(("<", "![", "```")):
            continue
        folded = line.casefold()
        pos = folded.find(query.casefold())
        if pos < 0:
            pos = next(
                (
                    m.start()
                    for m in WORDS.finditer(folded)
                    if any(m[0].startswith(g) for g in parsed.groups)
                ),
                -1,
            )
        if pos < 0 and not (
            parsed.metric
            and not parsed.groups
            and (FIELD.search(line) or PROPERTY.search(line) or METRIC.search(line))
        ):
            continue
        start = max(0, pos - 65)
        snippet = line[start : start + 220]
        coverage = parsed.coverage(snippet)
        score = coverage + 2 * (query.casefold() in snippet.casefold())
        facts = {}
        if (parsed.metric or parsed.infer) and len(line) <= 220:
            evidence = line
            if HEADER.fullmatch(line) and n + 1 < len(lines):
                following = lines[n + 1].strip()
                if (
                    len(line) + len(following) < 220
                    and "{" not in following
                    and (FIELD.search(following) or PROPERTY.search(following))
                ):
                    evidence += " " + following
            identified = identity(evidence, parsed)
            if parsed.metric and identified and coverage == len(parsed.groups):
                value = attributes(evidence).get(parsed.metric)
                if value:
                    facts["power" if parsed.power else "quantity"] = value
                    score += 12
            elif (
                parsed.infer
                and identified
                and coverage
                and ("{" in line or METRIC.search(line))
            ):
                # For a paraphrase, keep the actual record for reranking. Never
                # assert that its numbers answer the question before scoring.
                attrs = attributes(evidence)
                if attrs:
                    facts["_facets"] = attrs
                    score += 3
            if facts:
                snippet = evidence
        if score:
            found.append((score, n + 1, snippet, facts))
    return sorted(found, key=lambda v: -v[0])[:8]
