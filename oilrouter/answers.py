"""Textual confidence and similarity signals for already called models."""

import re
from dataclasses import dataclass

import numpy as np

STOP = set(
    "there these that this they their with about from very have would answer question correct "
    "most known best given information response first more into there final which also been "
    "based only such when where what following some while between same then however".split()
)

WORD = re.compile(r"[^\W_]+")
OPTION = re.compile(r"(?i)(?:\banswer\b\s*(?:(?:is|was)\b)?|(?:option|choice)\b)\W{0,12}([a-j])\b")
BOXED = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\}){1,100})\}")
DOUBT = re.compile(
    r"(?i)\b(?:unsure|uncertain|insufficient|unable|unknown|unclear|cannot|"
    r"can't|not sure|no reliable|not available|do not have|don't have|"
    r"not possible|not enough|no information|do not know|don't know)\b"
)
HEDGE = re.compile(
    r"(?i)\b(?:likely|might|seems?|probably|may be|approximate|guess|possibly|perhaps)\b"
)


def exact(s):
    tail = s[-900:]
    labels = OPTION.findall(tail)
    boxes = BOXED.findall(tail)
    if boxes:
        return re.sub(r"[\s$]", "", boxes[-1]).casefold()
    if labels:
        return labels[-1].lower()
    if m := re.fullmatch(r"[\s*\[\]().$]*([A-J])[\s*\[\]().$]*", s):
        return m[1].lower()
    return ""


@dataclass
class Reply:
    key: str
    words: frozenset
    digits: frozenset
    marked: frozenset
    features: np.ndarray


def describe(raw):
    if type(raw) is not str:
        raise ValueError("Only plain answer text is supported")
    text = raw.strip()
    s = text if len(text) <= 3072 else text[:1536] + "\n" + text[-1536:]
    key = exact(s)
    words = WORD.findall(s.casefold())
    tokens = frozenset(t for t in words if len(t) > 2 and t not in STOP)
    digits = frozenset(re.findall(r"\d+(?:\.\d+)?", s))
    marked = frozenset(WORD.findall(" ".join(re.findall(r"\*\*([^*\n]{1,90})\*\*", s)).casefold()))
    n = max(1, len(s))
    length = np.log1p(len(text))
    confidence = re.findall(r"(?i)\bconfidence\b\W{0,8}(\d{1,3})\s*%", s)
    f = np.array(
        [
            not s,
            bool(key),
            bool(words),
            length,
            length * length / 10,
            bool(DOUBT.search(s)),
            bool(HEDGE.search(s)),
            bool(marked),
            s.count("\n") / np.sqrt(n),
            s.count("#") / np.sqrt(n),
            s.count("*") / np.sqrt(n),
            s.count("\x60\x60\x60") % 2,
            len(tokens) / max(1, len(words)),
            np.log1p(len(digits)),
            np.log1p(len(marked)),
            np.log1p(s.count("$") + s.count("\\")),
            s.endswith((".", "!", "?", "。", ">", "}", "\x60")),
            bool(confidence),
            int(confidence[-1]) * 0.01 if confidence else 0.0,
        ],
        float,
    )
    return Reply(key, tokens, digits, marked, f)


def overlap(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / (len(a) * len(b)) ** 0.5


SPACE = re.compile(r"\s+")
PATCH = re.compile(r"(?m)^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
PATH = re.compile(r"(?im)^\[start of ([^\]\n]+)\]\s*$")
LABEL = re.compile(r"(?im)^\s*[*#> ]*(?:final\s+)?answer\s*[:：]\s*[*$(\\{\[]*([A-J])\b")
UNCERTAIN = re.compile(
    r"(?i)\b(?:could not|do not have|unable|cannot|unsupported|uncertain|unknown|no record|unsure|unavailable|not found|not sure)\b"
)
DONE = re.compile(
    r"(?i)\b(?:successfully|confirmed|completed|refunded|updated|resolved|has been|have been|anything else|processed)\b"
)
WAIT = re.compile(
    r"(?i)\b(?:can you|could you|would you|please confirm|let me know|apologize|transfer|human agent|not allowed)\b"
)


@dataclass
class Context:
    words: frozenset
    files: dict
    patches: bool
    questions: int

    @classmethod
    def make(cls, prompt):
        files = {}
        if "[start of " in prompt:
            hits = list(PATH.finditer(prompt))
            for i, h in enumerate(hits):
                stop = hits[i + 1].start() if i + 1 < len(hits) else len(prompt)
                lines = re.findall(r"(?m)^(\d+) (.*)$", prompt[h.end() : stop])
                files[h[1]] = {int(k): v.strip() for k, v in lines}
        terms = frozenset(
            k for k in WORD.findall(prompt.casefold()) if len(k) > 2 and k not in STOP
        )
        return cls(terms, files, bool(files), prompt.count("?"))


def patch_stats(context, text):
    """Compare visible diff context with supplied snippets by string matching only."""
    if not context.patches:
        return np.zeros(15)
    stripped = text.replace("\r", "")
    hits = list(PATCH.finditer(stripped))
    changes = removals = missing = match = near = seen = mismatch = declared = 0
    names = re.findall(r"(?m)^--- (?:a/)?([^\t\n ]+)", stripped)
    for j, h in enumerate(hits):
        prev = stripped.rfind("--- ", 0, h.start())
        name = (
            stripped[prev + 4 : h.start()].split("\n")[0].strip().removeprefix("a/")
            if prev >= 0
            else ""
        )
        source = context.files.get(name, {})
        lookup = set(source.values())
        pos = int(h[1])
        old = new = 0
        for line in stripped[h.end() : hits[j + 1].start() if j + 1 < len(hits) else None].split(
            "\n"
        )[1:]:
            if line.startswith(("--- ", "+++ ", "diff ", "\x60\x60\x60", "</patch>")):
                break
            if line.startswith("+"):
                changes += 1
                new += 1
                continue
            if line.startswith("-"):
                changes += 1
                removals += 1
            elif not line or line.startswith(" "):
                new += 1
            else:
                break
            value = line[1:].strip()
            if value:
                seen += 1
                if pos in source:
                    match += int(source[pos] == value)
                else:
                    missing += 1
                near += int(value in lookup)
            pos += 1
            old += 1
            if old == int(h[2] or 1) and new == int(h[4] or 1):
                break
        declared += int(h[2] or 1) + int(h[4] or 1)
        mismatch += int(old != int(h[2] or 1) or new != int(h[4] or 1))
    return np.array(
        [
            not hits,
            len(hits),
            len(names),
            sum(n in context.files for n in names),
            bool(mismatch),
            mismatch,
            np.log1p(changes),
            np.log1p(removals),
            np.log1p(declared),
            match / max(1, seen),
            near / max(1, seen),
            missing / max(1, seen),
            "<patch>" in text,
            "</patch>" in text,
            "diff --git " in text,
        ],
        float,
    )


@dataclass
class Answer:
    features: np.ndarray
    key: str
    words: frozenset
    marked: frozenset
    digits: frozenset


def observe(context, text):
    a = describe(text)
    tail = text[-640:]
    line = tail.strip().split("\n")[-1]
    words = a.words - context.words
    marked = a.marked - context.words
    label = LABEL.findall(tail)
    key = label[-1].lower() if label else a.key
    if not key and 0 < len(line) < 80:
        if m := re.fullmatch(r"[\s$*]*(?:[Aa]nswer:\s*)?(-?\d+(?:[./]\d+)?)[\s.*$]*", line):
            key = m[1]
    signals = np.array(
        [
            not text.strip(),
            len(tail) > 200,
            len(line) / 640.0,
            tail.endswith("?"),
            np.log1p(len(words)),
            np.log1p(len(marked)),
            len(words) / max(1, len(a.words)),
            overlap(a.words, context.words),
            bool(UNCERTAIN.search(tail)),
            bool(DONE.search(tail)),
            bool(WAIT.search(tail)),
            bool(UNCERTAIN.search(line)),
            bool(DONE.search(line)),
            bool(WAIT.search(line)),
            tail.count("?"),
            len(label),
            bool(key),
            np.log1p(text.count("\x60\x60\x60")),
            text.count("\x60\x60\x60") % 2,
            "def " in text,
            "return " in text,
            "print(" in text,
            "pass\n" in text,
            np.log1p(text.count("    ")),
            np.log1p(text.count("#")),
            bool(re.search(r"(?i)\b(?:example|test|complexity|proof)\b", tail)),
        ],
        float,
    )
    return Answer(
        np.concatenate([a.features, signals, patch_stats(context, text)]),
        key,
        words,
        marked,
        a.digits,
    )


def similarity(a, b):
    return [
        float(bool(a.key) and a.key == b.key),
        overlap(a.words, b.words),
        overlap(a.digits, b.digits),
        overlap(a.marked, b.words),
        overlap(a.words, b.marked),
    ]


def pairwise(answers):
    m = len(answers)
    z = np.zeros((m, m, 5))
    for i in range(m):
        for j in range(i):
            a, b, c, d, e = similarity(answers[i], answers[j])
            z[i, j] = a, b, c, d, e
            z[j, i] = a, b, c, e, d
    return z
