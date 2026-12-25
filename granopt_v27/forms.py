"""Observable prompt structure. No model names, price rules or benchmark identifiers."""
from collections import Counter
import re

import numpy as np

LANGUAGES = ("python", "javascript", "sql", "java", "rust", "typescript", "ruby", "html")
OPERATIONS = {
    "cancel": r"cancel|void\b",
    "exchange": r"exchange|swap\b",
    "reimburse": r"refund|reimburse|compensat",
    "return": r"return|send back",
    "modify": r"reschedul|modif|change",
    "order": r"book|buy\b|purchase|reserv",
    "support": r"repair|replac|assistance|malfunction",
}


def category(text):
    """Return a broad class and a detail, both used only through learned statistics."""
    s = text.strip().lower()
    if m := re.search(r"\[start of [^]\n]+\]", s):
        roots = re.findall(r"\[start of ([\w.-]+)/", s[m.start():])
        project = Counter(roots).most_common(1)[0][0] if roots else "root"
        return "patch", project
    if m := re.search(r"^answer the following (.+?) question\.", s):
        return "exam", m[1]
    if m := re.search(r"^test resolution path:\s*([^\n./]+)", s):
        return "troubleshoot", m[1]
    if "### format:" in s and "### answer:" in s:
        if re.search(r"class \w+[:(]|def \w+\(", s.split("### format:")[-1]):
            return "implementation", "callable"
        return "implementation", "stdio"
    if "your response should be in the following format:" in s:
        return "structured", "options" if re.search(r"\na[.)]\s", s) else "open"
    if re.search(r"\b(flight|airline|airport|luggage|baggage|itinerary|reservation|cabin)s?\b", s):
        domain = "travel"
    elif re.search(r"\b(orders?|delivery|exchange|refund|return|card|shipping|gift|cancel)\b", s):
        domain = "purchase"
    else:
        domain = None
    if domain:
        action = next((a for a, rule in OPERATIONS.items() if re.search(rule, s)), "other")
        return domain, action
    if re.search(r"[\u3400-\u9fff]", s):
        return "multilingual", "han"
    if re.search(r"[\u0400-\u04ff\u0600-\u06ff\u0900-\u097f\u3040-\u30ff]", s):
        return "multilingual", "other"
    for token in LANGUAGES:
        if token in s:
            return "software", token
    if re.search(r"\b(code|function|algorithm|program|script|debug|linux|compiler)\b|[{}];|\x60{3}", s):
        return "software", "other"
    if re.search(r"\b(story|poem|dialog|dialogue|essay|novel|imagine|creative|song|roleplay)\b", s):
        return "composition", "creative"
    if re.search(r"\\[a-z]+|\b(solve|algebra|theorem|probability|equation|calculate)\b", s):
        return "math", "symbolic" if "\\" in s else "prose"
    if m := re.match(r"(what|how|which|who|where|when|why|whose|is|was)\b", s):
        return "question", m[1]
    return "other", "general"


def fields(texts):
    """No identifiers or raw text in the feature matrix."""
    rows = []
    for text in texts:
        main, detail = category(text)
        symbols = bool(re.search(r"\\[A-Za-z]+|\$[^$]+\$", text))
        rows.append((main, main + "/" + detail[:48], str(int(symbols))))
    return np.asarray(rows, dtype="U80")
