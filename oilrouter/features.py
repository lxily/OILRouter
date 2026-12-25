"""Frozen prompt embeddings and independent lexical and formatting features."""

import os
import re
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

from .assets import encoder_assets
from .storage import LOCAL

ENCODING = {"encode_batch": 64, "encoder_threads": 6}


@lru_cache(maxsize=1)
def load_encoder(threads):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    folder = LOCAL / "minilm"
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True)
    return tokenizer, model.eval()


def encode_prompts(prompts, config):
    tokenizer, model = load_encoder(config["encoder_threads"])
    import torch

    out = np.empty((len(prompts), 385), dtype=np.float32)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    batch_size = config["encode_batch"]
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            texts = [prompts[i] for i in idx]
            tokens = tokenizer(
                texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
            )
            states = model(**tokens).last_hidden_state
            mask = tokens.attention_mask.unsqueeze(-1)
            pooled = (states * mask).sum(1) / mask.sum(1).clamp(min=1)
            out[idx, :384] = torch.nn.functional.normalize(pooled, dim=1).numpy()
            out[idx, 384] = np.log1p([len(t) for t in texts])
            if len(order) > 500 and start % (batch_size * 25) == 0:
                print(f"Encoding {start + len(idx)}/{len(order)}", flush=True)
    if not np.isfinite(out).all():
        raise ValueError("Bad encoder output")
    return out


def text_features(texts):
    # Bounded prefix and suffix. Hashing has no corpus-dependent vocabulary or IDF.
    bounded = [s if len(s) <= 1100 else s[:550] + " " + s[-550:] for s in texts]
    opts = {"binary": True, "lowercase": True, "alternate_sign": False, "dtype": np.float32}
    words = HashingVectorizer(
        n_features=32768, token_pattern=r"(?u)\w+|[^\w\s]|\n", ngram_range=(1, 2), **opts
    ).transform(bounded)
    chars = HashingVectorizer(n_features=16384, analyzer="char", ngram_range=(3, 4), **opts)
    edges = chars.transform(t if len(t) <= 256 else t[:128] + " " + t[-128:] for t in bounded)

    def descriptors(s):
        n = max(len(s), 1)
        return [
            s.count("\n") / n,
            s.count(" ") / n,
            sum(c.isdigit() for c in s) / n,
            sum(c in "\\{}$^=+-/" for c in s) / n,
            sum(c.isupper() for c in s) / n,
            sum(not c.isascii() for c in s) / n,
            len(set(s)) / np.sqrt(n),
        ]

    return sparse.hstack([words, 0.85 * edges], format="csr"), np.asarray(
        [descriptors(s) for s in bounded], dtype=np.float32
    )


def design(x, words, style):
    # Per-row scaling only. No fitting to other rows in an inference batch.
    gate = sparse.hstack([words, 0.7 * x[:, :-1], x[:, -1:] / 12], format="csr")
    signals = np.column_stack((x[:, -1], style))
    return normalize(gate, copy=False), signals


def lexical(texts):
    """Capture recurring terms and paths inside long requests without a vocabulary fit."""
    words, style = text_features(texts)

    def documents():
        for text in texts:
            if len(text) > 16384:
                # Equal coverage of opening, interior and closing passages.
                text = "\n".join(
                    text[i : i + 1024] for i in np.linspace(0, len(text) - 1024, 16, dtype=int)
                )
            paths = re.findall(r"(?iu)\b([^\W\d_]{3,})[./\\][\w]", text)
            yield text + " " + " ".join("path" + w for w in paths)

    body = HashingVectorizer(
        n_features=2**16,
        alternate_sign=False,
        dtype=np.float32,
        norm=None,
        token_pattern=r"(?u)\b[^\W\d_]{3,}\b",
    ).transform(documents())
    body.data = np.log1p(body.data)
    return sparse.hstack([normalize(words), normalize(body)], format="csr"), style


def representations(prompts):
    """Encode each distinct prompt once and restore the official record order."""
    encoder_assets()
    unique = sorted(set(prompts))
    ids = {text: i for i, text in enumerate(unique)}
    return encode_prompts(unique, ENCODING)[[ids[t] for t in prompts]]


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
        roots = re.findall(r"\[start of ([\w.-]+)/", s[m.start() :])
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
    if re.search(
        r"\b(code|function|algorithm|program|script|debug|linux|compiler)\b|[{}];|\x60{3}", s
    ):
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
