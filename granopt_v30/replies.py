"""Text-only signals. Replies are never executed, judged externally or priced here."""
from dataclasses import dataclass
import re

import numpy as np

STOP = set("there these that this they their with about from very have would answer question correct "
           "most known best given information response first more into there final which also been "
           "based only such when where what following some while between same then however".split())
WORD = re.compile(r"[^\W_]+")
OPTION = re.compile(r"(?i)(?:\banswer\b\s*(?:(?:is|was)\b)?|(?:option|choice)\b)\W{0,12}([a-j])\b")
BOXED = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\}){1,100})\}")
DOUBT = re.compile(r"(?i)\b(?:unsure|uncertain|insufficient|unable|unknown|unclear|cannot|"
                   r"can't|not sure|no reliable|not available|do not have|don't have|"
                   r"not possible|not enough|no information|do not know|don't know)\b")
HEDGE = re.compile(r"(?i)\b(?:likely|might|seems?|probably|may be|approximate|guess|possibly|perhaps)\b")


def exact(s):
    tail = s[-900:]
    labels = OPTION.findall(tail)
    boxes = BOXED.findall(tail)
    if boxes:
        return re.sub(r"[\s$]","",boxes[-1]).casefold()
    if labels:
        return labels[-1].lower()
    if m:=re.fullmatch(r"[\s*\[\]().$]*([A-J])[\s*\[\]().$]*",s):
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
    text=raw.strip()
    s=text if len(text)<=3072 else text[:1536]+"\n"+text[-1536:]
    key=exact(s)
    words=WORD.findall(s.casefold())
    tokens=frozenset(t for t in words if len(t)>2 and t not in STOP)
    digits=frozenset(re.findall(r"\d+(?:\.\d+)?",s))
    marked=frozenset(WORD.findall(" ".join(re.findall(r"\*\*([^*\n]{1,90})\*\*",s)).casefold()))
    n=max(1,len(s))
    length=np.log1p(len(text))
    confidence=re.findall(r"(?i)\bconfidence\b\W{0,8}(\d{1,3})\s*%",s)
    f=np.array([not s, bool(key), bool(words), length, length*length/10,
                bool(DOUBT.search(s)), bool(HEDGE.search(s)), bool(marked),
                s.count("\n")/np.sqrt(n), s.count("#")/np.sqrt(n),
                s.count("*")/np.sqrt(n), s.count("\x60\x60\x60")%2,
                len(tokens)/max(1,len(words)), np.log1p(len(digits)),
                np.log1p(len(marked)), np.log1p(s.count("$")+s.count("\\")),
                s.endswith((".","!","?","。",">","}","\x60")), bool(confidence),
                int(confidence[-1])*.01 if confidence else 0.],float)
    return Reply(key,tokens,digits,marked,f)


def overlap(a,b):
    if not a or not b:
        return 0.
    return len(a & b) / (len(a)*len(b))**.5


def similarity(a,b):
    return (float(bool(a.key) and a.key==b.key), overlap(a.words,b.words),
            overlap(a.digits,b.digits), overlap(a.marked,b.words),
            overlap(a.words,b.marked))


def response_features(replies):
    n=len(replies)
    if not n:
        raise ValueError("Empty call sequence")
    pairs=np.zeros((n,n,5))
    for i in range(n):
        for j in range(i):
            pairs[i,j]=similarity(replies[i],replies[j])
            pairs[j,i]=pairs[i,j,[0,1,2,4,3]]
    return np.column_stack([np.stack([a.features for a in replies]),
                            pairs.max(1),pairs.sum(1)/max(1,n-1)])


def consult(plan, ask):
    """Commit calls in order and stop when a strict majority already agrees."""
    if not plan or len(set(plan))!=len(plan):
        raise ValueError("Invalid call plan")
    used,replies,counts=[],[],{}
    for m in plan:
        used.append(m)
        a=ask(m)
        replies.append(a)
        if a.key:
            counts[a.key]=counts.get(a.key,0)+1
            if 2*counts[a.key]>len(plan):
                break
    return used,replies
