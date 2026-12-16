"""Finds the textbook passages most related to a student's question.

Plain Python BM25 keyword search. No extra libraries needed.
Reads .txt, .md and .pdf files from the textbook/ folder.
"""
import math
import re
from collections import Counter
from pathlib import Path

STOP = set("the a an of to in is are and or for on with as by at be this that it from what how find show prove "
           "value given if then we can has have its into which".split())


def tokenize(text):
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [w for w in words if w not in STOP]


def _split_text(text, size=900, overlap=150):
    text = re.sub(r"[ \t]+", " ", text)
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) <= size:
            cur = (cur + "\n\n" + p).strip()
        else:
            if cur:
                chunks.append(cur)
            # carry a little text over so a method is not cut in half
            cur = (cur[-overlap:] + "\n\n" + p).strip() if cur else p
            while len(cur) > size * 2:  # a single huge paragraph
                chunks.append(cur[:size])
                cur = cur[size - overlap:]
    if cur:
        chunks.append(cur)
    return chunks


def load_textbook(folder="textbook"):
    """Returns a list of {'source', 'page', 'text'} dicts."""
    out = []
    for path in sorted(Path(folder).glob("*")):
        ext = path.suffix.lower()
        if ext in (".txt", ".md"):
            for c in _split_text(path.read_text(encoding="utf-8", errors="ignore")):
                out.append({"source": path.name, "page": None, "text": c})
        elif ext == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            for i, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                for c in _split_text(text):
                    out.append({"source": path.name, "page": i, "text": c})
    return out


class Retriever:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c["text"])) for c in chunks]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 0
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query, k=3):
        q = tokenize(query)
        scored = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q:
                if t in d:
                    tf = d[t]
                    s += self.idf[t] * tf * (self.k1 + 1) / (
                        tf + self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avg or 1)))
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [dict(self.chunks[i], score=round(s, 2)) for s, i in scored[:k]]
