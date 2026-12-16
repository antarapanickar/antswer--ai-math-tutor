"""Finds the textbook's own solved Example or Exercise answers for a student's problem.

Units we build from the PDFs:
  - every "Example N :" block of a chapter (it contains the book's worked solution)
  - every "EXERCISE x.y" block of a chapter, paired with the matching block of the
    "ANSWERS/HINTS" appendix.
The PDF text for maths is scrambled (fractions split, odd symbols), so code does not compare
answers. We only FIND the right book text here. An AI call reads it and compares.
"""
import re
from pathlib import Path

from retriever import Retriever

EX_RE = re.compile(r"(?m)^Example\s*(\d+)\s*[:.]")
EXER_RE = re.compile(r"(?m)^EXERCISE\s*(\d+\.\d+)")
THM_RE = re.compile(r"(?m)^Theorem\s*(\d+\.\d+)\s*[:(]")
SECTION_RE = re.compile(r"(?m)^\d+\.\d+\s+[A-Z][a-z]")   # a section heading such as "1.3 Revisiting ..."
MAX_EXAMPLE = 3500
MAX_EXERCISE = 6000


def _pdf_text(path):
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)


def _blocks(text, regex, stop_regexes):
    """Yield (id, block_text) for each match of regex, ending at the next stop pattern."""
    starts = [(m.start(), m.group(1)) for m in regex.finditer(text)]
    stops = sorted({m.start() for r in stop_regexes for m in r.finditer(text)})
    for pos, ident in starts:
        end = next((s for s in stops if s > pos), len(text))
        yield ident, text[pos:end]


def answers_by_exercise(text):
    out = {}
    for num, block in _blocks(text, EXER_RE, [EXER_RE]):
        out[num] = block.strip()
    return out


STATEMENT_END = re.compile(r"\b(?:Solution|Proof)\s*:", re.I)


def _statement(body, cap=600):
    """The problem as printed, without its worked solution."""
    return STATEMENT_END.split(body, maxsplit=1)[0].strip()[:cap]


def build_units(folder="textbook"):
    chapters, answers = [], {}
    for path in sorted(Path(folder).glob("*.pdf")):
        try:
            text = _pdf_text(path)
        except Exception:
            continue
        if re.search(r"ANSWERS\s*/\s*HINTS", text):
            answers.update(answers_by_exercise(text))
        else:
            chapters.append((path.name, text))
    units = []
    for name, text in chapters:
        for num, block in _blocks(text, EX_RE, [EX_RE, EXER_RE, THM_RE, SECTION_RE]):
            body = block.strip()[:MAX_EXAMPLE]
            units.append({"label": f"Example {num} ({name})", "kind": "example", "match": _statement(body), "text": body})
        for num, block in _blocks(text, THM_RE, [EX_RE, EXER_RE, THM_RE, SECTION_RE]):
            body = block.strip()[:MAX_EXAMPLE]
            units.append({"label": f"Theorem {num} ({name})", "kind": "theorem", "match": _statement(body), "text": body})
        for num, block in _blocks(text, EXER_RE, [EXER_RE, EX_RE, THM_RE, SECTION_RE]):
            q = block.strip()[:MAX_EXERCISE]
            ans = answers.get(num, "")
            full = f"QUESTIONS OF EXERCISE {num}:\n{q}\n\nBOOK ANSWERS/HINTS FOR EXERCISE {num}:\n{ans or '(not found)'}"
            units.append({"label": f"Exercise {num}", "kind": "exercise", "match": q, "text": full})
    return units


class BookReference:
    def __init__(self, folder="textbook"):
        self.units = build_units(folder)
        self.index = Retriever([{"source": u["label"], "page": None, "text": u["match"]} for u in self.units])

    def find(self, problem_text, k=3):
        """Top-k most similar units for the problem, best first."""
        if not problem_text or not problem_text.strip() or not self.units:
            return []
        by_label = {u["label"]: u for u in self.units}
        return [by_label[h["source"]] for h in self.index.search(problem_text, k=k)]

    def reference_text(self, problem_text, k=3):
        hits = self.find(problem_text, k)
        return "\n\n=====\n\n".join(f"[{u['label']}]\n{u['text']}" for u in hits), [u["label"] for u in hits]
