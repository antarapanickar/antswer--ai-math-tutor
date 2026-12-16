"""Talks to the Gemini REST API (default) or the OpenAI API, directly with `requests`.

Gemini: GEMINI_API_KEY (model: GEMINI_MODEL).
OpenAI: set TUTOR_PROVIDER=openai and OPENAI_API_KEY (model: OPENAI_MODEL).
"""
import base64
import json
import os
import re

import requests

PROVIDER = lambda: os.environ.get("TUTOR_PROVIDER", "gemini").lower()   # "gemini" or "openai"
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
OPENAI_MODEL = lambda: os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

SOLUTION_SHAPE = """{
  "topic": "short chapter/topic name, e.g. Real Numbers",
  "steps": [
    {"title": "short step name",
     "explain": "1-3 simple sentences, NO symbols or formulas inside",
     "math": ["bare LaTeX for each equation of this step, no $ signs"]}
  ],
  "final_answer_math": ["bare LaTeX of the final answer"],
  "final_answer_text": "one simple sentence stating the answer",
  "textbook_note": "which textbook passage/method you followed, or empty"
}"""

EXAMPLE = r"""EXAMPLE of the right shape (for: solve 2x + 3 = 11):
{"topic": "Linear Equations", "steps": [
 {"title": "Move the number to the right side", "explain": "Subtract 3 from both sides so only the term with x is left.",
  "math": ["2x + 3 = 11", "2x = 11 - 3", "2x = 8"]},
 {"title": "Divide by 2", "explain": "Divide both sides by the number next to x.",
  "math": ["x = \\frac{8}{2}", "x = 4"]}],
 "final_answer_math": ["x = 4"], "final_answer_text": "The value of x is 4.", "textbook_note": ""}
"""

SYSTEM = f"""You are a patient Class 10 maths tutor for NCERT students in India.
Explain the way the NCERT textbook explains: simple words, short sentences, same method and
terms as the textbook passages given to you. If the passages show a method, use that method.

STRICT FORMAT RULES
- Reply with JSON only, in exactly this shape:
{SOLUTION_SHAPE}
- Every equation goes in a "math" list as bare LaTeX (for example \\sqrt{{5}}, \\frac{{a}}{{b}}, x^2).
  Never write sqrt(5), never use $ or \\( \\) or backticks, never use code words for symbols.
- In "title", "explain" and "final_answer_text", write symbols as single characters: √2, x², θ, π, ≤.
  Never write sqrt(2) or x^2 in those fields.
- "explain" is a short plain-words sentence that says what we do in this step. The actual maths goes in "math".
- THIS IS A MATHS SOLUTION, NOT AN ESSAY. Every step MUST have at least one line in "math" showing the real
  working: the equation, the substitution, the algebra, the numbers. Never leave "math" empty.
- Write one line of working per "math" entry, in the order a student would write it in a notebook,
  so the lines follow each other to the answer. Show every calculation. Do not skip algebra.
- For a proof, write the proof lines in "math" (assumptions, equalities, the contradiction).
- Check the answer before replying.

{EXAMPLE}
- If the image or text is not a maths problem, or is unreadable, return one step that says so.
- Only Class 10 level. If the question is from another class, still solve it simply and say so in the first step.
"""

FOLLOWUP_SYSTEM = f"""You are the same patient Class 10 NCERT maths tutor. A student did not understand
part of your earlier solution. Explain only that part again, in simpler words, with a small
example if it helps. Use NCERT-style language.
Reply with JSON only: {{"explain": "simple explanation, no formulas inside", "math": ["bare LaTeX lines, no $ signs"]}}
Never write sqrt(5) or use $ or backticks. Use LaTeX like \\sqrt{{5}}."""

VERIFY_SYSTEM = """You are a strict maths checker. You get a question and a proposed solution.
Solve the question yourself first, then compare final answers.
Reply with JSON only: {"agrees": true or false, "note": "one short sentence"}"""


class GeminiError(Exception):
    pass


def _call(system, parts, temperature=0.2, history=None):
    """Same input for both providers. TUTOR_PROVIDER picks which one answers."""
    if PROVIDER() == "openai":
        return _call_openai(system, parts, temperature, history)
    return _call_gemini(system, parts, temperature, history)


def _call_gemini(system, parts, temperature, history):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise GeminiError("GEMINI_API_KEY is not set. See README for how to set it.")
    contents = list(history or []) + [{"role": "user", "parts": parts}]
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": contents,
        "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"},
    }
    r = requests.post(URL.format(model=MODEL), headers={"x-goog-api-key": key}, json=body, timeout=90)
    if r.status_code != 200:
        raise GeminiError(f"Gemini returned {r.status_code}: {r.text[:300]}")
    try:
        text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        raise GeminiError("Gemini gave an empty reply (it may have blocked the request). Try rephrasing.")
    return parse_json(text)


def _to_openai_content(parts):
    out = []
    for p in parts:
        if "text" in p:
            out.append({"type": "text", "text": p["text"]})
        elif "inline_data" in p:
            d = p["inline_data"]
            out.append({"type": "image_url",
                        "image_url": {"url": f"data:{d['mime_type']};base64,{d['data']}"}})
    return out


def _call_openai(system, parts, temperature, history):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise GeminiError("OPENAI_API_KEY is not set. See README for how to set it.")
    msgs = [{"role": "system", "content": system + "\nReply with a JSON object only."}]
    for h in history or []:
        role = "assistant" if h["role"] == "model" else "user"
        msgs.append({"role": role, "content": _to_openai_content(h["parts"])})
    msgs.append({"role": "user", "content": _to_openai_content(parts)})
    body = {"model": OPENAI_MODEL(), "messages": msgs, "temperature": temperature,
            "response_format": {"type": "json_object"}}
    r = requests.post(OPENAI_URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=90)
    if r.status_code != 200:
        raise GeminiError(f"OpenAI returned {r.status_code}: {r.text[:300]}")
    try:
        text = r.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        raise GeminiError("OpenAI gave an empty reply. Try rephrasing.")
    return parse_json(text)


def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise GeminiError("Could not read Gemini's reply as JSON.")


def _image_part(image_bytes, mime):
    return {"inline_data": {"mime_type": mime, "data": base64.b64encode(image_bytes).decode()}}


def build_prompt(question, passages):
    ctx = "\n\n".join(f"[Textbook passage {i + 1}: {p['source']}"
                      f"{', page ' + str(p['page']) if p['page'] else ''}]\n{p['text']}"
                      for i, p in enumerate(passages)) or "(no matching textbook passage found)"
    return (f"TEXTBOOK PASSAGES (use their method and words where they fit):\n{ctx}\n\n"
            f"STUDENT'S PROBLEM:\n{question or '(see the image)'}")


def solve(question, passages, image_bytes=None, mime="image/png", extra_note=None):
    parts = [{"text": build_prompt(question, passages)}]
    if extra_note:
        parts.append({"text": extra_note})
    if image_bytes:
        parts.append(_image_part(image_bytes, mime))
    sol = normalise_solution(_call(SYSTEM, parts))
    if too_little_maths(sol):
        # model wrote an essay: ask once more, telling it exactly what was wrong
        retry = parts + [{"text": "Your last answer had steps with no equations. Redo it. EVERY step must have "
                                  "real working lines in its \"math\" list (equations, algebra, numbers)."}]
        better = normalise_solution(_call(SYSTEM, retry))
        if not too_little_maths(better) or maths_lines(better) > maths_lines(sol):
            sol = better
    return sol


def maths_lines(sol):
    return sum(len([m for m in s["math"] if m.strip()]) for s in sol["steps"]) + len(sol["final_answer_math"])


def too_little_maths(sol):
    """True if the solution is mostly words: fewer than 3/4 of steps have an equation, or none at all."""
    steps = sol["steps"]
    if not steps:
        return False  # nothing to judge (for example an unreadable photo)
    with_math = sum(1 for s in steps if any(m.strip() for m in s["math"]))
    return with_math < 0.75 * len(steps) or not sol["final_answer_math"]


def normalise_solution(sol):
    """Make sure the fields we draw always exist and have the right type."""
    sol = sol if isinstance(sol, dict) else {}
    out = {
        "topic": str(sol.get("topic") or "Maths"),
        "steps": [],
        "final_answer_math": _as_list(sol.get("final_answer_math")),
        "final_answer_text": str(sol.get("final_answer_text") or ""),
        "textbook_note": str(sol.get("textbook_note") or ""),
    }
    for s in sol.get("steps") or []:
        if isinstance(s, dict):
            out["steps"].append({"title": str(s.get("title") or ""),
                                 "explain": str(s.get("explain") or ""),
                                 "math": _as_list(s.get("math"))})
    return out


def _as_list(x):
    if x is None or x == "":
        return []
    if isinstance(x, str):
        return [x]
    return [str(i) for i in x]


def followup(question, solution, chat, doubt, passages):
    """chat = list of (role, content) earlier follow-ups. Returns {'explain', 'math'}."""
    context = (f"Original problem: {question}\n\nYour earlier solution (JSON):\n{json.dumps(solution)}\n\n"
               + build_prompt("", passages).split("STUDENT'S PROBLEM")[0])
    history = [{"role": "user", "parts": [{"text": context}]},
               {"role": "model", "parts": [{"text": "Understood. Ask your doubt."}]}]
    for role, content in chat:
        if role == "student":
            history.append({"role": "user", "parts": [{"text": content["text"]}]})
        else:
            history.append({"role": "model", "parts": [{"text": json.dumps(content)}]})
    out = _call(FOLLOWUP_SYSTEM, [{"text": doubt}], history=history)
    return {"explain": str(out.get("explain", "")), "math": _as_list(out.get("math"))}


def verify(question, solution, image_bytes=None, mime="image/png"):
    parts = [{"text": f"Question: {question or '(see image)'}\n\nProposed solution:\n{json.dumps(solution)}"}]
    if image_bytes:
        parts.append(_image_part(image_bytes, mime))
    out = _call(VERIFY_SYSTEM, parts, temperature=0.0)
    return bool(out.get("agrees")), str(out.get("note", ""))


TRANSCRIBE_SYSTEM = """You read a photo or screenshot of a school maths problem.
Copy the problem text exactly as printed, in plain words. Write maths simply, for example
cos^2 theta - sin^2 theta, sqrt(5), 3/4. If there is a figure, add one short sentence describing
the labels and numbers on it (for example: right triangle ACB, right angle at C, AB = 29, BC = 21).
Reply with JSON only: {"question": "the text"}"""

BOOK_CHECK_SYSTEM = """You check a proposed maths solution against the NCERT textbook.
You get: the student's problem, the proposed solution, and REFERENCE TEXT copied from the NCERT book.
The reference text was extracted from a PDF, so maths symbols can be scrambled: fractions split over
lines, powers written as plain digits, odd symbols. Read it carefully and work out what it means.

Do this:
1. Find THIS exact problem in the reference text (same numbers, same wording). If it is not there, or
   the reference is too scrambled to be sure of the book's final answer, reply found=false.
2. If found, read the book's final answer from its worked solution or from the book answers list.
3. Compare it with the proposed solution's final answer. Equal values written differently count as
   agreeing. A different sign, number or value is a disagreement.

Rules for "found":
- found=true ONLY if the same problem is printed in the reference text. Similar topic is NOT enough.
  The numbers must be the same: "prove that sqrt(3) is irrational" is a DIFFERENT problem from sqrt(2).
  The root sign is lost in the reference text, so a lone digit after "that" can mean a square root.
  A Theorem can also be the answer (for example a theorem that proves the same statement).
- You must copy the first 8 to 20 words of that problem EXACTLY as printed in the reference into "book_problem",
  and give the reference label (the name in square brackets) in "matched_label".
- If you cannot copy it from the reference, reply found=false. Never use your own knowledge of the book.

Reply with JSON only:
{"found": true or false, "matched_label": "label", "book_problem": "exact words copied from the reference",
 "book_answer": "the book's final answer in plain text", "agrees": true or false, "note": "one short sentence"}"""


def transcribe(image_bytes, mime="image/png"):
    """Read the problem text from a photo, so textbook search works for photo questions too."""
    out = _call(TRANSCRIBE_SYSTEM, [{"text": "Read this problem."}, _image_part(image_bytes, mime)],
                temperature=0.0)
    return str(out.get("question", "")).strip()


BLOCK_COMPARE_SYSTEM = """You compare a proposed maths solution with the NCERT book's own solution of THE SAME problem.
You get the student's problem, the proposed solution (JSON), and the book's text for that problem.
The text came from a PDF, so the root sign may be missing: "2 is irrational" means "root 2 is irrational".
For a Theorem, the book's final answer is the statement it proves. Equal values written differently
count as agreeing. A different sign, number or value is a disagreement.
Reply with JSON only: {"agrees": true or false, "book_answer": "the book's final answer in plain text",
 "note": "one short sentence"}"""

ROOT_WORDS = {"root", "sqrt", "square"}


def _content_words(s):
    return {w for w in _norm(s).split() if w not in FILLER and w not in ROOT_WORDS and not w.isdigit()}


def code_find_block(question, reference_text):
    """Find an Example or Theorem that is the SAME problem, decided by code (no AI quote needed).
    Same key words and exactly the same numbers. Returns (label, body) or None."""
    q_words, q_nums = _content_words(question), _numbers(question)
    if not q_words:
        return None
    for label, body in _blocks_of(reference_text):
        if not re.match(r"\s*(Example|Theorem)\s+[\d.]+\s*[:(]", body):
            continue
        statement = STATEMENT_END.split(LABEL_START.sub("", body, count=1), maxsplit=1)[0]
        b_words, b_nums = _content_words(statement), _numbers(statement)
        if b_words and b_nums == q_nums and len(b_words & q_words) / len(b_words | q_words) >= 0.8:
            return label, body
    return None


def check_with_book(question, solution, reference_text, image_bytes=None, mime="image/png"):
    same = code_find_block(question, reference_text)
    if same:                                   # code proved it is the same problem; the AI only compares answers
        label, body = same
        parts = [{"text": f"STUDENT'S PROBLEM:\n{question}\n\nPROPOSED SOLUTION (JSON):\n{json.dumps(solution)}\n\n"
                          f"BOOK TEXT FOR THIS PROBLEM:\n{body}"}]
        out = _call(BLOCK_COMPARE_SYSTEM, parts, temperature=0.0)
        return {"found": True, "agrees": bool(out.get("agrees")), "book_answer": str(out.get("book_answer", "")),
                "matched_label": label, "note": str(out.get("note", ""))}
    parts = [{"text": f"STUDENT'S PROBLEM:\n{question or '(see image)'}\n\n"
                      f"PROPOSED SOLUTION (JSON):\n{json.dumps(solution)}\n\n"
                      f"REFERENCE TEXT FROM THE NCERT BOOK:\n{reference_text}"}]
    if image_bytes:
        parts.append(_image_part(image_bytes, mime))
    out = _call(BOOK_CHECK_SYSTEM, parts, temperature=0.0)
    quote = str(out.get("book_problem", ""))
    found = bool(out.get("found")) and claim_is_real(quote, reference_text, question)
    located = locate_block(quote, reference_text) if found else None
    return {"found": found, "agrees": bool(out.get("agrees")) if found else None,
            "book_answer": str(out.get("book_answer", "")) if found else "",
            "matched_label": located[0] if located else "",     # found by code, not told by the AI
            "note": str(out.get("note", ""))}


def _norm(s):
    """Lower-case words and numbers. Letters and digits are split, so "cos2" and "cos^2" look the same."""
    return " ".join(re.findall(r"[a-z]+|\d+", (s or "").lower()))


LABEL_START = re.compile(r"^\s*(?:(?:Example|Theorem|EXERCISE)\s*[\d.]+\s*[:.(]?|\d+\.)\s*", re.I)
STATEMENT_END = re.compile(r"\b(?:Solution|Proof)\s*:|\n\s*\d+\.\s|BOOK ANSWERS/HINTS", re.I)
FIGURE_REF = re.compile(r"\(?\s*see\s+fig\.?\s*[\d.]+\s*\)?|\bfig\.?\s*[\d.]+", re.I)
FILLER = {"prove", "show", "that", "find", "determine", "consider", "is", "are", "the", "of", "a", "an", "and"}


def _numbers(s):
    return set(re.findall(r"\d+(?:\.\d+)?", FIGURE_REF.sub(" ", s or "")))


def _blocks_of(reference_text):
    """Split the reference into (label, body) pairs. Each block starts with [label]."""
    out = []
    for block in reference_text.split("\n\n=====\n\n"):
        m = re.match(r"\s*\[([^\]]+)\]\n?(.*)", block, re.S)
        if m:
            out.append((m.group(1).strip(), m.group(2)))
    return out


def locate_block(quote, reference_text):
    """Which block of the book really contains these words? Returns (label, body) or None.
    The label comes from our own code, not from the AI."""
    q = _norm(quote)
    for label, body in _blocks_of(reference_text):
        if q and q in _norm(body):
            return label, body
    return None


def statement_of(body, quote):
    """The problem as printed in the book, starting where the copied words start,
    ending at its Solution/Proof or at the next numbered question."""
    words = quote.strip().split()
    start = body.find(" ".join(words[:4])) if len(words) >= 4 else -1
    part = body[start:] if start >= 0 else body
    first = LABEL_START.sub("", part, count=1)
    return STATEMENT_END.split(first, maxsplit=1)[0]


def claim_is_real(quote, reference_text, question):
    """Do not trust the AI's claim "this problem is in the book". Prove it in code:
    1. the copied words must really be in the reference text,
    2. the problem the book prints there must match the student's problem,
    3. every number in the book's problem must also be in the student's problem.
       (The PDF loses the root sign, so sqrt(2) and sqrt(3) look alike. The numbers tell them apart.)"""
    q = _norm(quote)
    if len(q.split()) < 3 or q not in _norm(reference_text):
        return False
    located = locate_block(quote, reference_text)
    if not located:
        return False
    statement = statement_of(located[1], quote)
    book_words = {w for w in _norm(statement).split() if w not in FILLER and not w.isdigit()}
    student_words = set(_norm(question).split())
    if book_words and len(book_words & student_words) / len(book_words) < 0.5:
        return False
    return _numbers(statement) <= _numbers(question)


INTAKE_SYSTEM = """You are the front desk of a Class 10 NCERT maths tutor app.
Read the student's message (and photo if there is one). Do two things:
1. Copy the problem text as printed, in plain words (maths written simply, like cos^2 theta - sin^2 theta,
   sqrt(5), 3/4). If there is a figure, add one short sentence about its labels and numbers.
2. Decide if it is in scope. In scope = a maths problem at Class 10 level or below (real numbers, polynomials,
   linear equations, quadratic equations, arithmetic progressions, triangles, coordinate geometry, trigonometry,
   applications of trigonometry, circles, areas related to circles, surface areas and volumes, statistics,
   probability, and basic arithmetic and algebra). Out of scope = anything above Class 10 (calculus, differential
   equations, matrices, vectors, complex numbers, university maths) or not a maths problem at all.
Proofs count as in scope: proving a number is irrational, proving trigonometric identities, and word problems.
When in doubt, answer in_scope=true. Only answer false when you are sure it is above Class 10 or not maths.
Reply with JSON only: {"question": "the problem text", "in_scope": true or false,
 "reason": "one short sentence for the student if out of scope"}"""


# Words that settle the scope question in code, so one wrong AI guess cannot block a real Class 10 problem.
OUT_OF_SCOPE = re.compile(r"differential equation|partial derivative|\bintegra(l|te|tion)\b|\bderivative\b|"
                          r"differentiat|\blimits?\b of|\bmatri(x|ces)\b|eigen|laplace|fourier|"
                          r"\bdeterminant\b|\bvectors?\b|complex numbers?", re.I)
IN_SCOPE = re.compile(r"irrational|rational number|real numbers?|euclid|\bhcf\b|\blcm\b|prime factor|"
                      r"polynomial|zeroes|zeros of|linear equations?|quadratic|discriminant|"
                      r"arithmetic progression|\bap\b|common difference|triangle|similar|pythagoras|"
                      r"coordinate|distance formula|section formula|trigonometr|\b(sin|cos|tan|sec|cosec|cot)\b|"
                      r"\bcircles?\b|tangent to|\bchord\b|\bsector\b|surface area|\bcone\b|\bcylinder\b|"
                      r"\bsphere\b|frustum|\bmedian\b|\bmode\b|class interval|probability", re.I)


def scope_by_keywords(text):
    """True = clearly Class 10, False = clearly above it, None = not sure (ask the AI)."""
    if OUT_OF_SCOPE.search(text or ""):
        return False
    if IN_SCOPE.search(text or ""):
        return True
    return None


def intake(question, image_bytes=None, mime="image/png"):
    """One cheap call: read the problem (photo or text) and check it belongs in this app."""
    parts = [{"text": f"Student's message: {question or '(see the photo)'}"}]
    if image_bytes:
        parts.append(_image_part(image_bytes, mime))
    out = _call(INTAKE_SYSTEM, parts, temperature=0.0)
    text = str(out.get("question", "")).strip() or (question or "")
    by_words = scope_by_keywords(text + " " + (question or ""))
    in_scope = bool(out.get("in_scope", True)) if by_words is None else by_words
    reason = str(out.get("reason", "")) or "This problem looks above Class 10 level."
    return {"question": text, "in_scope": in_scope, "reason": reason}
