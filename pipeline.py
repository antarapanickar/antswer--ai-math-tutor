"""Solve, check against the textbook, and automatically solve again if the check fails.

Status values returned:
  "book_match"  final answer agrees with the NCERT book (example solution or answers list)
  "self_match"  book had nothing for this problem, but a second independent AI solve agrees
  "unsure"      still disagreeing after all tries: the app tells the student not to trust it
We never give the book's answer to the solver. A solver that is told the answer can invent
steps to reach it. It only gets told that its last answer was judged wrong.
"""
import gemini_client as gc

MAX_TRIES = 3


def final_answer_text(sol):
    return "; ".join(m for m in sol.get("final_answer_math", []) if m) or sol.get("final_answer_text", "")


def retry_note(sol, why):
    return ("Your previous attempt ended with: " + final_answer_text(sol) + ". A checker judged it WRONG"
            + (f" ({why})" if why else "") + ". Solve the problem again from scratch. Re-read the problem "
            "and any figure carefully: which side or angle is which, the signs, and every calculation. "
            "Do not repeat the same final answer unless you have re-derived it and are sure.")


def solve_with_checks(question, passages, image=None, mime="image/png", book_text="", book_labels=(),
                      max_tries=MAX_TRIES, check=True):
    """Returns dict: solution, status, tries, book_answer, book_labels, note, history."""
    note, history = None, []
    sol, res = None, {}
    for attempt in range(1, max_tries + 1):
        sol = gc.solve(question, passages, image, mime, extra_note=note)
        if not check:
            return {"solution": sol, "status": "unchecked", "tries": attempt, "book_answer": "",
                    "book_labels": list(book_labels), "note": "", "history": history}
        res = {"found": False}
        if book_text:
            res = gc.check_with_book(question, sol, book_text, image, mime)
        if res["found"]:
            source = "book_match"
        else:
            ok, why = gc.verify(question, sol, image, mime)
            res = {"found": False, "agrees": ok, "book_answer": "", "note": why}
            source = "self_match"
        history.append({"try": attempt, "final": final_answer_text(sol), "source": source,
                        "agrees": res["agrees"], "note": res["note"]})
        if res["agrees"]:
            return {"solution": sol, "status": source, "tries": attempt,
                    "book_answer": res.get("book_answer", ""), "book_labels": list(book_labels),
                    "matched_label": res.get("matched_label", ""), "note": res["note"], "history": history}
        note = retry_note(sol, res["note"])
    return {"solution": sol, "status": "unsure", "tries": max_tries,
            "book_answer": res.get("book_answer", ""), "book_labels": list(book_labels),
            "note": res.get("note", ""), "history": history}
