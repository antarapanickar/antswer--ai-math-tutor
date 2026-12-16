import json, os, tempfile
import db, gemini_client as gc
from math_render import clean_latex, math_to_png, solution_card_png
from retriever import Retriever, load_textbook

def test_retrieval():
    r = Retriever(load_textbook("textbook"))
    assert "Real Numbers" in r.search("prove root 5 is irrational", 1)[0]["text"]
    assert "discriminant" in r.search("find the nature of roots of quadratic equation", 1)[0]["text"]
    assert "nth term" in r.search("find the 10th term of the AP", 1)[0]["text"]
    assert r.search("zzzz qqqq") == []

def test_clean_latex():
    assert clean_latex("$\\sqrt{5}$") == "\\sqrt{5}"
    assert clean_latex("\\(x^2\\)") == "x^2"
    assert clean_latex("`sqrt(5)`") == "\\sqrt{5}"
    assert clean_latex("\\[\\frac{a}{b}\\]") == "\\frac{a}{b}"

def test_png_has_pixels():
    for eq in [r"\sqrt{5}", r"x = \frac{-b \pm \sqrt{b^2-4ac}}{2a}", r"\dfrac{p}{q}", r"S_n = \frac{n}{2}\left(2a+(n-1)d\right)", r"x=3 \text{ cm}"]:
        png = math_to_png(eq)
        assert png and png[:4] == b"\x89PNG", eq

def test_card_and_bad_latex():
    sol = gc.normalise_solution({"topic": "Real Numbers", "steps": [
        {"title": "Assume", "explain": "Assume root 5 is rational.", "math": ["\\sqrt{5}=\\frac{p}{q}"]},
        {"title": "Bad", "explain": "x", "math": ["\\begin{aligned}a&=b\\end{aligned}"]}],
        "final_answer_math": "\\sqrt{5} \\text{ is irrational}", "final_answer_text": "So root 5 is irrational."})
    png = solution_card_png(sol)
    assert png and png[:4] == b"\x89PNG"
    from math_render import can_draw
    assert can_draw("\\sqrt{5}=\\frac{p}{q}") and not can_draw("\\begin{aligned}a&=b\\end{aligned}")
    open("/tmp/card.png", "wb").write(png)

def test_normalise_bad_shapes():
    s = gc.normalise_solution({"steps": ["junk", {"title": 1, "math": None}], "final_answer_math": None})
    assert s["steps"][0]["title"] == "1" and s["steps"][0]["math"] == []

def test_parse_json_fenced():
    assert gc.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert gc.parse_json('here {"a": 2} done') == {"a": 2}

def test_db(tmp_path):
    db.DB_PATH = str(tmp_path / "t.db")
    pid = db.save_problem("q", {"topic": "AP", "steps": []}, True)
    db.save_message(pid, "student", {"text": "hi"})
    q, sol, msgs = db.load_problem(pid)
    assert q == "q" and msgs[0][0] == "student" and db.topic_counts() == [("AP", 1)]

def test_mocked_flow(monkeypatch):
    calls = []
    def fake(system, parts, temperature=0.2, history=None):
        calls.append(system[:20]); 
        if "checker" in system: return {"agrees": True, "note": "ok"}
        if "did not understand" in system: return {"explain": "simpler", "math": ["x^2"]}
        return {"topic": "AP", "steps": [{"title": "t", "explain": "e", "math": ["a+d"]}], "final_answer_math": ["5"], "final_answer_text": "five"}
    monkeypatch.setattr(gc, "_call", fake)
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    sol = gc.solve("q", [])
    assert gc.verify("q", sol)[0] is True
    assert gc.followup("q", sol, [("student", {"text": "a"}), ("tutor", {"explain": "b", "math": []})], "step 1?", [])["explain"] == "simpler"

def test_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    try: gc.solve("q", []); assert False
    except gc.GeminiError as e: assert "GEMINI_API_KEY" in str(e)
