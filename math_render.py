"""Cleans LaTeX from the model and turns it into an image.

Why: models mix up delimiters ( \\( \\), $, backticks ). We avoid the problem:
the model returns each equation as bare LaTeX, and we draw it ourselves.
"""
import io
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


FUNCS = r"(?<![\\A-Za-z])(cosec|sin|cos|tan|cot|sec|csc|log|ln|theta|alpha|beta|gamma|phi|pi)(?![A-Za-z])"


def _functions_upright(s):
    """cos^2 theta must be drawn as \\cos^2 theta (upright), not c * o * s. Text inside \\text{} is left alone."""
    parts = re.split(r"(\\text\{[^{}]*\})", s)
    out = []
    for p in parts:
        if p.startswith("\\text{"):
            out.append(p)
        else:
            p = re.sub(FUNCS, lambda m: "\\" + ("csc" if m.group(1) == "cosec" else m.group(1)), p)
            out.append(p)
    return "".join(out)


def balance_braces(s):
    """The AI sometimes forgets a closing }, and the screen then shows raw code in red.
    Close what is open, drop a stray }, and drop \\left \\right or \\begin \\end that do not pair up."""
    out, depth, i = [], 0, 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):        # an escaped character such as \\{ or \\}
            out.append(s[i:i + 2]); i += 2; continue
        if c == "{":
            depth += 1
        elif c == "}":
            if depth == 0:
                i += 1; continue
            depth -= 1
        out.append(c); i += 1
    t = "".join(out) + "}" * depth
    if len(re.findall(r"\\left\b", t)) != len(re.findall(r"\\right\b", t)):
        t = re.sub(r"\\(left|right)\b\s*", "", t)
    if len(re.findall(r"\\begin\{", t)) != len(re.findall(r"\\end\{", t)):
        t = re.sub(r"\\(begin|end)\{[^{}]*\}", "", t)
    return t


def clean_latex(s):
    """Remove delimiters the model may add and fix common code-style maths."""
    s = (s or "").strip()
    s = s.strip("`")
    s = re.sub(r"^\\\[|\\\]$", "", s)
    s = re.sub(r"^\\\(|\\\)$", "", s)
    s = s.strip().strip("$").strip()
    # safety net if the model slips and writes sqrt(5)
    s = re.sub(r"(?<!\\)\bsqrt\s*\(([^()]*)\)", r"\\sqrt{\1}", s)
    s = s.replace("*", r"\times ") if re.search(r"\d\s*\*\s*\d", s) else s
    return balance_braces(_functions_upright(s)).strip()


SUPER = str.maketrans("0123456789n", "⁰¹²³⁴⁵⁶⁷⁸⁹ⁿ")


def pretty_text(text):
    """Sentences must not contain code-style maths. sqrt(2) becomes √2, x^2 becomes x²."""
    t = text or ""
    t = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", t)
    for _ in range(3):   # fractions, also one inside another: \frac{a}{b} becomes a/b
        t = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}",
                   lambda x: (x.group(1) if re.fullmatch(r"[\w.]+", x.group(1)) else "(" + x.group(1) + ")")
                   + "/" + (x.group(2) if re.fullmatch(r"[\w.]+", x.group(2)) else "(" + x.group(2) + ")"), t)
    t = re.sub(r"\\text\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\(?:left|right)\b", "", t)
    for cmd, sym in (("times", "×"), ("theta", "θ"), ("pi", "π"), ("circ", "°"), ("pm", "±"), ("cdot", "·"),
                     ("neq", "≠"), ("leq", "≤"), ("geq", "≥"), ("le", "≤"), ("ge", "≥"), ("angle", "∠"),
                     ("triangle", "△"), ("therefore", "∴"), ("Rightarrow", "⇒"), ("implies", "⇒")):
        t = re.sub(r"\\" + cmd + r"(?![A-Za-z])", sym, t)
    t = re.sub(r"\\(sin|cos|tan|cot|sec|csc|cosec|log|ln)(?![A-Za-z])", r"\1", t)
    t = t.replace("\\,", " ")

    def root(match):
        inner = match.group(1).strip()
        return "√" + inner if re.fullmatch(r"[A-Za-z0-9.]+", inner) else "√(" + inner + ")"
    t = re.sub(r"(?i)\bsqrt\s*\(([^()]*)\)", root, t)
    t = re.sub(r"\^\s*\{?([0-9n])\}?", lambda m: m.group(1).translate(SUPER), t)
    t = re.sub(r"(?i)\btheta\b", "θ", t)
    return t.replace("<=", "≤").replace(">=", "≥").replace("!=", "≠")


def strip_dollars(text):
    """Plain text version of an explanation (removes $ and \\( \\), cleans code-style maths)."""
    text = re.sub(r"\\\(|\\\)|\\\[|\\\]", "", text or "")
    return pretty_text(text.replace("$", ""))


def to_mathtext(latex):
    """matplotlib understands a smaller LaTeX set. Convert what we can."""
    s = latex
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = re.sub(r"\\text\{([^}]*)\}", lambda m: r"\mathrm{" + m.group(1).replace(" ", r"\ ") + "}", s)
    s = s.replace(r"\,", r"\ ").replace(r"\;", r"\ ").replace(r"\!", "")
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\implies", r"\Rightarrow").replace(r"\therefore", r"\Rightarrow")
    return s


def can_draw(latex):
    """True if matplotlib can draw this equation (checked one by one)."""
    try:
        from matplotlib.mathtext import MathTextParser
        MathTextParser("path").parse(f"${to_mathtext(clean_latex(latex))}$", dpi=72, prop=None)
        return True
    except Exception:
        return False


def math_to_png(latex, fontsize=20, dpi=200):
    """One equation to PNG bytes. Returns None if matplotlib cannot draw it."""
    if not can_draw(latex):
        return None
    try:
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, f"${to_mathtext(clean_latex(latex))}$", fontsize=fontsize)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.08,
                    transparent=False, facecolor="white")
        plt.close(fig)
        return buf.getvalue()
    except Exception:
        plt.close("all")
        return None


def solution_card_png(solution, dpi=170):
    """Whole answer as one picture a student can save or share.
    An equation matplotlib cannot draw is shown as plain text, only that line."""
    lines = []  # (kind, text)

    def add_math(m):
        m = clean_latex(m)
        if not m:
            return
        lines.append(("math", m) if can_draw(m) else ("plain", m))

    lines.append(("title", strip_dollars(solution.get("topic", "Solution"))))
    for i, st in enumerate(solution.get("steps", []), 1):
        lines.append(("step", f"Step {i}: {strip_dollars(st.get('title', ''))}"))
        for w in textwrap.wrap(strip_dollars(st.get("explain", "")), 78):
            lines.append(("text", w))
        for m in st.get("math", []):
            add_math(m)
    lines.append(("step", "Final answer"))
    for m in solution.get("final_answer_math", []):
        add_math(m)
    for w in textwrap.wrap(strip_dollars(solution.get("final_answer_text", "")), 78):
        lines.append(("text", w))

    h = {"title": 0.55, "step": 0.5, "text": 0.28, "math": 0.55, "plain": 0.35}
    fig = plt.figure(figsize=(8.5, max(0.5 + sum(h[k] for k, _ in lines), 2)), facecolor="white")
    y = 1 - 0.3 / fig.get_figheight()
    for kind, txt in lines:
        if kind == "title":
            fig.text(0.04, y, txt, fontsize=15, weight="bold", va="top")
        elif kind == "step":
            fig.text(0.04, y, txt, fontsize=12, weight="bold", va="top", color="#1a4d8f")
        elif kind == "text":
            fig.text(0.04, y, txt, fontsize=11, va="top")
        elif kind == "plain":
            fig.text(0.08, y, txt, fontsize=11, va="top", family="monospace")
        else:
            fig.text(0.08, y, f"${to_mathtext(txt)}$", fontsize=16, va="top")
        y -= h[kind] / fig.get_figheight()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    return buf.getvalue()
