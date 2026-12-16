"""Antswer: NCERT Class 10 Maths Doubt Solver.
Run:  python -m streamlit run app.py
"""
import os
import re

import streamlit as st

import db
import gemini_client as gc
from math_render import clean_latex, math_to_png, solution_card_png, strip_dollars
import pipeline
from bookref import BookReference
from retriever import Retriever, load_textbook

st.set_page_config(page_title="Antswer", page_icon="🐜", layout="centered")


@st.cache_resource
def get_retriever():
    chunks = load_textbook("textbook")
    return Retriever(chunks), len(chunks)


@st.cache_resource
def get_bookref():
    return BookReference("textbook")


def show_math(lines):
    for m in lines:
        m = clean_latex(m)
        if m:
            try:
                st.latex(m)
            except Exception:
                st.code(m)


def show_solution(sol):
    st.subheader(strip_dollars(sol["topic"]))
    for i, s in enumerate(sol["steps"], 1):
        st.markdown(f"**Step {i}: {strip_dollars(s['title'])}**")
        st.write(strip_dollars(s["explain"]))
        show_math(s["math"])
    st.markdown("---")
    st.markdown("**Final answer**")
    show_math(sol["final_answer_math"])
    if sol["final_answer_text"]:
        st.write(strip_dollars(sol["final_answer_text"]))


def show_followup(content):
    st.write(strip_dollars(content.get("explain", "")))
    show_math(content.get("math", []))


# ---------- sidebar ----------
retriever, n_chunks = get_retriever()
with st.sidebar:
    st.header("Your past doubts")
    history = db.recent_problems()
    if not history:
        st.caption("Problems you solve will be listed here.")
    for item in history:
        if st.button(db.history_label(item), key=f"h{item['id']}", help=item["topic"]):
            q, sol, msgs, rep = db.load_problem(item["id"])
            st.session_state.update(problem_id=item["id"], question=q, solution=sol, chat=msgs,
                                    image=None, report=rep)
    if history:
        st.caption("🕺🏽 matches the textbook   [Not sure] could not be confirmed")
        topics = db.topic_counts(3)
        if topics:
            st.caption("Most practised: " + ", ".join(f"{t} ({n})" for t, n in topics))
    st.divider()
    st.caption(f"Textbook loaded: {n_chunks} passages" if n_chunks
               else "No textbook found. Add PDF/TXT files to the textbook/ folder.")
    provider = os.environ.get("TUTOR_PROVIDER", "openai").lower()
    if provider not in ("openai", "gemini"):
        provider = "openai"
    os.environ["TUTOR_PROVIDER"] = provider
    key_name = "OPENAI_API_KEY" if provider == "openai" else "GEMINI_API_KEY"
    st.subheader("API key")
    typed = st.text_input(f"{key_name} (only kept while the app runs)", type="password")
    if typed.strip():
        os.environ[key_name] = typed.strip()
    st.caption("Key is set." if os.environ.get(key_name) else "Paste your key above.")
    st.divider()
    check = st.checkbox("Double-check the answer (slower)", value=True)

# ---------- main ----------
st.title("Antswer")
st.caption("Class 10 maths doubt solver, based on NCERT. Type your problem or upload a photo of it.")

with st.form("ask"):
    question = st.text_area("Type your problem", height=90, placeholder="Example: Prove that √5 is irrational")
    upload = st.file_uploader("or upload a photo", type=["png", "jpg", "jpeg"])
    go = st.form_submit_button("Solve it")

if go:
    if not question.strip() and not upload:
        st.warning("Please type a problem or upload a photo.")
    else:
        img = upload.getvalue() if upload else None
        mime = upload.type if upload else "image/png"
        try:
            with st.spinner("Reading the problem..."):
                # reads a photo into text (textbook search needs words) and checks the problem is Class 10 level
                intake = gc.intake(question.strip(), img, mime)
            if not intake["in_scope"]:
                st.warning("This app only helps with Class 10 NCERT maths. "
                           + (intake["reason"] or "This problem looks outside Class 10 maths.")
                           + " Please ask your teacher or a tool built for that level.")
                st.stop()
            problem = intake["question"]
            passages = retriever.search(problem, k=3) if problem else []
            book_text, book_labels = get_bookref().reference_text(problem) if problem else ("", [])
            with st.spinner("Solving and checking against the textbook (this can take a minute)..."):
                result = pipeline.solve_with_checks(problem, passages, img, mime, book_text, book_labels,
                                                    check=check)
            sol = result["solution"]
            pid = db.save_problem(problem, sol, result["status"] in ("book_match", "self_match"),
                                  status=result["status"], report=result)
            st.session_state.update(problem_id=pid, question=problem, solution=sol, chat=[],
                                    image=img, mime=mime, report=result)
        except gc.GeminiError as e:
            st.error(str(e))

if "solution" in st.session_state:
    sol = st.session_state["solution"]
    if st.session_state.get("image"):
        st.image(st.session_state["image"], caption="Your question", width=320)
    rep = st.session_state.get("report") or {}
    status = rep.get("status")
    if status == "book_match":
        st.success("Matches the NCERT textbook answer"
                   + (f" ({rep['matched_label']})." if rep.get("matched_label") else ".")
                   + (f" (The first answer was wrong, so I solved it again {rep['tries'] - 1} time(s) "
                      "until it matched.)" if rep.get("tries", 1) > 1 else ""))
    elif status == "self_match":
        st.info("The textbook has no answer for this exact problem, so I checked it by solving it a second "
                "time. Both solves agree. This is a good sign, but not a guarantee.")
    elif status == "unsure":
        st.error("I am NOT sure this answer is right. I tried " + str(rep.get("tries")) + " times and the "
                 "check still disagreed. Please compare with your textbook or ask your teacher."
                 + (f" The textbook's answer looks like: {rep['book_answer']}" if rep.get("book_answer") else ""))
    if status == "unsure":
        st.caption("The steps below may contain a mistake.")
    related = [re.sub(r"\s*\(.*?\)", "", x) for x in (rep.get("book_labels") or [])]
    if related and status in ("self_match", "unsure"):
        st.caption("Related parts of the textbook (similar, not the same problem): " + ", ".join(related))

    show_solution(sol)

    png = solution_card_png(sol)
    if png:
        st.download_button("Download answer as image", png, file_name="answer.png", mime="image/png")

    st.divider()
    st.subheader("Didn't understand a step?")
    for role, content in st.session_state.get("chat", []):
        with st.chat_message("user" if role == "student" else "assistant"):
            if role == "student":
                st.write(content["text"])
            else:
                show_followup(content)

    doubt = st.chat_input("Example: I didn't understand step 3")
    if doubt:
        pid = st.session_state["problem_id"]
        passages = retriever.search(st.session_state["question"] + " " + doubt, k=2)
        try:
            with st.spinner("Thinking..."):
                reply = gc.followup(st.session_state["question"], sol, st.session_state["chat"], doubt, passages)
            db.save_message(pid, "student", {"text": doubt})
            db.save_message(pid, "tutor", reply)
            st.session_state["chat"] += [("student", {"text": doubt}), ("tutor", reply)]
            st.rerun()
        except gc.GeminiError as e:
            st.error(str(e))
