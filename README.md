# Antswer

A Class 10 NCERT maths doubt solver. The name is ant + answer: a small helper that carries a student's doubt until it is solved.

A student types a maths problem or uploads a photo of it. The app solves it step by step in NCERT style, checks the answer against the textbook, and answers follow-up doubts such as "I didn't understand step 3".

## Why I built it
During the Class 10 lockdown I could not afford tuition, and free homework apps paywalled after a few uses and often gave wrong answers. Antswer is free to use and checks its answers against the book.

## How it works
1. A photo is read into text, and the app checks the problem is Class 10 level. Anything above that is refused.
2. The problem is searched against the textbook in `textbook/` (BM25 keyword search, `retriever.py`).
3. The AI solves it and returns JSON: steps, plain explanations, and each equation as separate LaTeX (`gemini_client.py`).
4. Equations are drawn as real maths symbols (√, fractions, powers). A downloadable PNG of the full answer is made with matplotlib (`math_render.py`).
5. The answer is checked against the NCERT book itself: the solved Example, or the answers list at the back (`bookref.py`). The code verifies that the AI really found the problem in the book before trusting it.
6. If the check disagrees, the app solves again, up to 3 tries, without telling the AI the book's answer (`pipeline.py`).
7. If the book has nothing for the problem, a second independent solve is used instead. If it still cannot confirm, the student sees a clear "I am NOT sure" warning.
8. Problems, results and follow-up chats are saved in SQLite (`db.py`), shown in the sidebar.

## Tech
Python, Streamlit, SQLite, OpenAI API (plain REST with `requests`), matplotlib, pypdf, pytest.
The code can also call the Gemini API. It was tested with OpenAI only.

## Run (Windows)
```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Paste your OpenAI API key into the box in the sidebar. It is kept only while the app runs.

## Add the textbook
Download the Class 10 Maths PDFs from ncert.nic.in and put them in the `textbook/` folder. The PDFs are not included in this repository. Restart the app.

## Tests
`python -m pytest -q test_all.py`
The tests use fake AI replies, so they need no API key.

## Known limits
- The AI can still be wrong. The book check and retries reduce this but do not remove it.
- The PDF text for maths symbols is scrambled, so an AI reads the book text and can misread it.
- Keyword search can miss a passage written with different words.
- Accuracy has been checked by hand on a small set of questions, not measured on a large test set.
- Class 10 only for now.
