"""SQLite storage for problems and chat messages (student history)."""
import json
import sqlite3
import time

DB_PATH = "tutor.db"
STATUS_MARK = {"book_match": "🕺🏽 ", "unsure": "[Not sure] "}   # other statuses get no mark


def connect():
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS problems(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created REAL, question TEXT, topic TEXT, solution_json TEXT, verified INTEGER)""")
    con.execute("""CREATE TABLE IF NOT EXISTS messages(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        problem_id INTEGER, role TEXT, content_json TEXT, created REAL,
        FOREIGN KEY(problem_id) REFERENCES problems(id))""")
    # older database files do not have these two columns yet: add them once
    cols = {r[1] for r in con.execute("PRAGMA table_info(problems)")}
    if "status" not in cols:
        con.execute("ALTER TABLE problems ADD COLUMN status TEXT")
    if "report_json" not in cols:
        con.execute("ALTER TABLE problems ADD COLUMN report_json TEXT")
    return con


def save_problem(question, solution, verified=None, status=None, report=None):
    with connect() as con:
        cur = con.execute(
            "INSERT INTO problems(created, question, topic, solution_json, verified, status, report_json) "
            "VALUES (?,?,?,?,?,?,?)",
            (time.time(), question, solution.get("topic", ""), json.dumps(solution),
             None if verified is None else int(verified), status,
             json.dumps(report) if report else None))
        return cur.lastrowid


def save_message(problem_id, role, content):
    with connect() as con:
        con.execute("INSERT INTO messages(problem_id, role, content_json, created) VALUES (?,?,?,?)",
                    (problem_id, role, json.dumps(content), time.time()))


def recent_problems(limit=30):
    """List of dicts, newest first."""
    with connect() as con:
        rows = con.execute("SELECT id, question, topic, created, status FROM problems "
                           "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{"id": i, "question": q, "topic": t, "created": c, "status": s} for i, q, t, c, s in rows]


def load_problem(problem_id):
    """Returns (question, solution, chat messages, report or None)."""
    with connect() as con:
        p = con.execute("SELECT question, solution_json, report_json FROM problems WHERE id=?",
                        (problem_id,)).fetchone()
        msgs = con.execute("SELECT role, content_json FROM messages WHERE problem_id=? ORDER BY id",
                           (problem_id,)).fetchall()
    report = json.loads(p[2]) if p[2] else None
    return p[0], json.loads(p[1]), [(r, json.loads(c)) for r, c in msgs], report


def topic_counts(limit=5):
    with connect() as con:
        return con.execute("SELECT topic, COUNT(*) FROM problems WHERE topic != '' "
                           "GROUP BY topic ORDER BY 2 DESC, topic LIMIT ?", (limit,)).fetchall()


def history_label(item, width=34):
    when = time.strftime("%d %b", time.localtime(item["created"]))
    text = " ".join((item["question"] or "Photo question").split())
    text = text[:width] + ("..." if len(text) > width else "")
    return f"{STATUS_MARK.get(item['status'], '')}{text}  ({when})"
