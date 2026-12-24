"""Agent 11 - Research Mentor Chat.
Answers the researcher's questions about the gap and the solution using only the
project's papers. Every citation is verified; ideas not found in papers are labelled.
Also names each chat automatically and suggests follow-up questions."""
from __future__ import annotations

import re

from core import db, evidence, llm, vectorstore

NAME = "Mentor chat"

SYSTEM = (
    "You are ShodhMitra's Research Mentor. You guide a researcher using ONLY the paper excerpts provided. "
    "Cite excerpts with exact quotes. If the excerpts do not answer the question, say so plainly and "
    "suggest what to search for. Clearly separate your own unproven ideas from what papers say."
)

PROMPT = """Project topic: {topic}
Chosen research gap: {gap}

Conversation so far:
{history}

Researcher's question: {question}

Paper excerpts:
{context}

Return JSON:
{{"answer": "clear answer in markdown, 80-200 words; refer to papers as [paper_id]",
  "citations": [{{"paper_id": 0, "quote": "exact words from an excerpt"}}],
  "unproven_ideas": ["ideas that go beyond the papers"],
  "not_covered": true or false (true if the excerpts do not answer the question),
  "follow_up_questions": ["3 short follow-up questions the researcher might ask next"]}}
"""

STARTERS = [
    "Which dataset should I start with?",
    "What methods have been tried for this gap?",
    "What has failed before and why?",
    "Which paper should I read first?",
    "How would I evaluate a solution?",
]


def new_chat(project_id: int) -> int:
    return db.execute("INSERT INTO chats (project_id, title, created_at) VALUES (?,?,?)", (project_id, "New chat", db.now()))


def chats(project_id: int) -> list[dict]:
    return db.query("SELECT * FROM chats WHERE project_id=? ORDER BY id DESC", (project_id,))


def messages(chat_id: int) -> list[dict]:
    rows = db.query("SELECT * FROM messages WHERE chat_id=? ORDER BY id", (chat_id,))
    for r in rows:
        r["meta"] = db.loads(r["meta_json"], {})
    return rows


def _title_from(question: str) -> str:
    try:
        t = llm.complete("Write a 3-6 word title for a chat that starts with this question. Return only the title.",
                         question, prefer_lite=True).strip().strip('"')
        t = re.sub(r"[#*`]", "", t).splitlines()[0][:60]
        if t:
            return t
    except Exception:
        pass
    words = question.strip().rstrip("?").split()
    return " ".join(words[:6]).capitalize()[:60] or "Chat"


def ask(project_id: int, chat_id: int, question: str) -> dict:
    p = db.get_project(project_id)
    gap_txt = "not chosen yet"
    if p.get("chosen_gap_id"):
        g = db.query_one("SELECT title, description FROM gaps WHERE id=?", (p["chosen_gap_id"],))
        if g:
            gap_txt = f"{g['title']}: {g['description']}"
    history_rows = messages(chat_id)[-6:]
    history = "\n".join(f"{m['role']}: {m['content'][:400]}" for m in history_rows) or "(none)"
    papers = {x["id"]: x for x in db.papers(project_id)}
    chunks = vectorstore.search(project_id, question + " " + gap_txt, k=8)
    context = evidence.format_chunks(chunks, papers) or "(no papers indexed yet)"

    db.execute("INSERT INTO messages (chat_id, role, content, created_at) VALUES (?,?,?,?)",
               (chat_id, "user", question, db.now()))
    if not history_rows:
        db.execute("UPDATE chats SET title=? WHERE id=?", (_title_from(question), chat_id))

    data = llm.complete_json(SYSTEM, PROMPT.format(topic=p["topic"], gap=gap_txt, history=history,
                                                   question=question, context=context),
                             default={"answer": "Sorry, I could not produce an answer. Please try again."})
    cites = evidence.verify_items(data.get("citations", []))
    meta = {
        "citations": cites,
        "unproven_ideas": [i for i in data.get("unproven_ideas", []) if isinstance(i, str)],
        "not_covered": bool(data.get("not_covered")) or (not cites),
        "follow_up": [q for q in data.get("follow_up_questions", []) if isinstance(q, str)][:3],
    }
    answer = str(data.get("answer", ""))
    for pid, paper in papers.items():
        answer = answer.replace(f"[{pid}]", f"[{evidence.paper_label(paper)}]")
    db.execute("INSERT INTO messages (chat_id, role, content, meta_json, created_at) VALUES (?,?,?,?,?)",
               (chat_id, "assistant", answer, db.dumps(meta), db.now()))
    return {"answer": answer, **meta}


def export_chat(chat_id: int) -> str:
    chat = db.query_one("SELECT title FROM chats WHERE id=?", (chat_id,))
    lines = [f"# {chat['title'] if chat else 'Chat'}", ""]
    for m in messages(chat_id):
        lines.append(f"**{'You' if m['role'] == 'user' else 'ShodhMitra'}:** {m['content']}")
        for c in m["meta"].get("citations", []):
            lines.append(f"> {evidence.proof_line(c)}")
        lines.append("")
    return "\n".join(lines)
