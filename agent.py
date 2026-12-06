import argparse, operator, os, sqlite3
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END

load_dotenv()  # reads OPENROUTER_API_KEY and MODEL from .env
MODEL = os.getenv("MODEL", "")
DB = os.getenv("DB", "research.db")

PROMPTS = {
    "research": "You are the Research Agent. Extract the key facts. Respond to earlier objections.",
    "critic": "You are the Critic Agent. Find gaps and bias in the research.",
    "counter": "You are the Counter-Argument Agent. Challenge the assumptions.",
    "judge": "You are the Judge Agent. Weigh the evidence and say what holds up.",
    "synthesis": "You are the Synthesis Agent. Write a plain-text report with these sections: "
                 "Multiple Viewpoints, Pros & Cons, Risks & Bias, Final Verdict.",
}

class State(TypedDict):
    task: str
    notes: Annotated[list, operator.add]  
    round: int
    max_rounds: int
    report: str
    feedback: str

_llm = None

def llm(system, user):
    global _llm
    if os.getenv("DEMO"):  
        return "(demo reply) " + system.split(".")[0]
    if _llm is None:
        from langchain_openai import ChatOpenAI
        _llm = ChatOpenAI(model=MODEL, base_url="https://openrouter.ai/api/v1",
                          api_key=os.environ["OPENROUTER_API_KEY"])
    return _llm.invoke([("system", system), ("human", user)]).content

def context(s):
    return f"TASK:\n{s['task']}\n\nDEBATE SO FAR:\n" + "\n\n".join(s["notes"])

def agent(name):
    def node(s: State):
        reply = llm(PROMPTS[name] + " Be concise.", context(s))
        out = {"notes": [f"[{name}] {reply}"]}
        if name == "judge":
            out["round"] = s["round"] + 1
        return out
    return node

def synthesis(s: State):
    extra = ""
    if s["feedback"]:
        extra = f"\n\nPREVIOUS REPORT:\n{s['report']}\n\nHUMAN FEEDBACK:\n{s['feedback']}"
    return {"report": llm(PROMPTS["synthesis"], context(s) + extra)}

def human(s: State):
    print(f"\n{'=' * 60}\n{s['report']}\n{'=' * 60}")
    fb = input("Press Enter to approve, or type changes: ").strip()
    return {"feedback": fb}

def build_graph():
    g = StateGraph(State)
    for name in ("research", "critic", "counter", "judge"):
        g.add_node(name, agent(name))
    g.add_node("synthesis", synthesis)
    g.add_node("human", human)

    
    g.add_edge(START, "research")
    g.add_edge("research", "critic")             
    g.add_edge("research", "counter")           
    g.add_edge(["critic", "counter"], "judge")  
    g.add_conditional_edges("judge",
        lambda s: "research" if s["round"] < s["max_rounds"] else "synthesis",
        ["research", "synthesis"])
    g.add_edge("synthesis", "human")
    g.add_conditional_edges("human",
        lambda s: "synthesis" if s["feedback"] else END, ["synthesis", END])
    return g.compile()

def connect():
    db = sqlite3.connect(DB)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, task TEXT, report TEXT,
        status TEXT DEFAULT 'incomplete', created TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, run_id INTEGER,
        agent TEXT, content TEXT);
    """)
    return db

def ask(db, question, files, rounds):
    task = question + "".join(
        f"\n\n--- {f} ---\n{Path(f).read_text(encoding='utf-8')}" for f in files)
    with db:
        run = db.execute("INSERT INTO runs(task) VALUES(?)", (task,)).lastrowid
    state = {"task": task, "notes": [], "round": 0, "max_rounds": rounds,
             "report": "", "feedback": ""}
    config = {"recursion_limit": 100}
    for step in build_graph().stream(state, config, stream_mode="updates"):
        for name, out in step.items():
            print(f"✓ {name}")
            text = out.get("report") or "\n".join(out.get("notes", [])) or out.get("feedback", "")
            with db:  # saved after every step
                db.execute("INSERT INTO messages(run_id,agent,content) VALUES(?,?,?)",
                           (run, name, text or "approved"))
                if "report" in out:
                    db.execute("UPDATE runs SET report=? WHERE id=?", (out["report"], run))
                if name == "human" and not out["feedback"]:
                    db.execute("UPDATE runs SET status='approved' WHERE id=?", (run,))
    print(f"Saved as run #{run} in {DB}")

def main():
    p = argparse.ArgumentParser(description="Multi-agent research CLI")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("-f", "--file", action="append", default=[], help="text document")
    a.add_argument("-r", "--rounds", type=int, default=1, help="debate rounds (1-5)",
                   choices=range(1, 6))
    sub.add_parser("history")
    sub.add_parser("show").add_argument("id", type=int)
    args = p.parse_args()
    db = connect()
    if args.cmd == "ask":
        try:
            ask(db, args.question, args.file, args.rounds)
        except KeyboardInterrupt:
            raise SystemExit("\nStopped. Finished steps are saved.")
        except Exception as e:
            raise SystemExit(f"Error: {e}")
    elif args.cmd == "history":
        for r in db.execute("SELECT id,created,status,substr(task,1,60) FROM runs"):
            print(*r, sep=" | ")
    else:
        for name, text in db.execute(
                "SELECT agent,content FROM messages WHERE run_id=? ORDER BY id", (args.id,)):
            print(f"\n## {name}\n{text}")

if __name__ == "__main__":
    main()
