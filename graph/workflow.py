"""LangGraph orchestration of the ShodhMitra agents.

The pipeline is a directed graph:
  planning -> search -> ranking -> screening -> reader -> analysis -> comparison -> gaps -> feasibility -> validation

Runs can start at any node and stop after any node, so the dashboard can pause for
the user (approve the plan, choose papers, upload PDFs) and resume later. All results
are stored in SQLite/ChromaDB, so a stopped run never loses work.
"""
from __future__ import annotations

from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from agents import (analysis_agent, comparison_agent, feasibility_agent, gap_agent, planning_agent,
                    ranking_agent, reader_agent, screening_agent, search_agent, validation_agent)

ORDER = ["planning", "search", "ranking", "screening", "reader", "analysis", "comparison", "gaps", "feasibility", "validation"]

LABELS = {
    "planning": "Planning agent: research questions and queries",
    "search": "Search agent: OpenAlex, Semantic Scholar, arXiv, PubMed",
    "ranking": "Ranking agent: relevance, citation, recency and venue scores",
    "screening": "Screening agent: inclusion/exclusion criteria (PRISMA)",
    "reader": "Reader agent: downloading and reading PDFs",
    "analysis": "Analysis agent: quote-verified paper cards",
    "comparison": "Comparison agent: cross-paper matrix",
    "gaps": "Gap agent: evidence-backed research gaps",
    "feasibility": "Feasibility agent: datasets and checklist score",
    "validation": "Validation agent: re-checking every quote",
}

# Stages after which the dashboard waits for the user.
CHECKPOINTS = {"planning": "Review the plan, then run the search.",
               "screening": "Pick papers and upload paywalled PDFs, then run the analysis."}


class RunState(TypedDict, total=False):
    project_id: int
    start: str
    stop: str
    results: dict
    progress: Callable[[str], None] | None


def _node(name: str):
    def fn(state: RunState) -> RunState:
        pid, progress = state["project_id"], state.get("progress")
        if progress:
            progress(LABELS[name])
        if name == "planning":
            out = planning_agent.run(pid)
        elif name == "search":
            out = search_agent.run(pid)
        elif name == "ranking":
            out = ranking_agent.run(pid)
        elif name == "screening":
            out = screening_agent.run(pid, progress=progress)
        elif name == "reader":
            out = reader_agent.run(pid, progress=progress)
        elif name == "analysis":
            out = analysis_agent.run(pid, progress=progress)
        elif name == "comparison":
            out = {"rows": len(comparison_agent.run(pid).get("rows", []))}
        elif name == "gaps":
            out = gap_agent.run(pid)
        elif name == "feasibility":
            out = feasibility_agent.run(pid)
        else:
            out = validation_agent.run(pid)
        results = dict(state.get("results") or {})
        results[name] = out
        return {"results": results}
    return fn


def _router(name: str):
    def route(state: RunState) -> str:
        if state.get("stop") == name:
            return END
        return ORDER[ORDER.index(name) + 1]
    return route


def _start_router(state: RunState) -> str:
    return state.get("start", "planning")  # type: ignore[return-value]


def build():
    g = StateGraph(RunState)
    for name in ORDER:
        g.add_node(name, _node(name))
    g.add_conditional_edges(START, _start_router, {n: n for n in ORDER})
    for i, name in enumerate(ORDER):
        targets = {END: END}
        if i + 1 < len(ORDER):
            targets[ORDER[i + 1]] = ORDER[i + 1]
        g.add_conditional_edges(name, _router(name) if i + 1 < len(ORDER) else (lambda s: END), targets)
    return g.compile()


_graph = None


def run(project_id: int, start: str, stop: str, progress: Callable[[str], None] | None = None) -> dict:
    """Run the agents from `start` to `stop` (inclusive)."""
    global _graph
    if _graph is None:
        _graph = build()
    state = {"project_id": project_id, "start": start, "stop": stop, "results": {}, "progress": progress}
    final = _graph.invoke(state, {"recursion_limit": 30})
    return final.get("results", {})
