"""LangGraph is the master controller: plan -> run waves (parallel inside a wave) -> copilot."""
import asyncio
from operator import or_
from typing import Annotated, TypedDict, get_args, get_origin, get_type_hints

try:
    from langgraph.graph import StateGraph, START, END
except ImportError:
    START, END = "__start__", "__end__"

    class _CompiledGraph:
        def __init__(self, state_cls, nodes, edges, conditionals):
            self._nodes = nodes
            self._edges = edges
            self._conditionals = conditionals
            self._reducers = {}
            for key, hint in get_type_hints(state_cls, include_extras=True).items():
                if get_origin(hint) is Annotated:
                    args = get_args(hint)
                    if len(args) >= 2 and callable(args[1]):
                        self._reducers[key] = args[1]

        async def ainvoke(self, state: dict, config: dict | None = None) -> dict:
            current = dict(state)
            cfg = config or {"configurable": {}}
            node_name = self._edges.get(START)
            while node_name and node_name != END:
                fn = self._nodes[node_name]
                patch = await fn(current, cfg)
                if isinstance(patch, dict):
                    for key, value in patch.items():
                        reducer = self._reducers.get(key)
                        if reducer is not None and key in current and current[key] is not None:
                            current[key] = reducer(current[key], value)
                        else:
                            current[key] = value
                if node_name in self._conditionals:
                    node_name = self._conditionals[node_name](current)
                else:
                    node_name = self._edges.get(node_name, END)
            return current

    class StateGraph:
        def __init__(self, state_cls):
            self._state_cls = state_cls
            self._nodes = {}
            self._edges = {}
            self._conditionals = {}

        def add_node(self, name, fn):
            self._nodes[name] = fn

        def add_edge(self, src, dst):
            self._edges[src] = dst

        def add_conditional_edges(self, src, router_fn):
            self._conditionals[src] = router_fn

        def compile(self):
            return _CompiledGraph(self._state_cls, self._nodes, self._edges, self._conditionals)

from . import agents
from .schemas import AgentResult


class State(TypedDict, total=False):
    query: str
    folder_id: str
    folder_name: str
    session_id: str
    documents: list
    graph_context: dict
    drawing_context: dict
    specification_selections: list
    conversation_history: list
    plan: list
    waves: list
    wave_index: int
    agent_results: Annotated[dict, or_]     # each agent writes only its own key
    answer: str


async def plan_node(s, config):
    waves = agents.plan(s["query"])
    emit = (config or {}).get("configurable", {}).get("emit")
    if emit:
        await emit({
            "type": "plan",
            "agents": [a for w in waves for a in w] + ["copilot"],
            "waves": waves,
        })
    return {"waves": waves, "wave_index": 0, "agent_results": {}}


async def _one(aid, s, emit):
    spec, res = agents.SPECS[aid], s.get("agent_results", {})
    if emit:
        await emit({"type": "agent_start", "id": aid, "title": spec.title, "wave": s.get("wave_index", 0)})
    bad = [
        d for d in spec.hard
        if d in {a for w in s["waves"] for a in w}
        and res.get(d, {}).get("status") in ("failed", "skipped", None)
    ]
    r = (
        AgentResult(agent_id=aid, status="skipped", warnings=[f"Skipped: needs {', '.join(bad)}"])
        if bad
        else await agents.run_agent(spec, s)
    )
    if emit:
        await emit({
            "type": "agent_done",
            "id": aid,
            "title": spec.title,
            "status": r.status,
            "ms": r.execution_time_ms,
            "reason": r.warnings[0] if r.warnings else "",
        })
    return aid, r.model_dump()


async def wave_node(s, config):
    emit = (config or {}).get("configurable", {}).get("emit")
    wave = s["waves"][s["wave_index"]]
    out = await asyncio.gather(*[_one(a, s, emit) for a in wave])   # parallel agents
    return {"agent_results": dict(out), "wave_index": s["wave_index"] + 1}


async def finish_node(s, config):
    emit = (config or {}).get("configurable", {}).get("emit")
    if emit:
        await emit({"type": "agent_start", "id": "copilot", "title": "Nanvi AI Assistant", "wave": len(s.get("waves", []))})
    r = await agents.run_agent(agents.SPECS["copilot"], s)
    if emit:
        await emit({
            "type": "agent_done",
            "id": "copilot",
            "title": "Nanvi AI Assistant",
            "status": r.status,
            "ms": r.execution_time_ms,
            "reason": r.warnings[0] if r.warnings else "",
        })
    ans = r.output.get("answer") or "; ".join(r.warnings) or "No answer produced."
    if any(token in s["query"].casefold() for token in ("quot", "quat", "pricing", "cost")):
        ans = agents.grounded_quotation_answer(s, s.get("agent_results", {}), ans)
    r.output.setdefault("presentation", agents.build_presentation(s, s.get("agent_results", {})))
    return {"agent_results": {"copilot": r.model_dump()}, "answer": ans}


def build():
    g = StateGraph(State)
    g.add_node("plan", plan_node)
    g.add_node("run_wave", wave_node)
    g.add_node("finish", finish_node)
    g.add_edge(START, "plan")
    g.add_edge("plan", "run_wave")
    g.add_conditional_edges("run_wave", lambda s: "run_wave" if s["wave_index"] < len(s["waves"]) else "finish")
    g.add_edge("finish", END)
    return g.compile()


GRAPH = build()
