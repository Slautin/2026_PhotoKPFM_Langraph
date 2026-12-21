"""Assemble the photoKPFM LangGraph: pure nodes + instrument nodes (ops injected).

build_graph(ops) wires the diagram's control flow and returns a compiled app.
The SAME graph runs live or on the emulator - only `ops` differs.
"""
from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph

from nodes.instrument import measure_ref, measure_well
from nodes.pure import finalize, gp_select, scheduler, setup
from ops.base import InstrumentOps
from states.main_state import PhKPFMState


def _route(state: PhKPFMState) -> str:
    """Conditional edge out of the scheduler: next_type names the branch."""
    return state.next_type                      # seed | bo | ref | done


def build_graph(ops: InstrumentOps, checkpointer=None):
    """Wire the graph and compile. `ops` is bound into the two measure nodes,
    so their node signature stays (state) -> dict like every other node."""
    g = StateGraph(PhKPFMState)

    # pure nodes (no instrument)
    g.add_node("setup", setup)
    g.add_node("scheduler", scheduler)
    g.add_node("gp_select", gp_select)
    g.add_node("finalize", finalize)
    # instrument nodes (ops injected via partial)
    g.add_node("measure_well", partial(measure_well, ops=ops))
    g.add_node("measure_ref", partial(measure_ref, ops=ops))

    g.add_edge(START, "setup")
    g.add_edge("setup", "scheduler")
    g.add_conditional_edges("scheduler", _route, {
        "seed": "measure_well",     # scheduler already set next_target
        "bo":   "gp_select",        # gp_select will set next_target + pending_bo
        "ref":  "measure_ref",
        "done": "finalize",
    })
    g.add_edge("gp_select", "measure_well")      # bo: pick -> measure
    g.add_edge("measure_well", "scheduler")      # loop back
    g.add_edge("measure_ref", "scheduler")       # loop back
    g.add_edge("finalize", END)

    return g.compile(checkpointer=checkpointer)
