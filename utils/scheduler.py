"""Plan builder - the static schedule of step types the executor follows.

A ref is placed before the first well (optional) and after every `ref_interval`
sample wells (seeds + bo), with a closing ref. The scheduler node reads this
plan; the bo targets are resolved at runtime.
"""
from __future__ import annotations


def build_plan(
    n_seeds: int,
    n_steps: int,
    ref_interval: int = 3,
    start_with_ref: bool = True,
) -> list[str]:
    """Return the schedule as a list of "seed" / "bo" / "ref" step types."""
    plan: list[str] = []
    if start_with_ref:
        plan.append("ref")
    wells = ["seed"] * n_seeds + ["bo"] * n_steps
    since_ref = 0
    for w in wells:
        plan.append(w)
        since_ref += 1
        if since_ref == ref_interval:
            plan.append("ref")
            since_ref = 0
    if plan[-1] != "ref":
        plan.append("ref")  # closing reference
    return plan
