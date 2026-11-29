"""Registry, job graph and ledger agree: every reported cell has a job that produces it and a ledger entry that
records the run behind it."""
import os

import pytest

from matformer.paper import ledger, registry
from matformer.paper.runner import render, select


def _sources():
    for t, rows in registry.TABLES.items():
        for row in rows:
            for src in (row.ibm, row.nist):
                if src and not src.startswith("rerank"):
                    yield t, row.label, src


def test_every_cell_has_a_job():
    graph = registry.jobs(screens=True)
    prefixes = {j.rsplit(":", 1)[0] for j in graph}
    for t, label, src in _sources():
        assert src.replace("baseline_ibm:", "baseline:") in prefixes, (t, label, src)


def test_graph_dependencies_exist_and_are_acyclic():
    graph = registry.jobs(screens=True)
    for jid, spec in graph.items():
        for d in spec["deps"]:
            assert d in graph, (jid, d)
    seen, stack = set(), []

    def visit(j):
        assert j not in stack, f"cycle through {j}"
        if j in seen:
            return
        stack.append(j)
        for d in graph[j]["deps"]:
            visit(d)
        stack.pop()
        seen.add(j)

    for j in graph:
        visit(j)


def test_table_selection_is_closed_under_dependencies():
    for t in registry.TABLES:
        sel = select(tables=[t])
        for spec in sel.values():
            assert all(d in sel for d in spec["deps"]), t


def test_rendered_commands():
    graph = registry.jobs(arms=["full_cw01"], seeds=[1])
    fake = {j: {"run_id": "RID"} for j in graph}
    cmd = render("b10:full_cw01:s1", graph["b10:full_cw01:s1"], fake, "local", "/ck", [])
    assert "+experiment=full_cw01" in cmd and "+stage=nist_test" in cmd and "ckpt_path=/ck/RID/best-model.ckpt" in cmd
    assert "ray_address=local" in cmd and "seed=1" in cmd
    pre = render("pre:full_cw01:s1", graph["pre:full_cw01:s1"], fake, "ray", "/ck", ["x=1"])
    assert pre.startswith("python3 -m matformer.main") and "ckpt_path" not in pre and pre.endswith("x=1")


@pytest.mark.skipif(not os.path.exists(ledger.LEDGER), reason="no ledger")
def test_ledger_covers_every_cell():
    rows = ledger.read()
    by_prefix = {}
    for r in rows:
        if r["predictions"]:
            by_prefix.setdefault(r["job"].rsplit(":", 1)[0], set()).add(r["seed"])
    for t, label, src in _sources():
        seeds = by_prefix.get(src)
        assert seeds, (t, label, src)
        arm = src.split(":")[1]
        if arm in registry.ARMS:  # our arms: every seed of the arm
            assert seeds == {str(s) for s in registry.ARMS[arm].seeds}, (t, label, src, seeds)


@pytest.mark.skipif(not os.path.exists(ledger.LEDGER), reason="no ledger")
def test_ledger_is_current():
    """paper/ledger.csv is what `python -m matformer.paper ledger` builds from paper/provenance."""
    built = ledger.build()
    on_disk = ledger.read()
    assert len(built) == len(on_disk)
    for a, b in zip(built, on_disk):
        assert {k: str(a.get(k) if a.get(k) is not None else "") for k in ledger.FIELDS} == b
