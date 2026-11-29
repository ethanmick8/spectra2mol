"""Reproduce the paper: list, run and check the jobs behind every table.

    python -m matformer.paper list                                  # tables, arms, baselines
    python -m matformer.paper plan  --table table1_comparison       # the jobs and their commands
    python -m matformer.paper run   --table table1_comparison --seeds 1 --backend local
    python -m matformer.paper run   --arm full_cw01 --backend ray --address http://127.0.0.1:8265 --slots 4
    python -m matformer.paper status [--state paper_runs/state.json]
    python -m matformer.paper tables --ledger paper/ledger.csv --outputs <outputs>    # the paper's predictions
    python -m matformer.paper tables --state paper_runs/state.json --outputs <outputs>  # your reproduction
    python -m matformer.paper ledger                                # rebuild paper/ledger.csv (maintainers)

Selection: --table and --arm (repeatable) pick the jobs whose predictions those tables / arms need, with their
dependencies; --seeds restricts the seeds (default 1 2 3); --no-baselines drops the Alberts et al. pipelines.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import ledger as ledger_mod
from . import registry
from .runner import Runner, render, select


def _selection(a):
    sel = select(tables=a.table, arms=a.arm, seeds=a.seeds, baselines=not a.no_baselines)
    if not sel:
        raise SystemExit("nothing selected (see `python -m matformer.paper list`)")
    return sel


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m matformer.paper", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    for name in ("plan", "run"):
        q = sub.add_parser(name)
        q.add_argument("--table", action="append", choices=list(registry.TABLES))
        q.add_argument("--arm", action="append", choices=[*registry.ARMS, *{b.split(":")[0] for b in registry.BASELINES}])
        q.add_argument("--seeds", type=int, nargs="+")
        q.add_argument("--no-baselines", action="store_true")
        q.add_argument("--backend", choices=("local", "ray"), default="local")
        q.add_argument("--checkpoints", default=None,
                       help="checkpoint root the jobs write to (default: $MATFORMER_ROOT/data/outputs/checkpoints)")
        q.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                       help="Hydra overrides appended to every job, e.g. --extra trainer.precision=32")
        if name == "run":
            q.add_argument("--state", default="paper_runs/state.json")
            q.add_argument("--slots", type=int, default=1, help="jobs at a time")
            q.add_argument("--retries", type=int, default=2)
            q.add_argument("--address", default="http://127.0.0.1:8265", help="Ray dashboard (--backend ray)")
            q.add_argument("--gpu-fraction", type=float, default=1.0, help="GPU share per job (--backend ray)")
            q.add_argument("--poll", type=float, default=30.0)
            q.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                           help="environment variable for every job, e.g. --env WANDB_MODE=offline")
    st = sub.add_parser("status")
    st.add_argument("--state", default="paper_runs/state.json")
    tb = sub.add_parser("tables")
    tb.add_argument("--table", action="append", choices=list(registry.TABLES))
    src = tb.add_mutually_exclusive_group()
    src.add_argument("--ledger", default=ledger_mod.LEDGER)
    src.add_argument("--state")
    tb.add_argument("--outputs", required=True, help="outputs root holding predictions/, redecode_b10/, mma/, alberts/")
    tb.add_argument("--nist-only", action="store_true", help="skip the (slow) IBM-MD columns")
    tb.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    tb.add_argument("--json", help="also write the recomputed cells here")
    sub.add_parser("ledger")
    a = p.parse_args(argv)

    root = os.environ.get("MATFORMER_ROOT", "/app")
    if a.cmd == "list":
        print("Tables:")
        for t, rows in registry.TABLES.items():
            print(f"  {t:24s} {len(rows)} rows; arms: {', '.join(sorted(registry.table_arms(t)))}")
        print("Arms (conf/experiment/<experiment>.yaml):")
        for n, arm in registry.ARMS.items():
            print(f"  {n:18s} {arm.title}" + (f"  [fine-tunes: {', '.join(v or 'standard' for v in arm.finetunes)}]"
                                              if arm.finetunes != ('',) else ""))
        print("Baselines:")
        for n, b in registry.BASELINES.items():
            print(f"  {n:26s} {b['cmd']}")
    elif a.cmd == "plan":
        sel = _selection(a)
        ck = a.checkpoints or f"{root}/data/outputs/checkpoints"
        fake = {j: {"run_id": f"<{j}>"} for j in sel}
        for jid, spec in sel.items():
            deps = f"  (after {', '.join(spec['deps'])})" if spec["deps"] else ""
            print(f"{jid}{deps}\n    {render(jid, spec, fake, a.backend, ck, a.extra)}")
        print(f"\n{len(sel)} jobs")
    elif a.cmd == "run":
        sel = _selection(a)
        os.makedirs(os.path.dirname(os.path.abspath(a.state)), exist_ok=True)
        ck = a.checkpoints or f"{root}/data/outputs/checkpoints"
        env = dict(e.split("=", 1) for e in a.env)
        ok = Runner(sel, a.state, a.backend, a.slots, a.retries, ck, a.extra, a.address, a.gpu_fraction,
                    env=env).run(a.poll)
        sys.exit(0 if ok else 1)
    elif a.cmd == "status":
        state = json.load(open(a.state))
        for jid, s in sorted(state.items()):
            print(f"{jid:34s} {s['status']:8s} {s.get('run_id') or '':10s} {s.get('last_error', '')[:80]}")
    elif a.cmd == "tables":
        from .tables import build, report, sources_from_ledger, sources_from_state
        sources = (sources_from_state(json.load(open(a.state)), a.outputs) if a.state
                   else sources_from_ledger(ledger_mod.read(a.ledger), a.outputs))
        result = build(sources, a.table, a.nist_only, a.workers,
                       cache_dir=os.path.join(os.path.expanduser("~"), ".cache", "matformer", "scores"))
        text, bad = report(result)
        print(text)
        if a.json:
            json.dump(result, open(a.json, "w"), indent=1)
    elif a.cmd == "ledger":
        rows = ledger_mod.build()
        ledger_mod.write(rows)
        print(f"wrote {ledger_mod.LEDGER} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
