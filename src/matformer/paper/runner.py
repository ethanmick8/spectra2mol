"""Run the jobs behind the paper's tables, on one machine or on a Ray cluster.

The job graph comes from registry.jobs(): a pretraining unlocks its IBM-MD test and NIST fine-tunes, a fine-tune
its beam-10 NIST test. A dependent job loads its parent's best checkpoint (ckpt_path=), so tests never touch the
parent's training run. State (status, run id, checkpoint of every job) is kept in a JSON file after every change:
stop the runner at any time and start it again to continue.

Backends
  local   subprocesses on this machine (`ray_address=local`, a private Ray instance); --slots jobs at a time
  ray     Ray job submission to a running cluster (`--address`, e.g. a port-forwarded dashboard), --slots jobs
          at a time with --gpu-fraction of a GPU each; code is shipped as the job's working_dir

Each finished job prints `[run record] ...: run_id=<id>` (matformer.main); the runner reads the run id from the
job's output and finds the checkpoint at <paths.checkpoints>/<run id>/best-model.ckpt.
"""
from __future__ import annotations

import copy
import json
import os
import re
import shlex
import subprocess
import sys
import time

from .registry import jobs as build_jobs

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RECORD = re.compile(r"\[run record\] .*?: run_id=(\w+)")
DONE, FAILED, RUNNING, PENDING, SKIPPED = "done", "failed", "running", "pending", "skipped"


def job_name(jid: str) -> str:
    return "paper_" + re.sub(r"[^A-Za-z0-9]+", "_", jid).strip("_")


def render(jid: str, spec: dict, state: dict, backend: str, checkpoints: str, extra: list[str]) -> str:
    """Shell command of a job (dependencies already finished)."""
    if "cmd" in spec:
        return spec["cmd"]
    variants = spec["variants"]
    args = [f"+experiment={spec['experiment']}", f"+stage={spec['stage']}",
            *([f"+variant={variants[0]}"] if len(variants) == 1 else
              [f"+variant=[{','.join(variants)}]"] if variants else []),
            f"seed={spec['seed']}", f"run_name={job_name(jid)}"]
    if spec.get("ckpt_from"):
        parent = state[spec["ckpt_from"]]["run_id"]
        args.append(f"ckpt_path={checkpoints}/{parent}/best-model.ckpt")
    if backend == "local":
        args.append("ray_address=local")
    py = sys.executable if backend == "local" else "python3"
    return " ".join([py, "-m", "matformer.main", *map(shlex.quote, args), *extra])


class Runner:
    def __init__(self, selection: dict, state_path: str, backend: str, slots: int, retries: int,
                 checkpoints: str, extra: list[str], address: str | None = None, gpu_fraction: float = 1.0,
                 log_dir: str | None = None, env: dict | None = None):
        self.plan = selection
        self.state_path = state_path
        self.backend, self.slots, self.retries = backend, slots, retries
        self.checkpoints, self.extra = checkpoints, extra
        self.address, self.gpu_fraction = address, gpu_fraction
        self.env = env or {}
        self.log_dir = log_dir or os.path.join(os.path.dirname(os.path.abspath(state_path)), "logs")
        self.state = json.load(open(state_path)) if os.path.exists(state_path) else {}
        for jid in self.plan:
            self.state.setdefault(jid, {"status": PENDING, "tries": 0})
        self.procs: dict[str, subprocess.Popen] = {}
        self.client = None

    # ---------------------------------------------------------------- state
    def save(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=1, sort_keys=True)
        os.replace(tmp, self.state_path)

    def emit(self, *parts):
        print(time.strftime("%m-%d %H:%M:%S"), *parts, flush=True)

    def ready(self) -> list[str]:
        return [j for j, s in self.plan.items() if self.state[j]["status"] == PENDING
                and all(self.state[d]["status"] == DONE for d in s["deps"])]

    # ---------------------------------------------------------------- backends
    def _submit(self, jid: str, cmd: str) -> str:
        if self.backend == "local":
            os.makedirs(self.log_dir, exist_ok=True)
            log = open(os.path.join(self.log_dir, f"{job_name(jid)}.log"), "a")
            env = dict(os.environ, PYTHONUNBUFFERED="1", HYDRA_FULL_ERROR="1", **self.env)
            work = os.path.join(os.path.dirname(self.log_dir), "work", job_name(jid))  # files a job writes to its cwd
            os.makedirs(work, exist_ok=True)
            env.setdefault("PYTHONPATH", os.path.join(REPO, "src"))
            self.procs[jid] = subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, cwd=work, env=env)
            return str(self.procs[jid].pid)
        from ray.job_submission import JobSubmissionClient
        self.client = self.client or JobSubmissionClient(self.address)
        runtime_env = copy.deepcopy(RUNTIME_ENV)
        runtime_env["env_vars"].update(self.env)
        baseline = "cmd" in self.plan[jid]
        return self.client.submit_job(entrypoint=cmd if not baseline else cmd.replace("python ", "python3 ", 1),
                                      runtime_env=runtime_env,
                                      entrypoint_num_gpus=self.gpu_fraction if baseline else 0,
                                      entrypoint_resources={"data_worker": 0.01},
                                      metadata={"runner": "matformer.paper", "job": jid})

    def _poll(self, jid: str) -> tuple[str | None, str]:
        """(None while running | DONE | FAILED, output text when finished)."""
        sub = self.state[jid]["submission"]
        if self.backend == "local":
            p = self.procs.get(jid)
            log = os.path.join(self.log_dir, f"{job_name(jid)}.log")
            out = open(log).read() if os.path.exists(log) else ""
            if p is None:  # the runner was restarted while the job ran: its log decides
                return (DONE if RECORD.search(out) else FAILED), out
            if p.poll() is None:
                return None, ""
            out = open(log).read()
            return (DONE if p.returncode == 0 else FAILED), out
        from ray.job_submission import JobStatus
        status = self.client.get_job_status(sub)
        if status not in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.STOPPED):
            return None, ""
        return (DONE if status == JobStatus.SUCCEEDED else FAILED), self.client.get_job_logs(sub)

    # ---------------------------------------------------------------- loop
    def run(self, poll: float = 30.0):
        if self.backend == "ray":
            from ray.job_submission import JobSubmissionClient
            self.client = JobSubmissionClient(self.address)
        while True:
            for jid in [j for j in self.plan if self.state[j]["status"] == RUNNING]:
                result, out = self._poll(jid)
                if result is None:
                    continue
                s = self.state[jid]
                rid = RECORD.findall(out)
                if result == DONE and ("cmd" in self.plan[jid] or rid):
                    s.update(status=DONE, run_id=rid[-1] if rid else None, finished=time.time())
                    self.emit("DONE", jid, s.get("run_id") or "")
                else:
                    err = next((ln.strip()[:200] for ln in reversed(out.splitlines()) if re.search(r"Error|Exception", ln)), "")
                    s["last_error"] = err
                    s["status"] = PENDING if s["tries"] < self.retries else FAILED
                    self.emit("RETRY" if s["status"] == PENDING else "FAILED", jid, err)
                self.save()
            for jid, spec in self.plan.items():  # dependants of failed jobs cannot run
                if self.state[jid]["status"] == PENDING and any(
                        self.state[d]["status"] in (FAILED, SKIPPED) for d in spec["deps"]):
                    self.state[jid]["status"] = SKIPPED
                    self.emit("SKIPPED", jid, "(dependency failed)")
                    self.save()
            if all(self.state[j]["status"] in (DONE, FAILED, SKIPPED) for j in self.plan):
                n = sum(self.state[j]["status"] == DONE for j in self.plan)
                self.emit("ALL_DONE", f"{n}/{len(self.plan)} succeeded")
                return n == len(self.plan)
            running = sum(self.state[j]["status"] == RUNNING for j in self.plan)
            for jid in self.ready()[: max(0, self.slots - running)]:
                extra = self.extra
                if self.backend == "ray" and "cmd" not in self.plan[jid]:  # the job requests its GPU share itself
                    extra = [f"gpu_fraction={self.gpu_fraction}", *extra]
                cmd = render(jid, self.plan[jid], self.state, self.backend, self.checkpoints, extra)
                sub = self._submit(jid, cmd)
                self.state[jid].update(status=RUNNING, submission=sub, tries=self.state[jid]["tries"] + 1,
                                       started=time.time(), cmd=cmd)
                self.emit("SUBMIT", jid, sub)
                self.save()
            time.sleep(poll)


RUNTIME_ENV = {  # Ray job environment: the repository's src/ is uploaded as the working directory
    "working_dir": os.path.join(REPO, "src"),
    "excludes": ["**/__pycache__", "**/*.pyc", "**/*.egg-info", "**/*.pt", "**/*.zip"],
    "env_vars": {
        "PYTHONUNBUFFERED": "1", "PYTHONPATH": ".:./src", "HYDRA_FULL_ERROR": "1",
        "WANDB_DIR": "/dev/shm", "WANDB_CACHE_DIR": "/dev/shm", "TORCH_HOME": "/dev/shm", "TMPDIR": "/dev/shm",
        "RAY_enable_infeasible_task_early_exit": "true", "TOKENIZERS_PARALLELISM": "false",
    },
}


def select(tables=None, arms=None, seeds=None, baselines=True) -> dict:
    """Jobs for the given tables (exactly the jobs their cells read) and arms (all their jobs), with their
    dependencies; everything by default."""
    from .registry import TABLES
    from .registry import ARMS
    want_screens = any(t.startswith("esi_") and "screen" in t for t in tables or []) or any(
        ARMS[a].screen for a in arms or [] if a in ARMS)
    graph = build_jobs(arms=None, seeds=seeds, baselines=baselines, screens=want_screens)
    if not (tables or arms):
        return graph
    prefixes = set()
    for t in tables or []:
        for row in TABLES[t]:
            for src in (row.ibm, row.nist):
                if src and not src.startswith("rerank"):
                    prefixes.add(src.replace("baseline_ibm:", "baseline:"))
    keep = {j for j in graph if j.rsplit(":", 1)[0] in prefixes or graph[j].get("arm") in set(arms or [])}
    stack = list(keep)
    while stack:  # add dependencies
        for d in graph[stack.pop()]["deps"]:
            if d not in keep:
                keep.add(d)
                stack.append(d)
    return {j: graph[j] for j in graph if j in keep}
