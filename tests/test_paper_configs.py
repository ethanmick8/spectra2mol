"""The experiment presets reproduce the configurations of the runs reported in the paper.

tests/fixtures/paper_commands.tsv holds the command line of every training / test job of the paper as our run
queue submitted it. For each job, composing `+experiment=<arm> +stage=<stage> [+variant=...]` must resolve to the
same configuration as that command line, key by key (run names, ids and the W&B project excepted).
"""
import os
import shlex

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import matformer.main  # noqa: F401  registers the schema and the resolvers
from matformer.paper import registry

CONF = os.path.join(os.path.dirname(matformer.main.__file__), "conf")
FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "paper_commands.tsv")
IGNORED = {"run_name", "run_id", "seed", "project_name", "analysis_level", "gpu_fraction", "resume_id", "mode"}
DROP = ("analysis_level", "project_name", "run_name", "gpu_fraction", "run_id", "seed", "++resume_id")
# formula arms: the paper's IBM-MD jobs read a data cache built at formula length 12 although their command line
# says 16 (the cache key did not include the length); the presets state the length the models were trained with
KNOWN = {("data", "max_formula_len"): (16, 12)}


def _jobs():
    for line in open(FIXTURE):
        if line.startswith("#") or not line.strip():
            continue
        jid, cmd = line.rstrip("\n").split("\t")
        kind, arm, _ = jid.split(":")
        if arm in ("fu_losn", "fu_additive"):  # queued, never run, not reported
            continue
        yield jid, cmd


def _presets(jid):
    kind, arm, _ = jid.split(":")
    stage = {"pre": "pretrain", "ibm": "ibm_test", "scratch": "scratch"}.get(kind, "finetune")
    exp = "full" if arm == "full_theiraug" else arm
    out = [f"+experiment={exp}", f"+stage={stage}"]
    if kind.startswith("nist_"):
        out.append(f"+variant={kind[5:]}")
    if kind == "pre" and arm == "full_theiraug":
        out.append("+variant=theiraug_pretrain")
    return out


def _flat(d, prefix=()):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _flat(v, prefix + (k,))
        else:
            yield prefix + (k,), v


@pytest.fixture(scope="module")
def hydra_conf():
    os.environ.setdefault("MATFORMER_ROOT", "/app")
    with initialize_config_dir(CONF, version_base=None):
        yield


@pytest.mark.parametrize("jid,cmd", list(_jobs()))
def test_preset_matches_paper_command(hydra_conf, jid, cmd):
    legacy = [t for t in shlex.split(cmd)[3:] if not t.startswith(DROP)]
    a = compose("config", overrides=legacy)
    b = compose("config", overrides=_presets(jid))
    assert a.mode == b.mode
    fa = {k: v for k, v in _flat(OmegaConf.to_container(a, resolve=True)) if k[0] not in IGNORED}
    fb = {k: v for k, v in _flat(OmegaConf.to_container(b, resolve=True)) if k[0] not in IGNORED}
    diffs = []
    for k in set(fa) | set(fb):
        va, vb = fa.get(k), fb.get(k)
        if va != vb and KNOWN.get(k) != (va, vb):
            diffs.append(f"{'.'.join(map(str, k))}: {va!r} -> {vb!r}")
    assert not diffs, f"{jid}: " + "; ".join(sorted(diffs))


def test_every_arm_has_a_preset():
    for name, arm in registry.ARMS.items():
        assert os.path.exists(os.path.join(CONF, "experiment", f"{arm.experiment}.yaml")), name
        for v in [*arm.finetunes, arm.pretrain_variant]:
            if v:
                assert os.path.exists(os.path.join(CONF, "variant", f"{v}.yaml")), (name, v)
    for stage in ("pretrain", "ibm_test", "finetune", "nist_test", "scratch"):
        assert os.path.exists(os.path.join(CONF, "stage", f"{stage}.yaml"))


SCREENS = os.path.join(os.path.dirname(__file__), "fixtures", "screen_commands.tsv")


def _screens():
    for line in open(SCREENS):
        if not line.startswith("#") and line.strip():
            name, presets, cmd = line.rstrip("\n").split("\t")
            yield name, presets.split(), cmd


@pytest.mark.parametrize("name,presets,cmd", list(_screens()))
def test_screen_preset_matches_command(hydra_conf, name, presets, cmd):
    legacy = [t for t in shlex.split(cmd)[3:] if not t.startswith(DROP)]
    a = compose("config", overrides=legacy)
    b = compose("config", overrides=presets)
    assert a.mode == b.mode
    fa = {k: v for k, v in _flat(OmegaConf.to_container(a, resolve=True)) if k[0] not in IGNORED}
    fb = {k: v for k, v in _flat(OmegaConf.to_container(b, resolve=True)) if k[0] not in IGNORED}
    diffs = [f"{'.'.join(map(str, k))}: {fa.get(k)!r} -> {fb.get(k)!r}" for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)]
    assert not diffs, f"{name}: " + "; ".join(sorted(diffs))


def test_screen_arms_use_the_tested_presets():
    """Each screen arm of the registry renders exactly one of the tested preset combinations."""
    from matformer.paper.runner import render
    tested = {" ".join(p) for _, p, _ in _screens()}
    graph = registry.jobs(screens=True, baselines=False)
    for jid, spec in graph.items():
        if registry.ARMS[spec["arm"]].screen and spec["stage"] in ("scratch", "pretrain"):
            cmd = render(jid, spec, {}, "ray", "/ck", [])
            presets = " ".join(t.strip("'") for t in cmd.split() if t.strip("'").startswith(("+experiment", "+stage", "+variant")))
            assert presets in tested, (jid, presets)
