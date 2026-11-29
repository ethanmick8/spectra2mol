"""End to end on a CPU: synthetic data -> IBM-MD pretraining -> IBM-MD test, NIST fine-tune -> beam-10 NIST test,
through the paper runner with the local backend (private Ray instance, W&B offline), then table building from the
runner state. Minutes on a laptop; marked slow (`pytest -m "not slow"` skips it)."""
import json
import os
import subprocess
import sys

import pytest

from matformer.demo import OVERRIDES

pytestmark = pytest.mark.slow


def test_full_chain(tmp_path):
    root = str(tmp_path)
    env = dict(os.environ, MATFORMER_ROOT=root, WANDB_MODE="offline", WANDB_DIR=root, CUDA_VISIBLE_DEVICES="")
    py = [sys.executable, "-m"]
    subprocess.run([*py, "matformer.demo", "--root", root], check=True, env=env)
    state = os.path.join(root, "state.json")
    r = subprocess.run([*py, "matformer.paper", "run", "--arm", "full_cw01", "--seeds", "1", "--no-baselines",
                        "--state", state, "--slots", "2", "--poll", "2", "--retries", "0", "--extra", *OVERRIDES],
                       env=env, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    st = json.load(open(state))
    assert {j: s["status"] for j, s in st.items()} == {
        "pre:full_cw01:s1": "done", "ibm:full_cw01:s1": "done", "ft:full_cw01:s1": "done", "b10:full_cw01:s1": "done"}
    out = os.path.join(root, "data", "outputs")
    ft_log = open(os.path.join(root, "logs", "paper_ft_full_cw01_s1.log")).read()
    assert f"checkpoints/{st['pre:full_cw01:s1']['run_id']}/best-model.ckpt" in ft_log  # fine-tune loaded the pretrain
    b10 = os.path.join(out, "predictions_b10", st["b10:full_cw01:s1"]["run_id"], "test_predictions.parquet")
    assert os.path.exists(b10)
    r = subprocess.run([*py, "matformer.paper", "tables", "--state", state, "--outputs", out,
                        "--table", "table2_components", "--workers", "1"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "Full model (lambda = 0.1)" in r.stdout, r.stderr[-2000:]
