# Running on a Kubernetes Ray cluster

The paper's runs were made on a KubeRay cluster (`ray/cluster.yaml`: one head, A100 worker groups) with the data
on a shared volume (`manifests/pvc.yaml`, mounted at `/app/data`) and the image built from the repository's
`Dockerfile` (dependencies pinned in `requirements.txt`). The same code also runs on one machine without a
cluster (`--backend local`); see the top-level README.

1. **Volume and data.** Create the claim (`kubectl apply -f manifests/pvc.yaml`), then build the data root on it from
   a pod that mounts it: `MATFORMER_ROOT=/app python -m matformer.scripts.data.prepare` (NIST from the WebBook,
   IBM-MD from Zenodo, split manifests from `splits/`).
2. **Cluster.** `kubectl apply -f ray/cluster.yaml`. The worker that holds the dataset actors carries the custom
   Ray resource `data_worker` (set in `rayStartParams`); jobs pin to it. The `env` entries name Kubernetes
   secrets of our cluster (W&B key and others); only `WANDB_API_KEY` is used by the code, and only for online
   logging.
3. **Dashboard.** `kubectl port-forward svc/raycluster-miz-chem-head-svc 8265:8265`.
4. **Jobs.** From a checkout of this repository (the `src/` folder is uploaded as each job's working directory):

   ```bash
   python -m matformer.paper run --table table1_comparison --backend ray \
       --address http://127.0.0.1:8265 --slots 4 --gpu-fraction 0.25
   ```

   Each job requests `--gpu-fraction` of a GPU, so `--slots 4 --gpu-fraction 0.25` runs four jobs on one A100,
   which is how the paper's runs were scheduled. State is kept in `paper_runs/state.json`; the runner can be
   stopped and restarted. Checkpoints go to `/app/data/outputs/checkpoints/<run id>/`, predictions to
   `/app/data/outputs/predictions*/<run id>/`.

The queue and submission scripts we used during the project (`queue_revision.py`, `submit_screen.py`, ...) are
replaced by the runner; their job definitions are the presets in `src/matformer/conf/experiment/`, and
`tests/fixtures/*_commands.tsv` holds the original command lines, which the presets are tested against.
