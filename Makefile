# Common commands (see README.md and paper/README.md). Set MATFORMER_ROOT to the data root first.
PY ?= uv run python
DEMO ?= /tmp/mf_demo

.PHONY: install test test-all demo data plan tables ledger lint

install:            ## environment from uv.lock (with test tools)
	uv sync --extra dev

test:               ## unit tests, CPU, ~2 min
	$(PY) -m pytest -m "not slow"

test-all:           ## + end-to-end pipeline on synthetic data, CPU, ~4 min
	$(PY) -m pytest

demo:               ## every stage of the pipeline on synthetic data (CPU, no account needed)
	$(PY) -m matformer.demo --root $(DEMO)
	MATFORMER_ROOT=$(DEMO) WANDB_MODE=offline $(PY) -m matformer.paper run --arm full_cw01 --seeds 1 \
	    --no-baselines --state $(DEMO)/state.json --extra $$($(PY) -m matformer.demo --overrides)

data:               ## NIST (WebBook) + IBM-MD (Zenodo) + split manifests under $MATFORMER_ROOT
	$(PY) -m matformer.scripts.data.prepare

plan:               ## jobs of a table: make plan TABLE=table1_comparison
	$(PY) -m matformer.paper plan --table $(TABLE)

reproduce-%:        ## run the jobs of a table on this machine: make reproduce-table1_comparison
	$(PY) -m matformer.paper run --table $* --backend local

tables:             ## recompute the tables from the released predictions: make tables OUTPUTS=<archive>/outputs
	$(PY) -m matformer.paper tables --outputs $(OUTPUTS)

ledger:             ## rebuild paper/ledger.csv from paper/provenance
	$(PY) -m matformer.paper ledger

lint:
	uv run ruff check src tests
