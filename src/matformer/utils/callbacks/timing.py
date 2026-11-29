"""Wall-clock and memory profile of a run (``timing/*`` in the run summary, also printed).

  timing/data_setup_s          datamodule.setup (preprocessing / cache load)
  timing/train_step_ms         median optimiser-step time after the first ``skip_steps``
  timing/train_samples_per_s   training throughput at that median
  timing/train_epoch_s         mean training-epoch wall time (excluding validation)
  timing/val_epoch_s           mean validation wall time per epoch
  timing/test_s                total test time (beam search + metrics)
  timing/test_decode_s         of which test batches (encode + beam search); the rest is the
                               end-of-test analyses (metrics, fragments, BRICS, UMAP, export)
  timing/test_ms_per_sample    test time per test molecule
  timing/peak_gpu_mem_gb       peak allocated GPU memory over the run
"""
import statistics
import time

import torch
from pytorch_lightning.callbacks import Callback


class TimingLogger(Callback):
    def __init__(self, skip_steps: int = 20):
        super().__init__()
        self.skip_steps = skip_steps
        self._step_ms, self._train_epochs, self._val_epochs = [], [], []
        self._batch_size = None
        self._t = {}
        self._test_samples = 0
        self.summary = {}

    @staticmethod
    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def on_fit_start(self, trainer, pl_module):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        dm = getattr(trainer, "datamodule", None)
        if dm is not None and getattr(dm, "setup_seconds", None) is not None:
            self.summary["timing/data_setup_s"] = round(dm.setup_seconds, 1)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._sync()
        self._t["step"] = time.perf_counter()
        if self._batch_size is None:
            self._batch_size = len(batch[0])

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step > self.skip_steps:
            self._sync()
            self._step_ms.append((time.perf_counter() - self._t["step"]) * 1e3)

    def on_train_epoch_start(self, trainer, pl_module):
        self._t["train_epoch"] = time.perf_counter()
        self._t["val_total"] = 0.0

    def on_validation_epoch_start(self, trainer, pl_module):
        self._t["val"] = time.perf_counter()

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        dt = time.perf_counter() - self._t["val"]
        self._val_epochs.append(dt)
        self._t["val_total"] = self._t.get("val_total", 0.0) + dt

    def on_train_epoch_end(self, trainer, pl_module):
        # validation runs inside the training epoch in Lightning; subtract it
        self._train_epochs.append(time.perf_counter() - self._t["train_epoch"] - self._t.get("val_total", 0.0))

    def on_test_start(self, trainer, pl_module):
        self._sync()
        self._t["test"] = time.perf_counter()
        self._test_samples = 0

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self._test_samples += len(batch[0])

    def on_test_epoch_end(self, trainer, pl_module):
        # runs before the analysis callbacks listed after this one in the trainer config
        self._sync()
        self.summary["timing/test_decode_s"] = round(time.perf_counter() - self._t["test"], 1)

    def on_test_end(self, trainer, pl_module):
        self._sync()
        dt = time.perf_counter() - self._t["test"]
        self.summary["timing/test_s"] = round(dt, 1)
        self.summary["timing/test_samples"] = self._test_samples
        if self._test_samples:
            self.summary["timing/test_ms_per_sample"] = round(dt * 1e3 / self._test_samples, 2)
        self._publish(trainer)

    def on_fit_end(self, trainer, pl_module):
        if self._step_ms:
            med = statistics.median(self._step_ms)
            self.summary["timing/train_step_ms"] = round(med, 1)
            if self._batch_size:
                self.summary["timing/train_samples_per_s"] = round(self._batch_size / med * 1e3, 1)
            self.summary["timing/train_steps_timed"] = len(self._step_ms)
        if self._train_epochs:
            self.summary["timing/train_epoch_s"] = round(statistics.mean(self._train_epochs), 1)
            self.summary["timing/train_steps_per_epoch"] = trainer.num_training_batches
        if self._val_epochs:
            self.summary["timing/val_epoch_s"] = round(statistics.mean(self._val_epochs), 1)
        self._publish(trainer)

    def _publish(self, trainer):
        if torch.cuda.is_available():
            self.summary["timing/peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        print("[TimingLogger] " + ", ".join(f"{k.split('/')[1]}={v}" for k, v in self.summary.items()))
        experiment = getattr(trainer.logger, "experiment", None)
        if experiment is not None and hasattr(experiment, "summary"):
            for k, v in self.summary.items():
                experiment.summary[k] = v
