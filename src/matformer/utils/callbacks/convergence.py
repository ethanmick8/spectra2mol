"""Record how each training run ended, so "trained to convergence" is checkable per run.

Logged to the run summary (W&B) at the end of fit and printed:
  convergence/stop_reason        early_stopping | max_epochs | other
  convergence/best_epoch         epoch of the best monitored value (the evaluated checkpoint)
  convergence/best_value         best monitored value (checkpoint metric on val)
  convergence/best_loss_epoch    epoch of the lowest val loss (loss_monitor), when it differs from monitor
  convergence/best_loss          lowest val loss
  convergence/epochs_trained     epochs completed
  convergence/global_steps       optimiser steps
  convergence/final_lr           LR of the first param group at the end
  convergence/lr_reductions      epochs whose LR ended lower than the previous (plateau halvings)
"""
import time

from pytorch_lightning.callbacks import Callback, EarlyStopping


class ConvergenceLogger(Callback):
    def __init__(self, monitor: str = "val/gen_loss", mode: str = "min", loss_monitor: str | None = None):
        super().__init__()
        self.monitor = monitor
        self.sign = 1.0 if mode == "min" else -1.0  # compare sign * value, lower is better
        self.best_value = float("inf") * self.sign
        self.best_epoch = -1
        self.loss_monitor = loss_monitor if loss_monitor != monitor else None
        self.best_loss = float("inf")
        self.best_loss_epoch = -1
        self._lr_reductions = 0
        self._last_lr = None
        self._t0 = None

    _STATE = ("best_value", "best_epoch", "best_loss", "best_loss_epoch", "_lr_reductions", "_last_lr")

    def state_dict(self):  # saved in checkpoints, so a resumed fit keeps the record of the epochs before it
        return {k: getattr(self, k) for k in self._STATE}

    def load_state_dict(self, state_dict):
        for k in self._STATE:
            if k in state_dict:
                setattr(self, k, state_dict[k])

    def on_fit_start(self, trainer, pl_module):
        self._t0 = time.time()

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        value = trainer.callback_metrics.get(self.monitor)
        if value is not None and self.sign * float(value) < self.sign * self.best_value:
            self.best_value = float(value)
            self.best_epoch = trainer.current_epoch
        loss = trainer.callback_metrics.get(self.loss_monitor) if self.loss_monitor else None
        if loss is not None and float(loss) < self.best_loss:
            self.best_loss = float(loss)
            self.best_loss_epoch = trainer.current_epoch

    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.optimizers:
            return
        lr = trainer.optimizers[0].param_groups[0]["lr"]
        if self._last_lr is not None and lr < self._last_lr * 0.999:  # warm-up only increases
            self._lr_reductions += 1
        self._last_lr = lr

    def on_fit_end(self, trainer, pl_module):
        stopped_early = any(isinstance(cb, EarlyStopping) and cb.stopped_epoch > 0
                            for cb in trainer.callbacks)
        if stopped_early:
            reason = "early_stopping"
        elif trainer.max_epochs is not None and trainer.current_epoch >= trainer.max_epochs:
            reason = "max_epochs"
        else:
            reason = "other"
        summary = {
            "convergence/stop_reason": reason,
            "convergence/best_epoch": self.best_epoch,
            "convergence/best_value": self.best_value,
            "convergence/epochs_trained": trainer.current_epoch,
            "convergence/global_steps": trainer.global_step,
            "convergence/final_lr": self._last_lr,
            "convergence/lr_reductions": self._lr_reductions,
            "convergence/fit_minutes": (time.time() - self._t0) / 60 if self._t0 else None,
        }
        if self.loss_monitor:
            summary["convergence/best_loss_epoch"] = self.best_loss_epoch
            summary["convergence/best_loss"] = self.best_loss
        print("[ConvergenceLogger] " + ", ".join(f"{k.split('/')[1]}={v}" for k, v in summary.items()))
        if reason == "max_epochs":
            print("[ConvergenceLogger] WARNING: hit the max_epochs cap before early stopping; "
                  "the run may not have converged.")
        experiment = getattr(trainer.logger, "experiment", None)
        if experiment is not None and hasattr(experiment, "summary"):
            for k, v in summary.items():
                experiment.summary[k] = v
