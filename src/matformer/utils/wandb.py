# utility functions for interfacing with the cloud (i.e. wandb)

import os
import wandb
import tempfile
import shutil
from omegaconf import OmegaConf

class WandbSession:
    def __init__(self, project, entity=None, root=None):
        self.api = wandb.Api()
        self.project = project
        self.entity = entity
        self.root = root
        self.tmp_dir = None

    def __enter__(self):
        # Create the temp directory only when the 'with' block starts
        self.tmp_dir = tempfile.mkdtemp(prefix="wandb_session_")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Always clean temp dir
        if self.tmp_dir and os.path.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir)
            print(f"\n--- Session terminated: {self.tmp_dir} deleted ---")
        elif self.root:
            print(f"\n--- Session terminated: Files preserved in {self.tmp_dir} ---")

    def _get_path(self, identifier):
        return f"{self.entity}/{self.project}/{identifier}" if self.entity else f"{self.project}/{identifier}"

    def get_config(self, run_id, file_name="hydra_config.yaml"):
        """Downloads and returns an OmegaConf object."""
        local_path = self.get_file(run_id, file_name)
        return OmegaConf.load(local_path)

    def get_file(self, run_id, file_name):
        """Downloads a file from a specific run."""
        target = self.root if self.root else self.tmp_dir
        run = self.api.run(self._get_path(run_id))
        file = run.file(file_name)
        file.download(root=target, replace=True)
        return os.path.join(target, file_name)

    def get_artifact(self, name, run_id, alias="best", internal_file="model.ckpt"):
        """Downloads an artifact and returns the full path to a specific file within it."""
        target = self.root if self.root else self.tmp_dir
        identifier = f'{name}-{run_id}'
        path = f"{self._get_path(identifier)}:{alias}"
        artifact = self.api.artifact(path)
        download_path = artifact.download(root=target)
        return os.path.join(download_path, internal_file)