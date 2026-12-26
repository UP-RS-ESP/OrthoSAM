from pathlib import Path

from OrthoSAM.checkpoints import CHECKPOINTS, ensure_checkpoint
from OrthoSAM.update_config import update_config_paths


def main():
    meta_dir = Path(__file__).resolve().parent / "MetaSAM"
    for model_type in CHECKPOINTS:
        ensure_checkpoint(model_type, meta_dir)
    update_config_paths()
    print("OrthoSAM setup complete")
