import os
import urllib.request
from pathlib import Path

BASE_URL = "https://dl.fbaipublicfiles.com/segment_anything/"
CHECKPOINTS = {
    "vit_h": "sam_vit_h_4b8939.pth",
    "vit_l": "sam_vit_l_0b3195.pth",
    "vit_b": "sam_vit_b_01ec64.pth",
}


def ensure_checkpoint(model_type, checkpoint_dir):
    """Return the checkpoint path, downloading the file first if it is missing."""
    key = model_type.lower()
    if key not in CHECKPOINTS:
        raise ValueError(f"Unknown MODEL_TYPE '{model_type}'. Use one of {list(CHECKPOINTS)}.")
    target = Path(checkpoint_dir) / CHECKPOINTS[key]
    if target.exists():
        return str(target)

    target.parent.mkdir(parents=True, exist_ok=True)
    url = BASE_URL + target.name
    # Download to a temporary file so an interrupted download is never used
    partial = target.with_name(f"{target.name}.{os.getpid()}.part")
    print(f"Downloading {url} -> {target}")
    try:
        urllib.request.urlretrieve(url, partial)
        os.replace(partial, target)
    except OSError as err:
        raise RuntimeError(
            f"Could not download {url}. Download it manually and save it as {target}"
        ) from err
    finally:
        if partial.exists():
            partial.unlink()
    return str(target)
