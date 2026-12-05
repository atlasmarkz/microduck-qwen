"""Agent side of the Habitat runs on a Colab GPU runtime (the runtime's own Python): project dependencies, the pinned
Qwen3-VL-4B snapshot and the COCO Mask R-CNN weights. The simulator side is hab_setup.sh (separate Python 3.9 env).

    python experiments/habitat/agent_setup.py      # from the repository root
"""

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
keep = {"torch", "torchvision"}                     # the runtime's CUDA builds stay
vision = [p for p in project["optional-dependencies"]["vision-torch"]
          if not p.startswith("Pillow==") and p.split("==")[0].split(">=")[0].strip() not in keep]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "Pillow>=10.1", "scikit-image", *project["dependencies"],
                *vision], check=True)
print("dependencies ready", flush=True)

from huggingface_hub import snapshot_download  # noqa: E402
from microduck_qwen.vision_torch import MODEL, MODEL_PATH, REVISION  # noqa: E402

snapshot_download(MODEL, revision=REVISION, cache_dir=MODEL_PATH.parents[2],
                  allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "chat_template.jinja"],
                  token=False)
print("qwen ready", flush=True)
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights  # noqa: E402

MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1.get_state_dict(progress=False)
print("AGENT SETUP DONE", flush=True)
