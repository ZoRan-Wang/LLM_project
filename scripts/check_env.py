import importlib
import torch

REQUIRED = [
    "transformers",
    "datasets",
    "accelerate",
    "peft",
    "trl",
    "bitsandbytes",
    "fastapi",
    "qdrant_client",
    "sentence_transformers",
    "mlflow",
    "evaluate",
]

missing = [m for m in REQUIRED if importlib.util.find_spec(m) is None]
print(f"python_ok=True")
print(f"torch_version={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"gpu_name={torch.cuda.get_device_name(0)}")
    print(f"gpu_capability={torch.cuda.get_device_capability(0)}")
print(f"missing_packages={missing}")
