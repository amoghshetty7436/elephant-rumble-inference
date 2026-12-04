"""Print the Python version, the GPU torch sees, and every installed package with its version.
Works in environments made with uv, which have no pip of their own."""
import importlib.metadata as md
import platform
import sys

print(f"python {sys.version.split()[0]} on {platform.platform()}")
try:
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, GPU {gpu}")
except Exception as e:  # noqa: BLE001
    print(f"torch not importable: {e}")
for name, ver in sorted({(d.metadata["Name"] or "?", d.version) for d in md.distributions()}, key=lambda t: t[0].lower()):
    print(f"{name}=={ver}")
