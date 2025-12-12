import torch
import torchvision
import transformers

print("PyTorch version:", torch.__version__)
print("Torchvision version:", torchvision.__version__)
print("Transformers version:", transformers.__version__)

print("CUDA available:", torch.cuda.is_available())
print("MPS available:", getattr(torch.backends.mps, "is_available", lambda: False)())
print("Device count:", torch.cuda.device_count())
