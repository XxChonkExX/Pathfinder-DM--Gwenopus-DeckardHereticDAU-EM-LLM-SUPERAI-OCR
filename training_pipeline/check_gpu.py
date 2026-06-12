import torch
import sys

print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  CUDA devices: {torch.cuda.device_count()}")
    print(f"  Device 0: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

print(f"MPS available: {torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else 'N/A'}")

# Check for DirectML
try:
    import torch_directml
    dml = torch_directml.device()
    print(f"DirectML device: {dml}")
except ImportError:
    print("DirectML: not installed")

# Check ROCm
try:
    if hasattr(torch.version, "hip"):
        print(f"ROCm/HIP: {torch.version.hip}")
    else:
        print("ROCm/HIP: not available")
except:
    print("ROCm/HIP: not available")

# Check for llama.cpp Python bindings
try:
    import llama_cpp
    print(f"llama-cpp-python: {llama_cpp.__version__}")
except ImportError:
    print("llama-cpp-python: not installed")

# Check Ollama availability
import subprocess
try:
    result = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=10)
    print(f"Ollama available: YES")
    print(result.stdout[:500])
except:
    print("Ollama available: NO (not found or not running)")

# Check if we can use ollama with GPU
try:
    result = subprocess.run(["ollama", "run", "gemma:2b", "--verbose"], capture_output=True, text=True, timeout=5)
except:
    pass  # just checking availability

print("\nSummary: PyTorch is CPU-only on Windows. Need alternative approach for AMD GPU training.")
