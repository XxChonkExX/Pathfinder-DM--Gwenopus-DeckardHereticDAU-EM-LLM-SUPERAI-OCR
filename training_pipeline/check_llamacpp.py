import llama_cpp
print(f"Version: {llama_cpp.__version__}")
from llama_cpp import Llama
print("Basic import works")

# Check GPU support by trying to load the model on GPU
import os
print(f"GGML_VULKAN: {os.environ.get('GGML_VULKAN', 'not set')}")
print(f"GGML_CUDA: {os.environ.get('GGML_CUDA', 'not set')}")
print(f"GGML_HIP: {os.environ.get('GGML_HIP', 'not set')}")
print(f"GGML_SYCL: {os.environ.get('GGML_SYCL', 'not set')}")

# Check if compiled with GPU support
import ctypes
llama_cpp_path = os.path.dirname(llama_cpp.__file__)
dll_path = os.path.join(llama_cpp_path, "llama.dll")
if os.path.exists(dll_path):
    print(f"llama.dll found: {os.path.getsize(dll_path) / 1e6:.1f} MB")

# Check CUDA backend
try:
    from llama_cpp.llama_cpp import (
        GGML_TYPE_CODES,
        GGML_TYPE_F16,
        GGML_TYPE_Q4_0,
    )
    print("Backend types available")
except:
    print("Backend types not available")
