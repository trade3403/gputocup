# D1 heterogeneous hardware research

Separate branch; never replace production CPU Worker. Private lab alone executes physical jobs. Preserve SSE2 x64 baseline and installed drivers.

D1.1/D1.2 initial package: dynamic system OpenCL 1.2 loader, real GPU FP32 GEMM/GEMV/3x3 convolution/attention/copy, identical scalar CPU reference, three timed trials after warmup and per-trial correctness; synchronized launch latency, logical read+write copy rate, blocking transfers, explicit allocated bytes (NOT actual VRAM peak). CUDA driver API enumerates, measures free VRAM and runs FP32 PTX smoke with three timed launches. Vulkan enumerates physical devices and compute queues only; DirectML and cuBLAS checks are DLL presence only. Neither is a compute acceptance. Linux PCI/sysfs inventory only initially. Report unavailable or failing paths, never count them as passed.

Next D1.1/D1.2 iterations: Vulkan actual compute and optimized llama.cpp kernels, CUDA/cuBLAS FP32 (disable TF32), DirectML device creation and operator test, optimized CPU OpenBLAS/oneDNN comparisons, sampled temperature/power and VRAM peak. Then fixed Qwen2.5-0.5B-Instruct revision 7ae557604adf67be50417f59c2c2f167def9a775 FP32 same-condition CPU/GPU/hybrid and dual-node; SD1.5/SDXL; Wan/LTX; unified scheduling. Do not mark entire D1.1/D1.2 complete on initial smoke. No upgrades or user installations.

Khronos Vulkan-Headers and OpenCL-Headers are pinned upstream Apache-2.0 header dependencies (build only). CUDA driver API uses system NVIDIA driver, no redistribution. Report explicit scalar CPU baseline separately from optimized CPU. No FP16/BF16 or TF32 comparisons mixed in.

Private workflow uses existing physical-v8-performance concurrency group; no cancel-in-progress. One main runner and SSH host-key verification. No physical addresses in public repo. Record actual commits, runs and log artifacts after execution.
