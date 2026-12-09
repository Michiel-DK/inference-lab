# Server starts that failed (lane 07, 8 Dec 2026)

Kept because negatives stay in. Each failed start billed GPU time while the container waited for vLLM's port; the
ledger (`ledger.jsonl`) counts it in its sessions, and the Modal billing report counts it in the metered total.

1. **fp8, 17:09–17:13 UTC, image without `VLLM_USE_FLASHINFER_SAMPLER=0`.** The bandwidth probe ran (233.3 GB/s), the
   weights loaded (10.54 GiB, 17.2 s), torch.compile finished (122.8 s), then vLLM's memory profiling JIT-built
   flashinfer's sampling kernels with the pip `nvcc`, and the build failed: `cuda_toolkit.h:41: #error "CUDA compiler and
   CUDA toolkit headers are incompatible"`. `Engine core initialization failed`. Fix: `VLLM_USE_FLASHINFER_SAMPLER=0` in
   the image (greedy decoding needs no top-k/top-p kernel). Modal restarted containers for the still-pending `/health`
   requests (two more probes, 17:20:29 and 17:20:55, both on L4s); the app was stopped at 17:20:56 and served again.
   The first cold-start poll (16:58:36) also met 401s for about 4 minutes, because the new proxy token was not yet
   allowed in the `main` environment (`modal workspace proxy-tokens allow`); that attempt has no cold-start row.
2. **bf16, 17:52–17:57 UTC, vLLM defaults (`max_num_seqs` 256).** Weights + non-torch 14.51 GiB, peak activation 5.23
   GiB, available KV 2.34 GiB before CUDA graphs; then `ValueError: No available memory for the cache blocks`. Fix,
   bf16 only: `--max-num-seqs 8` (concurrency 1 uses one sequence). Arm F (fp8) kept vLLM's defaults, so the bracket's
   control is unchanged. Containers were again restarted for pending polls; the app was stopped and served again.
3. **bf16, 18:05–18:09 UTC, `--max-num-seqs 8`.** Weights + non-torch 14.2 GiB, peak activation 5.28 GiB (unchanged:
   the activation does not come from the sequence count), CUDA graphs 0.09 GiB, the same `No available memory for the
   cache blocks`. vLLM's message suggests an explicit pool (`--kv-cache-memory=2546128896`). The lane's failure watch
   stopped the app at once. Fix for the third start: `--kv-cache-memory-bytes 2147483648` (2 GiB) beside `--max-num-seqs 8`.
