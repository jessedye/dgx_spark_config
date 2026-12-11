# Qwen4-35B-A3B Inference Engine Optimization on DGX Spark (GB10, SM 12.1)

Empirical comparison of six Qwen4-35B-A3B serving configurations on NVIDIA GB10 Grace Blackwell (`sm_121`, 121 GiB unified LPDDR5X, DGX OS 7.6, Kernel `7.0.0-1025-nvidia`, Driver `580.178.04`, CUDA `13.0`), measured 2026-12-10/11 against Swift 1.5 Qwen3.8-Flash-Next 1M.

## Engine & Quantization Summary (GB10 SM 12.1)

| Engine & Quantization | Cold Load | RAM Used / Free | `short-c1` Decode | `short-c3` Agg | `think-c1` Decode | 128k Prefill | **1M (`1,030,285` tok) Retrieval** | LCB Hard-12 (24 runs) | Tier-2 Hard SWE (20 tests, `pi`/`codex`/`claude`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Basalt v0.7.3 `MXFP8` + DFlash2 (`3×1M` NVFP4 KV)** | **22.1s** | 99G / 22G | **102.4 t/s** | **144.0 t/s** | **99.9 t/s** | **25.8s (5,305 t/s)** | **450.5s (2,294 t/s) PASS** | **8/24 (5/12 pass@2)** | **20/20, 20/20, 20/20** (114s / 130s / 259s) |
| Basalt v0.7.3 `NVFP4` + DFlash2 (`3×1M` NVFP4 KV) | **14.1s** | **67G / 53G** | **134.4 t/s** | **207.4 t/s** | **118.6 t/s** | **19.8s (6,928 t/s)** | **276.2s (3,753 t/s) PASS** | 8/24 (4/12 pass@2) | 20/20 (164s), **19/20**, **12/20 timeout** |
| `vllm/vllm-openai:nightly` FP8 + MTP3 (`2.33×1M` NVFP4 KV) | 214s | 97G / 23G | 51.5 t/s | 90.8 t/s | 47.9 t/s | 44.5s (3,063 t/s) | **418.7s (2,472 t/s) PASS** | 7/24 (4/12 pass@2) | — |
| `lmsysorg/sglang:qwen4` FP8 + DFlash2 (`2.26M` FP8 KV) | 219s | 99G / 22G | 58.6 t/s | 104.5 t/s | 51.8 t/s | 45.0s (3,033 t/s) | **FAIL (HTTP 500 OOM)** | — | — |
| `llama.cpp` SM121a GGUF `UD-Q4_K_XL` + MTP (`1×1M` Q8 KV) | 25s | **58G / 62G** | 83.7 t/s | 148.8 t/s | 83.2 t/s | 81.0s (1,646 t/s) | 1,365s (756 t/s) PASS | 6/24 (5/12 pass@2) | — |
| *Reference:* Qwen3.8-Flash-Next Swift 1M (vLLM UltraFast) | ~180s | 110G / 11G | 61.2 t/s | 107.4 t/s | 42.9 t/s | 68.1s (1,976 t/s) | ~883s (~1,184 t/s) PASS | **15/24 (9/12 pass@2)** | **20/20, 20/20, 20/20** (319s / 600s / 269s) |

## Key GB10 Optimization Takeaways

1. **Native Blackwell kernels (`Basalt v0.7.3`) double vLLM/SGLang decode speed** on GB10's 273 GB/s unified memory ceiling (`102.4` vs `51.5` tok/s at 8-bit precision) and load in 22s instead of 214s.
2. **Choose `MXFP8` over `NVFP4` for coding agents on 128 GB GB10:** `MXFP8` (`KLD 0.0390`, `2.66%` RMS vs BF16) keeps 100% accuracy on multi-file SWE with unseen holdouts and actually runs *faster* wall-clock on hard agent loops than `NVFP4` (`KLD 0.0711`), which wasted tokens thrashing and dropped unseen tests.
3. **vLLM nightly CUDA 13.2 compatibility on R580:** Setting `VLLM_ENABLE_CUDA_COMPATIBILITY=1` plus `--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 --disable-flashinfer-autotune` runs `unsloth/Qwen4-35B-A3B-FP8` with working vision (`0.35s`) and verified 1M retrieval (`418.7s`) on Driver `580.178.04`.
4. **SGLang `qwen4` caveats on GB10:** `--kv-cache-dtype nvfp4` crashes during Triton `_compact_kv` warmup (`KeyError: 'float4_e2m1fn_x2'`), and FP8 KV + DFlash2 (`bf16` draft KV) OOMs during 1M prefill.
5. **Recommended launch (`Basalt v0.7.3` MXFP8, 3×1M context, vision):**
   ```bash
   ~/basalt-v0.7.3/bin/basalt serve Qwen4-35B-A3B-MXFP8.basalt \
     --alias qwen4-35b-a3b --max-running 3 --max-context 1048576 \
     --kv nvfp4 --vision dynamic --reasoning-effort high --answer-room auto --stall-seconds 600
   ```

Full evaluation, harness telemetry, and systemd units live in [`jessedye/dgx-spark-setup`](https://github.com/jessedye/dgx-spark-setup/blob/main/docs/qwen4-35b-a3b-evaluation-20261211.md).
