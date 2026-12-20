# DNL Method — 4-Slot Unified Streaming Scheduler

## 1. Core Idea

Instead of loading a whole checkpoint into RAM or relying on OS swap, DNL manages storage -> RAM -> compute explicitly using:

1. **Header-only Safetensors Indexing**: Parses the 8-byte little-endian uint64 header length and JSON metadata of all shards without mapping tensor weights into RAM.
2. **Adaptive Layer Pinning (`--min-liberi 1800`)**: Reads `MemAvailable` from `/proc/meminfo` and pins as many fixed transformer layers in RAM as fit safely while leaving at least **1,800 MB** free for Android.
3. **4 Unified Memory Slots (`64 MB` INT4 / `96 MB` INT8 / `224 MB` BF16)**:
   - At most 4 concurrent slot buffers exist at any time.
   - Multi-threaded C `pread` I/O (`--io 4` for BF16, `--io 12` + `--exp-overlap` on INT8/INT4) overlaps storage reads for upcoming layers/experts with 5-thread ARM64 NEON / SDOT compute on the 5 fast cores of Snapdragon 8 Gen 2 (`1× Cortex-X3 + 2× A715 + 2× A710`).
   - `POSIX_FADV_DONTNEED` prevents Android page-cache bloat on BF16; on quantized runs (`--exp-no-fadvise`), the `1,800 MB` RAM guard enforces headroom while avoiding redundant page-cache invalidation overhead.
4. **Batch Prefill**: Processes prompt tokens together per layer so each unpinned layer and active expert block is read once per chunk instead of once per prompt token (cutting 33-token Qwen4 BF16 prefill from `78.37 s` to `12.74 s`, INT8 prefill down to `~8.7–11.0 s`, and INT4 Vision prefill to `11.90 s`).
5. **Pinned or 4-Stripe `lm_head` Streaming**: Either pins `lm_head` in RAM when `MemAvailable` permits (`--exp-lm-pin`: `~509 MB` INT8, `~286 MB` INT4), or streams it in double-buffered 4-stripe parallel `pread` slices across slots (`2.65 GB/s` measured on UFS 4.0).

## 2. Qwen4-35B-A3B Specific Components (`motore_qwen4.py` v5.0)

Verified directly against `Qwen/Qwen4-35B-A3B` (`113.65 GB`, 33 shards, 1,466 tensors, pure BF16):

- **Hyper-Connections (`hc=4`)**: Symmetric 4-stream tile initialization (`4 × 2048 = 8192`), `RMSNorm` with `offset=1.0`, scale `1.0 / self.hc`.
- **Hybrid Attention**:
  - 30 **Gated DeltaNet** layers (`linear_attn`) with `output_gate_type = "sigmoid"` and C NEON kernels + `causal_conv_silu`.
  - 10 **Full Attention** layers (`[3, 7, 11, ..., 39]`) with interleaved `q_proj` + `sigmoid(gate)`, `q_norm`/`k_norm`, and partial interleaved **3D mRoPE** (`[11, 11, 10]`, `partial_rotary_factor = 0.25`, `rope_theta = 10,000,000`).
- **MoE Routing**: Reads `norm_topk_prob` (`True`) and `routed_scaling_factor` (`1.0`) directly from `config.json`; executes `8` routed experts + shared expert via C NEON/SDOT MoE kernels (`bf16_moe_*`, `i8_moe_*`, `q4_moe_*`).
- **On-Disk PLE (Per-Layer N-Gram Embedding, 41 GB BF16 / 20.5 GB INT8 / ~11.8 GB INT4)**:
  - Never loads the gigabyte table into RAM; performs direct `pread` row lookups (~4–8 KB/token across 128 shards).
- **Vision & Video**: Full 27-block BF16 vision encoder (`dim=1152`, `gelu_tanh`, bilinear `pos_embed`, axial RoPE, `merger` with `gelu_exact`). In `dnl_studio.py` v6.2, images and video frames are decoded browser-side via Canvas to avoid extra native dependencies in Termux.

## 3. Separate INT8 Format (`dnl_q8_per_row_v1`)

Implemented in `scripts/quantizza_qwen4_int8.py` (`105.84 GB -> 54.41 GB`, 1.95×):

- Symmetric per-row INT8 for 2D weights `[R, C]` -> `<name>.q8` (`I8`, `[R, C]`) + `<name>.scale` (`F32`, `[R]`).
- Symmetric per-(expert, row) INT8 for 3D expert tensors `[E, R, C]` -> `<name>.q8` (`I8`, `[E, R, C]`) + `<name>.scale` (`F32`, `[E, R]`).
- Kept exact (original dtype): norms, biases, `A_log`, `dt_bias`, `conv1d`, router gates, small Hyper-Connections tensors, `I64` PLE indices, tensors `< 65,536` elements, and the `0.89 GB` Vision encoder.

## 4. Separate INT4 Format (`dnl_q4_g32_v1`)

Implemented in `scripts/quantizza_qwen4_int4.py` (`105.84 GB -> 30.87 GB`, 3.43× measured) and `scripts/motore_qwen4.py` v5.0:

- Symmetric **group-32** INT4 (`q in [-7..+7]` biased by `+8` into `[1..15]`) with one `BF16` (`U16`) scale per 32 weights (`<name>.q4` `U8` of trailing dim `C // 2`, `<name>.q4scale` `U16` of trailing dim `C // 32`).
- **Split-half byte packing** within each group of 32 weights (`low nibble = elems[0..15]`, `high nibble = elems[16..31]`), allowing branchless NEON/SDOT unpacking via `vandq_u8(pb, 0x0F)` and `vshrq_n_u8(pb, 4)` directly fed to `vdotq_s32` against `quant_f32_g32` group-32 INT8 activations.
- Supports per-tensor mixed precision (`--ple-int8`, `--lm-head-int8`, `--skip-ple`, `--keep-embed`) and atomic resumable shard conversion with a 5 GB free-disk guard.

## 6. Hot-Expert Reservoir & Overlap Hit/Miss (`motore_qwen4.py v5.1`)

While the circular 4-slot buffer bounds peak RAM of sequential layers, active MoE decode still re-reads ~400 MB of experts per token (`io_exp = 227 ms`) even when 2.4-3.8 GB of RAM remain free. `ExpertReservoir` adds an adaptive LFU+Clock pool of persistent ~1.69 MB mini-slots guarded by `Avail >= min_liberi + 250 MB` and live emergency trimming. At every layer, Reservoir hits execute immediately via `q4_moe_experts_ptrs` alongside `shared_expert` **while** `io=12` fetches only the remaining cache misses from UFS in parallel.
