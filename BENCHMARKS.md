# Measured Benchmarks — POCO F6 Pro

Device: **POCO F6 Pro** · Qualcomm Snapdragon 8 Gen 2 (`1× X3 + 2× A715 + 2× A710 + 3× A510`) · 12 GB LPDDR5X (`11.7 GB` usable) · 512 GB UFS 4.0 · Android 14 / HyperOS 1.0 · Termux.

All numbers below are **measured** on the physical device (unless explicitly marked **C parity** for GCC host verification) and logged in `docs/check_history.md`.

---

## 1. Qwen4-35B-A3B INT4 (`~/dnl/Qwen4-35B-A3B-int4`, `dnl_q4_g32_v1`)

### On-Device Streaming Conversion (`quantizza_qwen4_int4.py`)

| Metric | Measured Result |
| --- | --- |
| Source -> Destination | `105.84 GB -> 30.87 GB` (**3.43× compression**) |
| Quantized / Kept Tensors | `544` Q4 (`.q4` + `.scale`) + `922` original kept (`2,010` across `33` shards) |
| Conversion Time & RAM | **`18m 45s`** (`~95–96 MB/s`) · Peak RSS **`265 MB`** · Original BF16 untouched |
| Cosine Fidelity (BF16 vs deq Q4) | `experts`: `0.994706` (`10.34%`) · `ple`: `0.995367` (`9.67%`) · `altri_text`: `0.993769` (`11.21%`) · `lm_head`: `0.993922` (`11.08%`) · `embed`: `0.992644` (`12.19%`) · `mtp`: `0.994848` (`10.19%`) |
| Verification (`--verify`) | **`VERIFICA OK`** (`.q4=544, .q8=0 / .scale=544`, all 33 shards intact) |

### Live Opera Mobile Web UI + Vision (`dnl_studio.py` v6.2 + `motore_qwen4.py` v5.0)

| Metric | Measured Result |
| --- | --- |
| Config & RAM Guard (`--min-liberi 1800`) | **`40/40 RAM + slot · lm_pin,io=12`** · **`KV: 211 · App: 1,891 MB · Libera: 3,840 MB`** |
| Task (`Chat / Vision`, `Media 320px`) | Accurate Italian description of Android settings screenshot (`12:45`, `"Detailed information and specifications"`, icons below) |
| Prefill Time | **`11.90 s`** |
| Decode Speed | **`141 tok` at `~2.04 tok/s` (`0.49 s/tok`)** (**2× faster than INT8 in Opera**) |

### Pre-Device C Kernel Parity (`gcc -O3 -Wall -Wextra -Wshadow`)

| Kernel | Reference Match |
| --- | --- |
| `q4_matvec` / `q4_matmul` / `q4_moe_experts` / `q4_moe_batch` (FP32) | `max_diff`: `7.39e-7` / `1.46e-6` / `4.04e-7` / `6.00e-7` (`cos >= 0.99999999999997`) |
| `q4_matvec` / `q4_matmul` / `q4_moe_experts` / `q4_moe_batch` (SDOT) | `cos`: `0.999992` / `0.999992` / `0.999947` / `0.999943` |

---

## 2. Qwen4-35B-A3B INT8 (`~/dnl/Qwen4-35B-A3B-int8`, `dnl_q8_per_row_v1`)

### On-Device Streaming Conversion (`quantizza_qwen4_int8.py`)

| Metric | Measured Result |
| --- | --- |
| Source -> Destination | `105.84 GB -> 54.41 GB` (**1.95× compression**) |
| Quantized / Kept Tensors | `544` INT8 (`.q8` + `.scale`) + `922` original kept (`2,010` across `33` shards) |
| Conversion Time & RAM | **`13m 19s`** · Peak RSS **`213 MB`** · Original BF16 untouched |
| Cosine Fidelity (BF16 vs deq INT8) | `experts`: `0.999941` (`1.10%`) · `ple`: `0.999979` (`0.65%`) · `altri_text`: `0.999894` (`1.45%`) · `lm_head`: `0.999875` (`1.56%`) · `embed`: `0.999734` (`2.29%`) · `mtp`: `0.999950` (`1.00%`) |
| Verification (`--verify`) | **`VERIFICA OK`** (`544/544` `.q8/.scale` pairs & headers verified) |

### INT8 Engine Progression (`motore_qwen4.py --check` & `dnl_studio.py`)

| Version / Config | Prefill | Decode Speed | Accuracy / Notes |
| --- | --- | --- | --- |
| Pre-SDOT NEON FP32 (`Pin=39/40`, `4×128 MB`) | `13.3 s (3.09 t/s)` | `~1.3–1.4 s/tok` | `'4' (99.6%)` / `'Roma' (99.0%)` · `PARITY cos=1.000000` |
| `INT8+SDOT` v4.1 (`Pin=40/40`, QD=1 `lm_head`) | `9.1 s (4.53 t/s)` | `1,178 ms (~0.85 tok/s)` | `io=839 ms (lm=342, exp=495)` · `cpu=275 ms` |
| A/B `--no-sdot` (`Pin=9/40`, low free RAM) | `11.6 s (3.53 t/s)` | `1,669 ms` (`io=1,190 ms`) | `'4' (99.6%)` / `'Roma' (99.0%)` · **`PARITY cos=1.000000`** |
| `INT8+SDOT` + 4-stripe `lm_head` v4.2 (`Pin=37/40`) | `8.7 s (4.69 t/s)` | `1,022 ms (~0.98 tok/s)` | `io(lm) 342 -> 192 ms` (`2.65 GB/s`), `exp=499 ms` |
| **Fast Safe Default CLI v4.3+ (`Pin=40/40`, `io=12 + lm_pin + overlap + no-fadvise`)** | **`~12.9 t/s`** | **`619 ms/tok (~1.62 tok/s)`** | Guard `--min-liberi 1800` active; **discarded**: `--exp-row4`, `--exp-lm-cauchy`, `--exp-scale-cache`, `--io 16`, `--exp-topk` |
| **Live Opera Mobile (`dnl_studio.py`, `Pin=30/40`, `MemAvailable=4,534 MB`)** | **`11.05 s`** | **`92 tok (~1.03 tok/s, 0.97 s/tok)`** | Full Tetris HTML/CSS output; 10 unpinned layers due to browser/KV headroom under `1,800 MB` guard |

### ARM64 `SDOT` Kernel & Layer-by-Layer Parity Verification

| Test | Measured Result |
| --- | --- |
| `i8_matmul` vs 4× `i8_matvec` (`8192×2048`, `2048×4096`, `1×2048`) | **`b_vs_s = 0.000000`** (`sdot_vs_fp = 0.5045 / 0.6964 / 0.0768`) |
| `i8_moe_batch` vs `i8_moe_experts` (synthetic `K=8, T=4`) | **`b_vs_s = 6.1035e-05`** |
| Determinism (`prefill_tokens(probe)` run twice) | **`DET_PREFILL = 0.0`** (bit-exact) |
| Layer-by-layer drift (`probe = c_it[-4:]`) | `L00–L09 < 0.0001` · `L10: 0.00012` · `L11: 0.00088` · `L15: 0.04697` · `L39: 6.747` |

---

## 3. Qwen4-35B-A3B BF16 Pure (`113.65 GB`, 33 shards, 1,466 tensors)

| Test | Measured Result |
| --- | --- |
| `test_slot_c.py` C I/O 4T (`4 × 50.3 MB` slots) | **`785 ms` (`2.56 GB/s`)** · overlap **`797 ms`** (98% compute hidden) |
| `test_sweep_qwen4.py` (`0/40` -> `40/40` RAM, BF16) | `0/40`: `3.06 s/tok` · `20/40`: `2.46 s/tok` · `40/40`: **`1.94 s/tok`** |
| Chat v1 -> Chat v2 (Batch Prefill, 33 tok) | Prefill `78.37 s` -> **`12.74 s (2.59 tok/s, 6.15× faster)`** · Decode `2.60 s/tok` |
| `--check` after PLE fix (`Pin=13/40`) | `2+2_PLE`: **`'4' (99.3%)`** · `Roma_PLE`: **`'Roma' (99.4%)`** · `PARITY cos=1.000000` |
| Live Photo Vision (`[Foto 320×160]` in Opera) | Prefill `19.82 s` · Decode `19 tok` (`3.19 s/tok`) |

### Termux CLI `--check` INT4 v5.0 & v5.1 Architecture (19 Dec 2026)

- **Measured `--check` (INT4+SDOT v5.0, `Pin=28/40`, `Avail=2402 MB`)**:
  - `Boot=1.57s | [2+2_PLE] 5.44 t/s -> '4' (99.7%) | [Roma_PLE] 5.69 t/s -> 'Roma' (99.3%)`
  - `[PROF tok] tot=623ms (io=231ms cpu=359ms) | io(fix=2 exp=227 ple=2 lm=0) | cpu(att=180 moe=166 ple=2 lm=11)`
- **v5.1 Optimization Pack (pre-deploy C parity verified, ready for Termux A/B)**:
  - **Hot-Expert Reservoir**: dynamic LFU+Clock persistent RAM pool (~1.69 MB/expert INT4) strictly bounded by `--min-liberi 1800` + live `/proc/meminfo` trim, with Hit/Miss CPU-I/O overlap (`q4_moe_experts_ptrs`).
  - **Fast Q4 & GDN Kernels**: `dot_q4_sdot_r4` (4 weight rows in parallel + NEON `vshll_n_u16` BF16 scales), NEON `quant_f32_g32`, and multi-threaded `gdn_step_mt` (`max_diff < 5e-7` vs reference).

### Termux CLI `--check` INT4 v5.1 (20 Dec 2026)

- **Measured `--check` (INT4+SDOT v5.1, `Pin=33/40`, `res=177`, `Avail=2510 MB`)**:
  - `Boot=1.74s | [2+2_noPLE] pf=7.7s (5.33t/s) -> '4' (83.1%) | [2+2_PLE] pf=7.4s (5.50t/s) -> '4' (99.7%) | [Roma_PLE] pf=7.1s (5.77t/s) -> 'Roma' (99.2%)`
  - `[PROF tok] tot=640ms (io=229ms cpu=376ms) | io(fix=2 exp=224 ple=3 lm=0) | cpu(att=168 moe=197 ple=2 lm=9) | res=47/320(14%,177/177)`
  - `[PARITY 4t] max_diff=13.0458 cos=0.786280 top1_b=2 top1_s=2`
- **Honest A/B vs v5.0 (`tot=623ms`)**: `att` (`180->168ms`), `lm` (`11->9ms`), prefill (`5.44->5.50`, `5.69->5.77 t/s`), and `PARITY` top1 all improved; `moe` regressed (`166->197ms`, `+31ms`) due to splitting `hits`/`misses` into two C/Python calls with `ctypes` array reconstruction + `r4` register pressure inside `q4_moe_ptrs`.

- **A/B `--no-reservoir` (INT4+SDOT v5.1, `Pin=18/40`, `Avail=2295 MB`, screenshot 09:34)**:
  - `[PROF tok] tot=736ms (io=297ms cpu=397ms) | io(fix=2 exp=294 ple=2 lm=0) | cpu(att=211 moe=177 ple=2 lm=8)`
  - Conclusion: `dot_q4_sdot_r4` on `lm_head` clearly won (`11->9->8ms`, `-27%`), while split `hits`/`misses` + `r4` inside `q4_moe` lost (`166->177->197ms`). Total `736ms` vs `640ms` was dominated by lower boot RAM headroom (`Pin=18/40` vs `33/40`).
