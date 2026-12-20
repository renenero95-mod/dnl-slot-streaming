# DNL — Dynamic Neural Library (Slot Streaming Inference on Smartphone)

**Running `Qwen/Qwen4-35B-A3B` in unmodified BF16 (113.65 GB), separate INT8 (`54.41 GB`), and separate INT4 (`30.87 GB`) on a 12 GB RAM smartphone (POCO F6 Pro, Snapdragon 8 Gen 2, Termux) using a 4-Slot Unified Streaming Scheduler.**

> 🇮🇹 Cerchi la versione in italiano? Leggi **[`README.it.md`](./README.it.md)**

## Overview

Most local LLM runners assume a model's weights must fit in RAM. **DNL (Dynamic Neural Library)** treats the checkpoint on UFS 4.0 storage as an organized library and streams only what each token actually needs through **4 fixed memory slots** with explicit OS cache management (`POSIX_FADV_DONTNEED` / RAM guard `--min-liberi 1800`).

On a **POCO F6 Pro (11.7 GB usable RAM, 512 GB UFS 4.0, Snapdragon 8 Gen 2)** in pure Termux (no PyTorch, no transformers runtime, no llama.cpp):

- **`Qwen/Qwen4-35B-A3B-int4` (`30.87 GB`, `105.84 -> 30.87 GB (3.43×)`, converted on-device in `18m 45s`, `265 MB` peak RAM)**:
  - **Live Opera Mobile Vision (`dnl_studio.py` v6.2 + `motore_qwen4.py` v5.0, `Pin=40/40 + lm_pin + io=12`)**: reads an Android screenshot (`320px`) accurately in Italian at **`~2.04 tok/s` (`0.49 s/tok`, `141 tok`, prefill `11.90 s`)**, while keeping **`App: 1,891 MB` and `Free RAM: 3,840 MB`**.
  - Group-32 packed 4-bit (`U8` `[-7..+7]` biased `+8`, split-half packing `lo=0..15 / hi=16..31`) + `BF16` (`U16`) per-group scales with native ARM64 `vdotq_s32` SDOT kernels (`q4_matvec`, `q4_matmul`, `q4_moe_experts`, `q4_moe_batch`).
- **`Qwen/Qwen4-35B-A3B-int8` (`54.41 GB`, converted on-device in `13m 19s`, `213 MB` peak RAM)**:
  - **Baseline `INT8+SDOT` + 4-stripe `lm_head` (`motore_qwen4.py` v4.2, `Pin=37/40`, `Slot=4×96 MB`)**: **`1,022 ms/tok (~0.98 tok/s)`** (`io=696 ms`, `cpu=263 ms`), prefill **`8.7–9.5 s (4.32–4.69 tok/s)`**, `2+2_PLE` **`'4'` (99.7%)**, `Roma_PLE` **`'Roma'` (99.4%)**.
  - **Fast Safe Preset (`motore_qwen4.py` v4.3+, default for INT8/INT4 with `--min-liberi 1800` guard)**: **`io=12 + --exp-lm-pin + --exp-overlap + --exp-no-fadvise`** reaches **`619 ms/tok (~1.62 tok/s)`** on CLI (`Pin=40/40`, prefill **`~12.9 tok/s`**) and **`~1.03 tok/s` (`0.97 s/tok`, prefill `11.05 s`)** inside **Opera Mobile (`dnl_studio.py`)** at `Pin=30/40` (`MemAvailable = 4,534 MB`).
- **`Qwen/Qwen4-35B-A3B` BF16 pure (113.65 GB, 33 shards, 1,466 tensors)** boots in **1.49–2.73 s**, runs chat, **41 GB on-disk PLE n-gram lookup**, **Vision (`27` BF16 blocks + 3D mRoPE)**, and **MTP**, leaving **~3.1–3.3 GB RAM free**.
  - Batch Prefill + 4-thread C I/O + persistent NEON pool cut prefill from **78.37 s (0.42 tok/s)** down to **12.74 s (2.59 tok/s)** (**6.15× speedup**); live Opera Vision runs at **~0.31–0.39 tok/s (`2.56–3.19 s/tok`)**, prefill **19.82 s**.

## How It Works

![Slot pipeline: slot 1 computes the current layer while the other slots read, convert and queue the next layers](docs/images/slot-pipeline.jpg)

*Slot pipeline (screenshot of the early 4B test UI, in Italian): while slot 1 computes the current layer, the other slots read the next layers from UFS 4.0 storage, convert BF16 -> float32 and keep the preload queued, so compute never waits for the disk.*

![Early benchmark with 2, 3, 4, 6 and 8 slots: 4 slots give the best trade-off](docs/images/slot-count-benchmark.jpg)

*Early experiment on the small 4B test model (`HybridDiffusion-4B`, 32 layers), not on Qwen4-35B-A3B: with 4 slots the read wait drops to 0.5 s using under 1 GB of RAM (screenshot in Italian). Qwen4-35B-A3B results are in [`BENCHMARKS.md`](./BENCHMARKS.md).*

## Related Work

DNL is not the first approach to run models that do not fit in memory by streaming weights from storage. Closely related work:

- [llama.cpp](https://github.com/ggml-org/llama.cpp): memory-mapped (`mmap`) loading of model files, leaving paging to the OS page cache.
- [LLM in a Flash](https://arxiv.org/abs/2312.11514) (Apple, 2023): inference from flash storage using windowing and row-column bundling.
- [PowerInfer-2](https://arxiv.org/abs/2406.06282) (2024): LLM inference on a smartphone with fine-grained neuron-cluster scheduling and storage I/O pipelining.
- [FlexGen](https://arxiv.org/abs/2303.06865) (2023) and [AirLLM](https://github.com/lyogavin/airllm): offloading weights to CPU memory/disk to run large models on small GPUs.

What DNL tries to do differently (scope, **not** a speed claim):

- An explicit, fixed-size **4-slot scheduler** that bounds RAM use, with a hard free-RAM guard (`--min-liberi`), instead of relying on the OS page cache.
- The **original unmodified BF16 checkpoint** (`113.65 GB`) runs directly; separate INT8/INT4 versions are converted on the phone with only ~200-265 MB peak RAM.
- A **self-contained Termux stack**: no PyTorch, `transformers` or `llama.cpp`, with custom C kernels (ARM NEON / SDOT).
- **Open measurements**, including discarded experiments (see [`docs/check_history.md`](./docs/check_history.md)).

All numbers in this repository come from one device (POCO F6 Pro); there is no direct benchmark comparison with the projects above.

## Repository Structure

```text
dnl-slot-streaming/
├── README.md                      # Project overview (English)
├── README.it.md                   # Project overview (Italian)
├── METHOD.md                      # Detailed 4-Slot Streaming, INT8 & INT4 architecture notes
├── BENCHMARKS.md                  # Measured POCO F6 Pro benchmark tables + kernel parity
├── ROADMAP.md                     # Completed milestones & next experiments (INT4 CLI --check, Wan 2.2 experiments)
├── LICENSE                        # MIT license for code and docs (weights excluded)
├── docs/
│   ├── check_history.md           # Full chronological research log (Italian)
│   └── images/                    # Slot pipeline + slot-count screenshots (early 4B test)
└── scripts/
    ├── motore_qwen4.py            # Unified v5.0 BF16 + INT8 (~1.62 tok/s) + INT4 (~2.04 tok/s Opera) engine
    ├── dnl_studio.py              # Local web UI v6.2 (Opera Mobile fix, App/Free RAM, INT4/INT8/BF16; Wan 2.2 video mode is a UI placeholder, runner not included yet)
    ├── quantizza_qwen4_int8.py    # Streaming resumable BF16 -> INT8 converter (dnl_q8_per_row_v1)
    └── quantizza_qwen4_int4.py    # Streaming resumable BF16 -> INT4 group-32 converter (dnl_q4_g32_v1)
```

## Quick Start (Termux on Android)

```bash
# 1. Verify Qwen4 INT4 / INT8 / BF16 engines
python ~/dnl/motore_qwen4.py -m ~/dnl/Qwen4-35B-A3B-int4 --check
python ~/dnl/motore_qwen4.py -m ~/dnl/Qwen4-35B-A3B-int8 --check
python ~/dnl/motore_qwen4.py --check

# 2. Launch the local web UI (open http://127.0.0.1:8080)
python ~/storage/downloads/dnl_studio.py

# 3. Separate INT4 quantization (leaves BF16 untouched!)
python ~/storage/downloads/quantizza_qwen4_int4.py --dry-run
python ~/storage/downloads/quantizza_qwen4_int4.py
python ~/storage/downloads/quantizza_qwen4_int4.py --verify
```

## Status & Scope

- **Wan 2.2 video is not included yet.** It is still being experimented with on-device; the video runner and its converter are not part of this repository. The "Video (Wan 2.2)" mode in `dnl_studio.py` is only a placeholder and does not generate video.
- **Everything here was developed and measured only on a phone** (POCO F6 Pro, Android, Termux). All benchmarks are from that device.
- **The method is not phone-specific.** Streaming a checkpoint from storage through a few fixed memory slots should also apply to a PC, but this has **not been tested**. The C kernels have scalar fallbacks for non-ARM CPUs (slower, no NEON/SDOT), and the code assumes a Linux-like system (`/proc/meminfo`, `pread`, `posix_fadvise`). Expect to adapt paths and settings; PC results would need new measurements.

## Security Note

`dnl_studio.py` has no authentication and can compile/run code files created in its project folder. By default it listens only on `127.0.0.1` (the phone itself). **Do not use `--lan` on untrusted or public Wi-Fi networks**: anyone who can reach the port could execute code on your device.

## License

Code and documentation are released under the [MIT License](./LICENSE). Upstream model weights retain their respective licenses (`Apache-2.0` for `Qwen4-35B-A3B`, `Apache-2.0` for `Wan 2.2`, non-commercial for `HybridDiffusion-4B`).
