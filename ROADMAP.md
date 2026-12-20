# Roadmap & Next Experiments

## Completed Milestones

- [x] `Qwen4-35B-A3B` BF16 pure (`113.65 GB`) running via 4-Slot Streaming + Vision + PLE.
- [x] Separate `Qwen4-35B-A3B-int8` conversion (`54.41 GB`, `13m 19s`, `213 MB` peak RAM, `544/544` `--verify` OK) -> **`619 ms/tok (~1.62 tok/s)`** CLI and **`~1.03 tok/s`** inside Opera (`dnl_studio.py`).
- [x] `dnl_studio.py` v6.2: compact mobile layout for Opera, `App RSS + Free RAM` readout, KV Cache + compaction, separate Delete File / Delete Folder controls.
- [x] Separate `Qwen4-35B-A3B-int4` conversion (`105.84 -> 30.87 GB (3.43×)`, `18m 45s`, `265 MB` peak RAM, `544/544` `--verify` OK).
- [x] **`Qwen4-35B-A3B-int4` live in Opera Mobile (`dnl_studio.py` v6.2 + `motore_qwen4.py` v5.0)**: **`~2.04 tok/s` (`0.49 s/tok`, `141 tok`, Vision 320px, `Pin=40/40 + lm_pin`, `Free RAM: 3,840 MB`)**.

## Next On-Device Tests (Termux on POCO F6 Pro)

1. **CLI `--check` Benchmark on `~/dnl/Qwen4-35B-A3B-int4`**: log `2+2_PLE`, `Roma_PLE`, `[PROF tok]`, and `PARITY` numbers for INT4 (`python ~/dnl/motore_qwen4.py -m ~/dnl/Qwen4-35B-A3B-int4 --check`), then optionally free the ~114 GB BF16 source.
2. **Video Generation Model (`Wan 2.2`, Apache 2.0) — experimental, not included in this repo yet**: test the same 4-slot streaming scheduler (`POSIX_FADV_DONTNEED`, pinned blocks + streamed layers) on `Wan-AI/Wan2.2-TI2V-5B`.
- Verify `motore_qwen4.py v5.1` (Hot-Expert Reservoir + `dot_q4_sdot_r4` + `gdn_step_mt`) via Termux `--check`, then evaluate **Speculative MTP-Slot** (2-token verify in 1 slot pass) and **Wan2.2-TI2V-5B** video slot streaming.

### Next Planned Tracks (20 Dec 2026)
- **Wan 2.2 Video (still experimenting, code not published yet)**: inspect checkpoint structure and connect slot-based video runner.
- **PC port (untested)**: check whether the same slot-streaming method and scalar C kernels work on a desktop/laptop and measure it.
- **Custom Personal LLM**: user-built LLM integration/testing.
- **Gemma 4 E4B**: download and evaluate Google Gemma 4 E4B on device.
