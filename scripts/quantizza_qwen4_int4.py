#!/usr/bin/env python3
"""
quantizza_qwen4_int4.py — Conversione streaming BF16 -> INT4 (gruppi da 32, cartella separata)
per Qwen/Qwen4-35B-A3B in Termux (POCO F6 Pro, bassa RAM, zero PyTorch/safetensors).

Formato salvato: dnl_q4_g32_v1
- Ogni matrice pesi 2D [R, C] (con C multiplo di 32, ng = C // 32) diventa due tensori Safetensors:
    <nome>.q4     (U8,   [R, ng * 16])   # 2 pesi 4-bit impacchettati per byte (shift +8: [-7..+7])
    <nome>.scale  (BF16, [R, ng])        # scala simmetrica per gruppo da 32: max(|w|) / 7.0
- Ogni tensore esperti 3D [E, R, C] quantizzato diventa:
    <nome>.q4     (U8,   [E, R, ng * 16])
    <nome>.scale  (BF16, [E, R, ng])
- Impacchettamento per gruppo di 32 valori q[0..31] in byte wg[0..15]:
    wg[k] = ((q[16 + k] + 8) << 4) | (q[k] + 8)   per k = 0..15
    (identico al kernel NEON SDOT vdotq_s32 in motore_qwen4.py / motore_int4.py).
- Restano intatti (dtype originale BF16/F32/I64):
    norme, bias, gate router, A_log, dt_bias, conv1d, Hyper-Connections piccoli,
    indici I64 PLE, tensori 1D o < 65536 elementi (o C non multiplo di 32) e Vision Encoder.

Sicurezza:
- La cartella BF16 originale (es. ~/dnl/Qwen4-35B-A3B) viene aperta SOLO in lettura.
- Scrive sempre in una cartella separata (default ~/dnl/Qwen4-35B-A3B-int4).
- Ogni shard viene scritto su file temporaneo .tmp e rinominato solo a fine scrittura:
  se interrompi con Ctrl+C puoi rilanciare lo stesso comando e riparte dallo shard mancante.

Esempi:
  python ~/storage/downloads/quantizza_qwen4_int4.py --dry-run
  python ~/storage/downloads/quantizza_qwen4_int4.py
  python ~/storage/downloads/quantizza_qwen4_int4.py --ple-int8
  python ~/storage/downloads/quantizza_qwen4_int4.py --verify
"""

import argparse
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path

try:
    import numpy as np
except ImportError:
    print("Errore: serve numpy (pkg install python-numpy oppure pip install numpy).")
    sys.exit(1)

FORMAT_ID = "dnl_q4_g32_v1"
GROUP_SIZE = 32
SRC_DEFAULT = os.path.expanduser("~/dnl/Qwen4-35B-A3B")
DST_DEFAULT = os.path.expanduser("~/dnl/Qwen4-35B-A3B-int4")
DONE_FILE = ".dnl_done_shards.json"
INFO_FILE = "dnl_quant_info.json"

# Tensori da lasciare sempre nel dtype originale per preservare fedeltà e stabilità
KEEP_SUBSTRINGS = (
    "norm",
    "bias",
    "a_log",
    "dt_bias",
    "conv1d",
    "hc_",
    "input_mix",
    "block_inject",
    "rotary",
    "pos_embed",
    "patch_embed",
    "visual.",
    "vision_",
)

# Nomi finali dei gate router MoE (tensori piccoli e molto sensibili)
KEEP_SUFFIXES = (
    ".mlp.gate.weight",
    ".mlp.shared_expert_gate.weight",
)


def fmt_gb(nbytes: float) -> str:
    return f"{nbytes / (1024 ** 3):.2f} GB"


def fmt_mb(nbytes: float) -> str:
    return f"{nbytes / (1024 ** 2):.1f} MB"


def fmt_eta(seconds: float) -> str:
    if seconds < 0 or seconds > 99 * 3600:
        return "--:--"
    s = int(round(seconds))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h {m:02d}m"
    return f"{m}m {s:02d}s"


def read_proc_status_mb() -> tuple[float, float]:
    rss_mb = 0.0
    hwm_mb = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_mb = int(line.split()[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    hwm_mb = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return rss_mb, hwm_mb


def align8(n: int) -> int:
    return (n + 7) & ~7


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Intestazione tronca in {path}")
        (hlen,) = struct.unpack("<Q", raw_len)
        header_bytes = f.read(hlen)
        if len(header_bytes) != hlen:
            raise ValueError(f"Header JSON incompleto in {path}")
    header = json.loads(header_bytes.decode("utf-8"))
    return header, 8 + hlen


def classify_category(name: str) -> str:
    low = name.lower()
    if "ngram_embedding" in low or ".ple." in low:
        return "ple"
    if ".experts." in low:
        return "experts"
    if "visual." in low or "vision_" in low:
        return "vision"
    if low.startswith("mtp.") or ".mtp." in low:
        return "mtp"
    if low.endswith("lm_head.weight"):
        return "lm_head"
    if low.endswith("embed_tokens.weight"):
        return "embed_tokens"
    return "altri_text"


def choose_tensor_mode(
    name: str,
    dtype: str,
    shape: list[int],
    skip_ple: bool = False,
    ple_int8: bool = False,
    keep_embed: bool = False,
    keep_lm_head: bool = False,
    lm_head_int8: bool = False,
    min_elements: int = 65536,
) -> str:
    """Restituisce 'q4', 'q8' o 'copy' per ciascun tensore."""
    if name == "__metadata__" or dtype != "BF16" or len(shape) not in (2, 3):
        return "copy"
    numel = 1
    for d in shape:
        numel *= int(d)
    if numel < min_elements:
        return "copy"

    low = name.lower()
    if any(suf in low for suf in KEEP_SUFFIXES):
        return "copy"

    if "ngram_embedding" in low:
        if skip_ple:
            return "copy"
        if ple_int8:
            return "q8"
        return "q4" if (int(shape[-1]) % GROUP_SIZE == 0) else "q8"

    if low.endswith("embed_tokens.weight"):
        if keep_embed:
            return "copy"
        return "q4" if (int(shape[-1]) % GROUP_SIZE == 0) else "q8"

    if low.endswith("lm_head.weight"):
        if keep_lm_head:
            return "copy"
        if lm_head_int8:
            return "q8"
        return "q4" if (int(shape[-1]) % GROUP_SIZE == 0) else "q8"

    if any(sub in low for sub in KEEP_SUBSTRINGS):
        return "copy"

    if int(shape[-1]) % GROUP_SIZE == 0:
        return "q4"
    return "q8"


def bf16_bytes_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(f32: np.ndarray) -> np.ndarray:
    """Conversione IEEE-754 Round-to-Nearest-Even da float32 a BF16 (uint16)."""
    u32 = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rb) >> np.uint32(16)).astype(np.uint16)


def quantize_chunk_2d_q4(f32_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantizzazione simmetrica INT4 a gruppi da 32: restituisce (packed_u8, scale_bf16_u16)."""
    rows, cols = f32_2d.shape
    if cols % GROUP_SIZE != 0:
        raise ValueError(f"Colonne {cols} non multiple di {GROUP_SIZE}")
    ng = cols // GROUP_SIZE
    g = f32_2d.reshape(rows, ng, GROUP_SIZE)
    absmax = np.max(np.abs(g), axis=2)
    scale_ideal = np.where(absmax > 0.0, absmax / 7.0, 0.0).astype(np.float32)
    scale_bf16_u16 = f32_to_bf16_u16(scale_ideal)
    scale_f32 = bf16_bytes_to_f32(scale_bf16_u16)
    safe_sc = np.where(scale_f32 > 0.0, scale_f32, 1.0).astype(np.float32)
    inv = np.where(scale_f32 > 0.0, 1.0 / safe_sc, 0.0).astype(np.float32)
    q = np.rint(g * inv[:, :, None])
    np.clip(q, -7.0, 7.0, out=q)
    q_u8 = (q.astype(np.int32) + 8).astype(np.uint8)
    lo = q_u8[:, :, :16]
    hi = q_u8[:, :, 16:]
    packed = (lo | (hi << np.uint8(4))).reshape(rows, ng * 16)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scale_bf16_u16)


def quantize_chunk_2d_q8(f32_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fallback opzionale INT8 per riga: restituisce (q_i8, scale_f32)."""
    absmax = np.max(np.abs(f32_2d), axis=1)
    safe_abs = np.where(absmax > 0.0, absmax, 1.0)
    scale = np.where(absmax > 0.0, absmax / 127.0, 1.0).astype(np.float32)
    inv = np.where(absmax > 0.0, 127.0 / safe_abs, 0.0).astype(np.float32)
    q = np.rint(f32_2d * inv[:, None])
    np.clip(q, -127.0, 127.0, out=q)
    return np.ascontiguousarray(q.astype(np.int8)), np.ascontiguousarray(scale)


def spot_cosine_q4(f32_orig: np.ndarray, packed_u8: np.ndarray, scale_bf16_u16: np.ndarray) -> tuple[float, float]:
    """Verifica roundtrip esatto dequantizzando i nibble e le scale BF16."""
    rows, cols = f32_orig.shape
    ng = cols // GROUP_SIZE
    p = packed_u8.reshape(rows, ng, 16)
    lo = (p & 0x0F).astype(np.int8) - 8
    hi = (p >> 4).astype(np.int8) - 8
    q = np.concatenate([lo, hi], axis=2).astype(np.float32)
    sc = bf16_bytes_to_f32(scale_bf16_u16)[:, :, None]
    deq = (q * sc).reshape(-1)
    a = f32_orig.reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(deq))
    if na == 0.0 or nb == 0.0:
        return 1.0, 0.0
    cos = float(np.dot(a, deq) / (na * nb))
    rel = float(np.linalg.norm(a - deq) / na)
    return cos, rel


def spot_cosine_q8(f32_orig: np.ndarray, q_i8: np.ndarray, scale_f32: np.ndarray) -> tuple[float, float]:
    deq = (q_i8.astype(np.float32) * scale_f32[:, None]).reshape(-1)
    a = f32_orig.reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(deq))
    if na == 0.0 or nb == 0.0:
        return 1.0, 0.0
    cos = float(np.dot(a, deq) / (na * nb))
    rel = float(np.linalg.norm(a - deq) / na)
    return cos, rel


def plan_conversion(
    src_dir: Path,
    shard_names: list[str],
    skip_ple: bool,
    ple_int8: bool,
    keep_embed: bool,
    keep_lm_head: bool,
    lm_head_int8: bool,
) -> tuple[dict, int, int]:
    cat_stats = {}
    total_src = 0
    total_dst = 0
    for sname in shard_names:
        header, _ = read_safetensors_header(src_dir / sname)
        for tname, meta in header.items():
            if tname == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = [int(d) for d in meta["shape"]]
            b0, b1 = meta["data_offsets"]
            nbytes = int(b1 - b0)
            cat = classify_category(tname)
            st = cat_stats.setdefault(
                cat,
                {
                    "tensors": 0,
                    "q4": 0,
                    "q8": 0,
                    "kept": 0,
                    "src_bytes": 0,
                    "dst_bytes": 0,
                },
            )
            st["tensors"] += 1
            st["src_bytes"] += nbytes
            total_src += nbytes

            mode = choose_tensor_mode(
                tname,
                dtype,
                shape,
                skip_ple=skip_ple,
                ple_int8=ple_int8,
                keep_embed=keep_embed,
                keep_lm_head=keep_lm_head,
                lm_head_int8=lm_head_int8,
            )
            if mode == "q4":
                numel = 1
                for d in shape:
                    numel *= d
                rows_tot = numel // shape[-1]
                ng = shape[-1] // GROUP_SIZE
                dst_b = rows_tot * ng * 16 + rows_tot * ng * 2
                st["q4"] += 1
                st["dst_bytes"] += dst_b
                total_dst += dst_b
            elif mode == "q8":
                numel = 1
                for d in shape:
                    numel *= d
                rows_tot = numel // shape[-1]
                dst_b = numel + rows_tot * 4
                st["q8"] += 1
                st["dst_bytes"] += dst_b
                total_dst += dst_b
            else:
                st["kept"] += 1
                st["dst_bytes"] += nbytes
                total_dst += nbytes
    return cat_stats, total_src, total_dst


def copy_metadata_files(src_dir: Path, dst_dir: Path) -> list[str]:
    copied = []
    for item in sorted(src_dir.iterdir()):
        if not item.is_file():
            continue
        name = item.name
        if name.endswith(".safetensors"):
            continue
        if name in ("model.safetensors.index.json", DONE_FILE, INFO_FILE):
            continue
        if name.endswith(".tmp"):
            continue
        target = dst_dir / name
        if not target.exists() or target.stat().st_size != item.stat().st_size:
            shutil.copy2(item, target)
            copied.append(name)
    return copied


def load_done_state(dst_dir: Path) -> dict:
    p = dst_dir / DONE_FILE
    if p.exists():
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            pass
    return {"shards": {}}


def save_done_state(dst_dir: Path, state: dict) -> None:
    tmp = dst_dir / (DONE_FILE + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, dst_dir / DONE_FILE)


def convert_shard(
    src_path: Path,
    dst_path: Path,
    skip_ple: bool,
    ple_int8: bool,
    keep_embed: bool,
    keep_lm_head: bool,
    lm_head_int8: bool,
    chunk_mb: int,
    quality_samples: dict,
) -> tuple[dict[str, str], int, int, int, int, int]:
    header, data_start = read_safetensors_header(src_path)
    items = [(k, v) for k, v in header.items() if k != "__metadata__"]
    items.sort(key=lambda kv: kv[1]["data_offsets"][0])

    new_header = {
        "__metadata__": {
            "format": "pt",
            "dnl_quant_format": FORMAT_ID,
            "source_shard": src_path.name,
        }
    }
    plan = []
    cur = 0
    src_bytes = 0
    n_q4 = 0
    n_q8 = 0
    n_kept = 0

    for tname, meta in items:
        dtype = meta["dtype"]
        shape = [int(x) for x in meta["shape"]]
        b0, b1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        nbytes = b1 - b0
        src_bytes += nbytes

        mode = choose_tensor_mode(
            tname,
            dtype,
            shape,
            skip_ple=skip_ple,
            ple_int8=ple_int8,
            keep_embed=keep_embed,
            keep_lm_head=keep_lm_head,
            lm_head_int8=lm_head_int8,
        )
        if mode == "q4":
            n_q4 += 1
            ng = shape[-1] // GROUP_SIZE
            q_shape = shape[:-1] + [ng * 16]
            s_shape = shape[:-1] + [ng]
            rows_tot = 1
            for d in shape[:-1]:
                rows_tot *= d
            q_bytes = rows_tot * ng * 16
            s_bytes = rows_tot * ng * 2

            q_name = tname + ".q4"
            s_name = tname + ".scale"

            q_off0 = cur
            q_off1 = q_off0 + q_bytes
            cur = align8(q_off1)

            s_off0 = cur
            s_off1 = s_off0 + s_bytes
            cur = align8(s_off1)

            new_header[q_name] = {
                "dtype": "U8",
                "shape": q_shape,
                "data_offsets": [q_off0, q_off1],
            }
            new_header[s_name] = {
                "dtype": "BF16",
                "shape": s_shape,
                "data_offsets": [s_off0, s_off1],
            }
            plan.append(("q4", tname, shape, b0, nbytes, q_off0, q_off1, s_off0, s_off1))
        elif mode == "q8":
            n_q8 += 1
            numel = 1
            for d in shape:
                numel *= d
            s_shape = shape[:-1]
            s_cnt = 1
            for d in s_shape:
                s_cnt *= d
            q_bytes = numel
            s_bytes = s_cnt * 4

            q_name = tname + ".q8"
            s_name = tname + ".scale"

            q_off0 = cur
            q_off1 = q_off0 + q_bytes
            cur = align8(q_off1)

            s_off0 = cur
            s_off1 = s_off0 + s_bytes
            cur = align8(s_off1)

            new_header[q_name] = {
                "dtype": "I8",
                "shape": shape,
                "data_offsets": [q_off0, q_off1],
            }
            new_header[s_name] = {
                "dtype": "F32",
                "shape": s_shape,
                "data_offsets": [s_off0, s_off1],
            }
            plan.append(("q8", tname, shape, b0, nbytes, q_off0, q_off1, s_off0, s_off1))
        else:
            n_kept += 1
            off0 = cur
            off1 = off0 + nbytes
            cur = align8(off1)
            new_header[tname] = {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [off0, off1],
            }
            plan.append(("copy", tname, shape, b0, nbytes, off0, off1, 0, 0))

    header_json = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
    pad = align8(len(header_json)) - len(header_json)
    if pad:
        header_json += b" " * pad
    out_data_start = 8 + len(header_json)

    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    target_f32_bytes = max(16, chunk_mb) * 1024 * 1024
    max_chunk_elems = max(65536, target_f32_bytes // 4)

    with open(src_path, "rb") as fin, open(tmp_path, "wb") as fout:
        fout.write(struct.pack("<Q", len(header_json)))
        fout.write(header_json)

        for entry in plan:
            mode = entry[0]
            tname = entry[1]
            shape = entry[2]
            src_off = data_start + entry[3]
            nbytes = entry[4]

            if mode == "copy":
                out_off = out_data_start + entry[5]
                fout.seek(out_off)
                fin.seek(src_off)
                rem = nbytes
                buf_sz = 16 * 1024 * 1024
                while rem > 0:
                    chunk = fin.read(min(buf_sz, rem))
                    if not chunk:
                        raise IOError(f"Lettura incompleta per {tname} in {src_path}")
                    fout.write(chunk)
                    rem -= len(chunk)
            else:
                q_off0 = out_data_start + entry[5]
                s_off0 = out_data_start + entry[7]
                fin.seek(src_off)

                cat = classify_category(tname)
                want_sample = cat not in quality_samples

                if len(shape) == 2:
                    rows, cols = shape
                    rows_per_chunk = max(1, max_chunk_elems // max(1, cols))
                    q_pos = q_off0
                    s_pos = s_off0
                    done_rows = 0
                    while done_rows < rows:
                        rc = min(rows_per_chunk, rows - done_rows)
                        need_b = rc * cols * 2
                        raw = fin.read(need_b)
                        if len(raw) != need_b:
                            raise IOError(f"Lettura tronca per {tname} ({done_rows}/{rows})")
                        u16 = np.frombuffer(raw, dtype="<u2").reshape(rc, cols)
                        f32 = bf16_bytes_to_f32(u16)
                        if mode == "q4":
                            q_arr, sc_arr = quantize_chunk_2d_q4(f32)
                            if want_sample:
                                sr = min(64, rc)
                                cos, rel = spot_cosine_q4(f32[:sr], q_arr[:sr], sc_arr[:sr])
                                quality_samples[cat] = {
                                    "tensor": tname,
                                    "mode": "q4",
                                    "shape": shape,
                                    "cos": round(cos, 6),
                                    "rel_err": round(rel, 6),
                                }
                                want_sample = False
                        else:
                            q_arr, sc_arr = quantize_chunk_2d_q8(f32)
                            if want_sample:
                                sr = min(64, rc)
                                cos, rel = spot_cosine_q8(f32[:sr], q_arr[:sr], sc_arr[:sr])
                                quality_samples[cat] = {
                                    "tensor": tname,
                                    "mode": "q8",
                                    "shape": shape,
                                    "cos": round(cos, 6),
                                    "rel_err": round(rel, 6),
                                }
                                want_sample = False

                        fout.seek(q_pos)
                        fout.write(q_arr.tobytes())
                        q_pos += q_arr.nbytes

                        fout.seek(s_pos)
                        fout.write(sc_arr.tobytes())
                        s_pos += sc_arr.nbytes

                        done_rows += rc
                else:
                    exps, rows, cols = shape
                    exp_elems = rows * cols
                    exps_per_chunk = max(1, max_chunk_elems // max(1, exp_elems))
                    q_pos = q_off0
                    s_pos = s_off0
                    done_e = 0
                    while done_e < exps:
                        ec = min(exps_per_chunk, exps - done_e)
                        need_b = ec * rows * cols * 2
                        raw = fin.read(need_b)
                        if len(raw) != need_b:
                            raise IOError(f"Lettura tronca per {tname} ({done_e}/{exps})")
                        u16 = np.frombuffer(raw, dtype="<u2").reshape(ec * rows, cols)
                        f32 = bf16_bytes_to_f32(u16)
                        if mode == "q4":
                            q_arr, sc_arr = quantize_chunk_2d_q4(f32)
                            if want_sample:
                                sr = min(64, f32.shape[0])
                                cos, rel = spot_cosine_q4(f32[:sr], q_arr[:sr], sc_arr[:sr])
                                quality_samples[cat] = {
                                    "tensor": tname,
                                    "mode": "q4",
                                    "shape": shape,
                                    "cos": round(cos, 6),
                                    "rel_err": round(rel, 6),
                                }
                                want_sample = False
                        else:
                            q_arr, sc_arr = quantize_chunk_2d_q8(f32)
                            if want_sample:
                                sr = min(64, f32.shape[0])
                                cos, rel = spot_cosine_q8(f32[:sr], q_arr[:sr], sc_arr[:sr])
                                quality_samples[cat] = {
                                    "tensor": tname,
                                    "mode": "q8",
                                    "shape": shape,
                                    "cos": round(cos, 6),
                                    "rel_err": round(rel, 6),
                                }
                                want_sample = False

                        fout.seek(q_pos)
                        fout.write(q_arr.tobytes())
                        q_pos += q_arr.nbytes

                        fout.seek(s_pos)
                        fout.write(sc_arr.tobytes())
                        s_pos += sc_arr.nbytes

                        done_e += ec

        fout.seek(out_data_start + cur)
        if cur > 0:
            fout.truncate(out_data_start + cur)

    os.replace(tmp_path, dst_path)

    weight_map = {}
    for k in new_header:
        if k != "__metadata__":
            weight_map[k] = dst_path.name

    return weight_map, src_bytes, cur, n_q4, n_q8, n_kept


def verify_output(dst_dir: Path) -> int:
    idx_path = dst_dir / "model.safetensors.index.json"
    if not idx_path.exists():
        print(f"Errore: manca {idx_path}")
        return 1
    with open(idx_path, "r", encoding="utf-8") as f:
        idx = json.load(f)
    wmap = idx.get("weight_map", {})
    shards = sorted(set(wmap.values()))
    print(f"Verifica output in {dst_dir}")
    print(f"Shard nell'indice: {len(shards)} | Tensori mappati: {len(wmap)}")

    ok = True
    tot_size = 0
    q4_count = 0
    q8_count = 0
    s_count = 0
    for sname in shards:
        sp = dst_dir / sname
        if not sp.exists():
            print(f"  MANCANTE: {sname}")
            ok = False
            continue
        fsize = sp.stat().st_size
        tot_size += fsize
        header, dstart = read_safetensors_header(sp)
        max_end = 0
        for tname, meta in header.items():
            if tname == "__metadata__":
                continue
            b0, b1 = meta["data_offsets"]
            if b1 > max_end:
                max_end = b1
            if tname.endswith(".q4"):
                q4_count += 1
                pair = tname[:-3] + ".scale"
                if pair not in wmap:
                    print(f"  ERRORE: manca scala per {tname}")
                    ok = False
            elif tname.endswith(".q8"):
                q8_count += 1
                pair = tname[:-3] + ".scale"
                if pair not in wmap:
                    print(f"  ERRORE: manca scala per {tname}")
                    ok = False
            elif tname.endswith(".scale"):
                s_count += 1
        if dstart + max_end > fsize:
            print(f"  TRUNCATO: {sname} ({fsize} < {dstart + max_end})")
            ok = False

    print(f"Dimensione totale shard: {fmt_gb(tot_size)}")
    print(f"Coppie quantizzate (.q4={q4_count}, .q8={q8_count} / .scale={s_count})")
    if ok and (q4_count + q8_count) == s_count and q4_count > 0:
        print("VERIFICA OK: tutti gli shard e gli header INT4 sono integri.")
        return 0
    print("VERIFICA FALLITA: controlla gli errori sopra.")
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Quantizza Qwen4-35B-A3B BF16 -> INT4 (gruppi 32, cartella separata, bassa RAM)."
    )
    ap.add_argument("--src", default=SRC_DEFAULT, help=f"Cartella BF16 originale (default: {SRC_DEFAULT})")
    ap.add_argument("--dst", default=DST_DEFAULT, help=f"Cartella INT4 separata (default: {DST_DEFAULT})")
    ap.add_argument("--skip-ple", action="store_true", help="Lascia i 41 GB PLE n-gram in BF16 originale")
    ap.add_argument("--ple-int8", action="store_true", help="Tieni PLE in INT8 (~20,5 GB) anziché INT4 (~23,1 GB con scale)")
    ap.add_argument("--keep-embed", action="store_true", help="Lascia embed_tokens.weight in BF16")
    ap.add_argument("--keep-lm-head", action="store_true", help="Lascia lm_head.weight in BF16")
    ap.add_argument("--lm-head-int8", action="store_true", help="Tieni lm_head.weight in INT8 anziché INT4")
    ap.add_argument("--chunk-mb", type=int, default=48, help="Buffer RAM di lavoro float32 in MB (default: 48)")
    ap.add_argument("--dry-run", action="store_true", help="Stima dimensioni e controlla spazio senza scrivere")
    ap.add_argument("--verify", action="store_true", help="Verifica integrità della cartella INT4 già creata")
    ap.add_argument("--force", action="store_true", help="Procedi anche se il margine disco libero è stretto")
    args = ap.parse_args()

    src_dir = Path(os.path.expanduser(args.src)).resolve()
    dst_dir = Path(os.path.expanduser(args.dst)).resolve()

    if args.verify:
        return verify_output(dst_dir)

    if src_dir == dst_dir:
        print("Errore: --dst deve essere una cartella DIVERSA da --src (il BF16 originale non va toccato).")
        return 1
    if not src_dir.exists():
        print(f"Errore: cartella sorgente non trovata: {src_dir}")
        return 1

    shard_names = sorted(p.name for p in src_dir.glob("*.safetensors"))
    if not shard_names:
        print(f"Errore: nessun file .safetensors trovato in {src_dir}")
        return 1

    print("=" * 72)
    print(f"DNL Qwen4 INT4 Quantizer ({FORMAT_ID}, gruppo={GROUP_SIZE}, scale BF16)")
    print(f"Sorgente (SOLA LETTURA): {src_dir}")
    print(f"Destinazione separata:   {dst_dir}")
    print(
        f"Opzioni: skip_ple={args.skip_ple} ple_int8={args.ple_int8} "
        f"keep_embed={args.keep_embed} keep_lm_head={args.keep_lm_head} "
        f"lm_head_int8={args.lm_head_int8} chunk={args.chunk_mb}MB"
    )
    print("=" * 72)

    cat_stats, total_src, total_dst = plan_conversion(
        src_dir,
        shard_names,
        skip_ple=args.skip_ple,
        ple_int8=args.ple_int8,
        keep_embed=args.keep_embed,
        keep_lm_head=args.keep_lm_head,
        lm_head_int8=args.lm_head_int8,
    )

    print(f"\nPiano di conversione ({len(shard_names)} shard):")
    print(f"{'Categoria':<14} {'Tens':>5} {'Q4':>5} {'Q8':>5} {'BF16':>5} {'Originale':>11} {'Stimato INT4':>13}")
    print("-" * 66)
    for cat in sorted(cat_stats.keys()):
        st = cat_stats[cat]
        print(
            f"{cat:<14} {st['tensors']:>5} {st['q4']:>5} {st['q8']:>5} {st['kept']:>5} "
            f"{fmt_gb(st['src_bytes']):>11} {fmt_gb(st['dst_bytes']):>13}"
        )
    print("-" * 66)
    ratio = (total_src / total_dst) if total_dst > 0 else 1.0
    print(f"TOTALE stimato: {fmt_gb(total_src)} -> {fmt_gb(total_dst)} (compressione {ratio:.2f}x)")

    dst_parent = dst_dir if dst_dir.exists() else dst_dir.parent
    usage = shutil.disk_usage(dst_parent)
    done_state = load_done_state(dst_dir) if dst_dir.exists() else {"shards": {}}
    already_src = sum(v.get("src_bytes", 0) for k, v in done_state["shards"].items() if (dst_dir / k).exists())
    already_dst = sum(v.get("dst_bytes", 0) for k, v in done_state["shards"].items() if (dst_dir / k).exists())
    remaining_dst = max(0, total_dst - already_dst)
    margin = 5 * (1024 ** 3)  # 5 GB di margine sicuro per Android

    print(f"Spazio libero su disco: {fmt_gb(usage.free)} | Da scrivere ancora: ~{fmt_gb(remaining_dst)}")
    if usage.free < remaining_dst + margin:
        print(
            f"ATTENZIONE: spazio stretto! Servono ~{fmt_gb(remaining_dst + margin)} "
            f"(inclusi 5 GB di margine)."
        )
        if not args.dry_run and not args.force:
            print("Interrotto per sicurezza. Libera spazio prima di convertire oppure usa --force.")
            return 1

    if args.dry_run:
        print("\nModalità --dry-run completata: nessun file scritto.")
        return 0

    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = copy_metadata_files(src_dir, dst_dir)
    if copied:
        print(f"Copiati {len(copied)} file di metadati/tokenizer nella cartella INT4.")

    quality_samples: dict = done_state.get("quality_samples", {})
    global_weight_map: dict[str, str] = {}
    t_start = time.time()
    bytes_src_session = 0
    tot_n_q4 = 0
    tot_n_q8 = 0
    tot_n_kept = 0
    tot_dst_actual = 0

    try:
        for i, sname in enumerate(shard_names, 1):
            sp = src_dir / sname
            dp = dst_dir / sname
            prev = done_state["shards"].get(sname)
            if prev and dp.exists():
                hdr, _ = read_safetensors_header(dp)
                for k in hdr:
                    if k != "__metadata__":
                        global_weight_map[k] = sname
                tot_n_q4 += prev.get("n_q4", 0)
                tot_n_q8 += prev.get("n_q8", 0)
                tot_n_kept += prev.get("n_kept", 0)
                tot_dst_actual += dp.stat().st_size
                print(f"[{i:2d}/{len(shard_names)}] SKIP (già pronto): {sname} ({fmt_mb(dp.stat().st_size)})")
                continue

            ts = time.time()
            wmap, sb, db, n4, n8, nk = convert_shard(
                sp,
                dp,
                skip_ple=args.skip_ple,
                ple_int8=args.ple_int8,
                keep_embed=args.keep_embed,
                keep_lm_head=args.keep_lm_head,
                lm_head_int8=args.lm_head_int8,
                chunk_mb=args.chunk_mb,
                quality_samples=quality_samples,
            )
            dt = max(1e-3, time.time() - ts)
            bytes_src_session += sb
            tot_n_q4 += n4
            tot_n_q8 += n8
            tot_n_kept += nk
            actual_sz = dp.stat().st_size
            tot_dst_actual += actual_sz
            global_weight_map.update(wmap)

            done_state["shards"][sname] = {
                "src_bytes": sb,
                "dst_bytes": db,
                "file_bytes": actual_sz,
                "n_q4": n4,
                "n_q8": n8,
                "n_kept": nk,
                "sec": round(dt, 2),
            }
            done_state["quality_samples"] = quality_samples
            save_done_state(dst_dir, done_state)

            elapsed = time.time() - t_start
            speed = (bytes_src_session / (1024 ** 2)) / max(1e-3, elapsed)
            done_total_src = already_src + bytes_src_session
            rem_src = max(0, total_src - done_total_src)
            eta = (rem_src / (1024 ** 2)) / speed if speed > 0 else -1
            rss, hwm = read_proc_status_mb()
            print(
                f"[{i:2d}/{len(shard_names)}] {sname}: "
                f"{fmt_mb(sb)} -> {fmt_mb(actual_sz)} | Q4={n4} Q8={n8} BF16={nk} | "
                f"{dt:.1f}s ({speed:.0f} MB/s) | RSS={rss:.0f}MB HWM={hwm:.0f}MB | ETA {fmt_eta(eta)}"
            )
            sys.stdout.flush()
    except KeyboardInterrupt:
        print("\nInterrotto dall'utente. I file già completati sono salvi: rilancia lo stesso comando per riprendere.")
        return 130

    idx_out = {
        "metadata": {
            "total_size": tot_dst_actual,
            "dnl_quant_format": FORMAT_ID,
        },
        "weight_map": global_weight_map,
    }
    with open(dst_dir / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump(idx_out, f, indent=2)

    elapsed_all = time.time() - t_start
    _, hwm_final = read_proc_status_mb()
    info = {
        "format": FORMAT_ID,
        "group_size": GROUP_SIZE,
        "source_dir": str(src_dir),
        "output_dir": str(dst_dir),
        "options": {
            "skip_ple": args.skip_ple,
            "ple_int8": args.ple_int8,
            "keep_embed": args.keep_embed,
            "keep_lm_head": args.keep_lm_head,
            "lm_head_int8": args.lm_head_int8,
            "chunk_mb": args.chunk_mb,
        },
        "shards": len(shard_names),
        "q4_tensors": tot_n_q4,
        "q8_tensors": tot_n_q8,
        "kept_tensors": tot_n_kept,
        "source_bytes": total_src,
        "output_bytes": tot_dst_actual,
        "compression_ratio": round(total_src / max(1, tot_dst_actual), 3),
        "session_seconds": round(elapsed_all, 1),
        "peak_ram_mb": round(hwm_final, 1),
        "quality_samples": quality_samples,
    }
    with open(dst_dir / INFO_FILE, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print("\n" + "=" * 72)
    print("COMPLETATO! La cartella BF16 originale NON è stata toccata.")
    print(f"Cartella INT4:  {dst_dir}")
    print(f"Dimensione:     {fmt_gb(total_src)} -> {fmt_gb(tot_dst_actual)} ({info['compression_ratio']:.2f}x)")
    print(f"Tensori:        {tot_n_q4} Q4 + {tot_n_q8} Q8 + {tot_n_kept} originali")
    print(f"Tempo sessione: {fmt_eta(elapsed_all)} | Picco RAM: {hwm_final:.0f} MB")
    if quality_samples:
        print("Controllo fedeltà campione (BF16 vs dequantizzato):")
        for cat, sm in sorted(quality_samples.items()):
            print(f"  - {cat:<12} [{sm.get('mode','q4')}]: cos={sm['cos']:.6f} err_rel={sm['rel_err']*100:.2f}% ({sm['tensor']})")
    print("=" * 72)
    print(f"Verifica rapida: python {os.path.basename(__file__)} --verify --dst {dst_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
