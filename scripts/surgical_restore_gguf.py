"""Step 2 causal precision-restore tool:
Creates a surgical copy of IQ2_XS.gguf with selected blk.{L}.ffn_{up,down}_exps.weight
tensors replaced by exact native OCP MXFP4 weights converted to GGML type 39 (MXFP4_BLK)
directly from mistralai/NemoChonk-Nano-95B-A7B-Preview safetensors.

Because replacing tensor bytes changes offsets for subsequent tensors, this script
rewrites the GGUF v3 header tensor table and streams all untouched tensors verbatim,
only re-encoding the requested target tensors from official safetensors MXFP4.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import numpy as np

GGUF_TYPE_MXFP4 = 39
ALIGN = 32

def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) // a * a

def read_u32(f): return struct.unpack("<I", f.read(4))[0]
def read_u64(f): return struct.unpack("<Q", f.read(8))[0]
def read_str(f):
    n = read_u64(f)
    return f.read(n)

def skip_val_raw(f, vtype: int) -> bytes:
    start = f.tell()
    if vtype in (0, 1, 7): f.read(1)
    elif vtype in (2, 3): f.read(2)
    elif vtype in (4, 5, 6): f.read(4)
    elif vtype in (10, 11, 12): f.read(8)
    elif vtype == 8:
        n = read_u64(f)
        f.read(n)
    elif vtype == 9:
        et = read_u32(f)
        n = read_u64(f)
        if et in (0, 1, 7): f.read(n)
        elif et in (2, 3): f.read(n * 2)
        elif et in (4, 5, 6): f.read(n * 4)
        elif et in (10, 11, 12): f.read(n * 8)
        else:
            for _ in range(n):
                skip_val_raw(f, et)
    else:
        raise ValueError(f"Unknown GGUF vtype {vtype}")
    end = f.tell()
    f.seek(start)
    return f.read(end - start)

BLOCK_ELEMS = {
    0: 1, 1: 1, 30: 1, 2: 32, 3: 32, 6: 32, 7: 32, 8: 32, 9: 32, 20: 32, 39: 32,
    10: 256, 11: 256, 12: 256, 13: 256, 14: 256, 15: 256, 16: 256, 17: 256,
    18: 256, 19: 256, 21: 256, 22: 256, 23: 256, 29: 256,
}
BLOCK_BYTES = {
    0: 4, 1: 2, 30: 2, 2: 18, 3: 20, 6: 22, 7: 24, 8: 34, 9: 36, 20: 18, 39: 17,
    10: 84, 11: 110, 12: 144, 13: 176, 14: 210, 15: 292, 16: 66, 17: 74,
    18: 98, 19: 50, 21: 110, 22: 82, 23: 136, 29: 56,
}

def tensor_nbytes(dims: list[int], ttype: int) -> int:
    numel = 1
    for d in dims: numel *= d
    return (numel // BLOCK_ELEMS[ttype]) * BLOCK_BYTES[ttype]

def ocp_mxfp4_to_gguf_blk(packed_u8: np.ndarray, scale_u8: np.ndarray) -> bytes:
    """Convert OCP MXFP4 (interleaved nibbles: byte j holds elem 2j in lo, 2j+1 in hi)
    to GGML type 39 MXFP4_BLK (1B UE8M0 scale + 16B split nibbles: byte i holds elem i in lo, elem i+16 in hi).
    Input shapes: packed_u8 [..., K/2], scale_u8 [..., K/32]
    """
    assert packed_u8.shape[-1] == scale_u8.shape[-1] * 16
    nb = scale_u8.shape[-1]
    p = packed_u8.reshape(-1, nb, 16)
    s = scale_u8.reshape(-1, nb, 1)
    # Unpack interleaved 32 elems per block
    lo_in = p & 0x0F          # elems 0, 2, 4, ..., 30
    hi_in = (p >> 4) & 0x0F   # elems 1, 3, 5, ..., 31
    # Stack -> [rows, nb, 16, 2] -> [rows, nb, 32]
    elems = np.stack([lo_in, hi_in], axis=-1).reshape(-1, nb, 32)
    # Repack split: lo = elems[0..15], hi = elems[16..31]
    packed_out = (elems[..., :16] | (elems[..., 16:] << 4)).astype(np.uint8)
    blk = np.concatenate([s.astype(np.uint8), packed_out], axis=-1) # [rows, nb, 17]
    return blk.tobytes()

def load_safetensors_tensor(model_dir: pathlib.Path, index: dict, key: str, shard_handles: dict, shard_headers: dict) -> np.ndarray:
    shard_name = index[key]
    if shard_name not in shard_handles:
        f = open(model_dir / shard_name, "rb")
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        shard_handles[shard_name] = (f, 8 + hlen)
        shard_headers[shard_name] = hdr
    f, data_base = shard_handles[shard_name]
    meta = shard_headers[shard_name][key]
    s, e = meta["data_offsets"]
    f.seek(data_base + s)
    buf = f.read(e - s)
    return np.frombuffer(buf, dtype=np.uint8).reshape(meta["shape"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-gguf", required=True)
    ap.add_argument("--mxfp4-dir", required=True)
    ap.add_argument("--layer-map", required=True, help="layer_id_mapping.json")
    ap.add_argument("--restore", required=True, help="Comma-sep e.g. blk.20.ffn_up_exps.weight,blk.20.ffn_down_exps.weight or L20:both")
    ap.add_argument("--dst-gguf", required=True)
    args = ap.parse_args()

    lmap = json.loads(pathlib.Path(args.layer_map).read_text(encoding="utf-8"))
    bid_to_sub = {int(r["layer_id"]): int(r["checkpoint_weights_sublayer_id"]) for r in lmap}

    # Parse --restore spec
    targets = {} # tensor_name -> (bid, proj 'w1'|'w2')
    for tok in args.restore.split(","):
        tok = tok.strip()
        if not tok: continue
        if tok.startswith("L"):
            lid_s, which = tok[1:].split(":")
            lid = int(lid_s)
            if which in ("up", "both"):
                targets[f"blk.{lid}.ffn_up_exps.weight"] = (lid, "w1")
            if which in ("down", "both"):
                targets[f"blk.{lid}.ffn_down_exps.weight"] = (lid, "w2")
        else:
            # blk.20.ffn_up_exps.weight
            parts = tok.split(".")
            lid = int(parts[1])
            proj = "w1" if "up" in parts[2] else "w2"
            targets[tok] = (lid, proj)
    print("TARGETS to restore to MXFP4:", targets)

    mxfp4_dir = pathlib.Path(args.mxfp4_dir)
    index = json.loads((mxfp4_dir / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shard_handles, shard_headers = {}, {}

    with open(args.src_gguf, "rb") as fin:
        magic = fin.read(4)
        assert magic == b"GGUF"
        ver = read_u32(fin)
        assert ver == 3
        n_tensors = read_u64(fin)
        n_kv = read_u64(fin)
        kv_start = fin.tell()
        align_val = ALIGN
        for _ in range(n_kv):
            k = read_str(fin).decode("utf-8")
            vt = read_u32(fin)
            raw = skip_val_raw(fin, vt)
            if k == "general.alignment":
                align_val = struct.unpack("<I", raw)[0]
        kv_end = fin.tell()
        fin.seek(kv_start)
        kv_blob = fin.read(kv_end - kv_start)

        infos = []
        for _ in range(n_tensors):
            name_b = read_str(fin)
            n_dims = read_u32(fin)
            dims = [read_u64(fin) for _ in range(n_dims)]
            ttype = read_u32(fin)
            offset = read_u64(fin)
            infos.append({
                "name_b": name_b,
                "name": name_b.decode("utf-8"),
                "dims": dims,
                "orig_type": ttype,
                "orig_offset": offset,
                "orig_bytes": tensor_nbytes(dims, ttype),
            })
        header_end = fin.tell()
        data_start = align_up(header_end, align_val)

        # Verify all target tensors exist
        present = {x["name"] for x in infos}
        for tn in targets:
            assert tn in present, f"Target tensor {tn} not found in GGUF!"

        # Compute new offsets
        cur_off = 0
        for x in infos:
            x["new_type"] = GGUF_TYPE_MXFP4 if x["name"] in targets else x["orig_type"]
            x["new_bytes"] = tensor_nbytes(x["dims"], x["new_type"])
            x["new_offset"] = cur_off
            cur_off = align_up(cur_off + x["new_bytes"], align_val)

        # Write output GGUF
        with open(args.dst_gguf, "wb") as fout:
            fout.write(b"GGUF")
            fout.write(struct.pack("<IQQ", ver, n_tensors, n_kv))
            fout.write(kv_blob)
            for x in infos:
                fout.write(struct.pack("<Q", len(x["name_b"])))
                fout.write(x["name_b"])
                fout.write(struct.pack("<I", len(x["dims"])))
                for d in x["dims"]:
                    fout.write(struct.pack("<Q", d))
                fout.write(struct.pack("<IQ", x["new_type"], x["new_offset"]))
            pad = align_up(fout.tell(), align_val) - fout.tell()
            if pad:
                fout.write(b"\x00" * pad)
            dst_data_start = fout.tell()

            CHUNK = 16 * 1024 * 1024
            for x in infos:
                assert fout.tell() == dst_data_start + x["new_offset"], f"Offset mismatch on {x['name']}"
                if x["name"] in targets:
                    lid, proj = targets[x["name"]]
                    sub = bid_to_sub[lid]
                    print(f"  RESTORING {x['name']} (sublayer={sub}, {proj}, orig_type={x['orig_type']} -> MXFP4=39, {x['orig_bytes']} -> {x['new_bytes']} B)...")
                    for eid in range(512):
                        pk = load_safetensors_tensor(mxfp4_dir, index, f"layers.{sub}.experts.{eid}.{proj}.weight", shard_handles, shard_headers)
                        sc = load_safetensors_tensor(mxfp4_dir, index, f"layers.{sub}.experts.{eid}.{proj}.weight_scale", shard_handles, shard_headers)
                        fout.write(ocp_mxfp4_to_gguf_blk(pk, sc))
                else:
                    fin.seek(data_start + x["orig_offset"])
                    rem = x["orig_bytes"]
                    while rem > 0:
                        b = fin.read(min(CHUNK, rem))
                        if not b:
                            raise EOFError(f"Short read on {x['name']}")
                        fout.write(b)
                        rem -= len(b)
                pad = align_up(x["new_bytes"], align_val) - x["new_bytes"]
                if pad:
                    fout.write(b"\x00" * pad)

    for f, _ in shard_handles.values():
        f.close()
    print(f"DONE -> {args.dst_gguf}")

if __name__ == "__main__":
    main()
