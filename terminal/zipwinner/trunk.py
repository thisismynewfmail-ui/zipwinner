"""The engine's view of the model: one GGUF with the 40 trunk layers, for any number of shards.

Strata's own tool (tools/qwen4_split_gguf.py) reads shard 1 only, which is right for Unsloth's files (shard 1 holds the whole
trunk, shard 2 only the PLE table). A GGUF published by someone else may cut its shards anywhere, so this reads every shard:

  * the metadata comes from the shard that has it (shard 1), without the split.* keys; block_count becomes the trunk's 40 and
    nextn_predict_layers is dropped; the per-layer lists are cut to 40 (as the tool does);
  * the merged tensors llama.cpp writes (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject) are cut apart into the tensors
    the engine reads, byte-exact row slices (tools/qwen4_split_gguf.merged_splits);
  * the in-file draft block (blk.40.*) and the PLE table stay out: the drafter is built on its own, the PLE table is read
    from the original file with --ple-gguf.

It writes <out>.part and renames it when done, so a stopped run never leaves a file that looks finished.

    python -m zipwinner.trunk --out trunk40.gguf model-00001-of-00002.gguf model-00002-of-00002.gguf
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TERMINAL = HERE.parent
TOOLS = TERMINAL / "tools"

PLE_TENSOR = "per_layer_token_embd.weight"
ARCH = "qwen4exp"


class Cancelled(RuntimeError):
    pass


def _gguf():
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    from _paths import gguf_lib  # noqa: PLC0415
    return gguf_lib()


def merged_splits(meta: dict) -> dict:
    """tools/qwen4_split_gguf.merged_splits, loaded from the file (the tools folder is not a package)."""
    spec = importlib.util.spec_from_file_location("zw_qwen4_split_gguf", TOOLS / "qwen4_split_gguf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.merged_splits(meta)


class Shards:
    """The readers of every shard: the metadata of the one that has it, the tensors of all."""

    def __init__(self, paths: list):
        gguf = _gguf()
        self.paths = [Path(p) for p in paths]
        self.readers = [gguf.GGUFReader(str(p)) for p in self.paths]
        head = next((r for r in self.readers if "general.architecture" in r.fields), None)
        if head is None:
            raise ValueError("no shard has the model's metadata (general.architecture)")
        self.head = head
        self.fields = head.fields
        self.tensors = [t for r in self.readers for t in r.tensors]
        self.alignment = head.alignment

    def meta(self) -> dict:
        return {k: f.contents() for k, f in self.fields.items() if not k.startswith("GGUF.")}

    def close(self) -> None:
        for r in self.readers:
            mm = getattr(getattr(r, "data", None), "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except (BufferError, ValueError):
                    pass


def write_trunk(shards: list, out: Path, *, progress=None, cancel=None) -> dict:
    """Write the trunk view of `shards` (every part of one model, in order) to `out`. `progress(done_bytes, total_bytes)`;
    `cancel()` -> True stops it (Cancelled). Returns what was written."""
    import numpy as np  # noqa: PLC0415

    gguf = _gguf()
    src = Shards(shards)
    out = Path(out)
    part = out.with_name(out.name + ".part")
    try:
        meta = src.meta()
        if meta.get("general.architecture") != ARCH:
            raise ValueError(f"this is {meta.get('general.architecture')!r}, not a {ARCH} model")
        p = ARCH + "."
        block_count = int(meta[p + "block_count"])
        n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
        trunk = block_count - n_mtp
        splits = merged_splits(meta)
        drop_prefix = "blk.%d." % trunk if n_mtp > 0 else None
        w = gguf.GGUFWriter(str(part), arch=ARCH)
        w.data_alignment = src.alignment
        for key, f in src.fields.items():
            if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("split."):
                continue
            vtype = gguf.GGUFValueType(f.types[0])
            subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
            val = f.contents()
            if key == p + "block_count":
                val = trunk
            elif key == p + "nextn_predict_layers":
                continue
            elif key in (p + "attention.compress_ratios", p + "attention.recurrent_layers"):
                val = list(val)[:trunk]
            w.add_key_value(key, val, vtype, subtype)
        written = cut = 0
        seen = set()
        for t in src.tensors:
            if (drop_prefix and t.name.startswith(drop_prefix)) or t.name == PLE_TENSOR:
                continue
            if t.name in seen:
                raise ValueError(f"the tensor {t.name} is in two shards")
            seen.add(t.name)
            data = t.data
            if t.name in splits:
                rows = int(t.shape[1]) if len(t.shape) > 1 else 1
                if rows <= 0:
                    raise ValueError(f"{t.name}: no output rows")
                row_bytes = data.nbytes // rows
                flat = data.reshape(-1).view(np.uint8)
                for name, r0, r1 in splits[t.name]:
                    piece = np.ascontiguousarray(flat[r0 * row_bytes:r1 * row_bytes]).reshape(r1 - r0, row_bytes)
                    w.add_tensor(name, piece, raw_dtype=t.tensor_type)
                    written += 1
                cut += 1
            else:
                w.add_tensor(t.name, data, raw_dtype=t.tensor_type)
                written += 1
        # (no check that every name in `splits` was there: a layer of the other kind has no such tensor, and a file that
        # stores the parts apart already is used as it is, as the tool does)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        _write_tensors(w, progress, cancel)
        w.close()
        os.replace(part, out)
        return {"tensors": written, "trunk": trunk, "mtp_layers": n_mtp, "merged_cut": cut, "bytes": out.stat().st_size}
    except BaseException:
        try:
            part.unlink()
        except OSError:
            pass
        raise
    finally:
        src.close()


def _write_tensors(w, progress, cancel) -> None:
    """GGUFWriter.write_tensors_to_file with a progress callback and a way to stop."""
    import numpy as np  # noqa: PLC0415

    w.write_ti_data_to_file()
    w._pad(w.fout.tell())
    total = sum(t.nbytes for t in w.tensors.values()) or 1
    done, last = 0, 0.0
    for name, t in w.tensors.items():
        if cancel is not None and cancel():
            raise Cancelled("stopped")
        if t.tensor is None or t.tensor.nbytes != t.nbytes:
            raise ValueError(f"tensor {name!r} has no data or the wrong size")
        start = w.fout.tell()
        np.ascontiguousarray(t.tensor).tofile(w.fout)
        if w.fout.tell() - start != t.nbytes:
            raise ValueError(f"tensor {name!r} wrote {w.fout.tell() - start} bytes, expected {t.nbytes}")
        w._pad(t.nbytes)
        t.tensor = None
        done += t.nbytes
        now = time.monotonic()
        if progress is not None and (now - last > 0.25 or done == total):
            last = now
            progress(done, total)
    w.state = "weights"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("shards", nargs="+")
    a = ap.parse_args(argv)

    def show(done, total):
        print(f"progress {done} {total}", flush=True)
    info = write_trunk(a.shards, Path(a.out), progress=show)
    print(f"wrote {a.out}: {info['tensors']} tensors, trunk {info['trunk']} (+{info['mtp_layers']} draft layer left out), "
          f"{info['merged_cut']} merged tensors cut apart", flush=True)
    return 0


if __name__ == "__main__":
    if str(TERMINAL) not in sys.path:
        sys.path.insert(0, str(TERMINAL))
    raise SystemExit(main())
