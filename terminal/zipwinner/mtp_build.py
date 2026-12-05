"""The draft layer's runtime (MTP), from the model's own in-file block or from a sidecar GGUF.

The engine reads the draft layer from a folder (dense.bin, dense.txt, experts.bin, experts.txt), which Strata's tool
tools/qwen4_mtp_rt.py writes from one GGUF that holds blk.<trunk>.*. A model published in several shards may keep that
block in any of them, and only shard 1 has the metadata, so this hands the tool one reader over every shard.

The routed experts are kept exactly as the file stores them ("native") when the engine's expert kernels take that type
(gate and up of one type: the K-quants, Q8_0, Q4_0/Q5_0 and the i-quants); otherwise they are re-quantized to Q8_0, as
Strata's own setup does for the drafter it builds.

    python -m zipwinner.mtp_build --out mtp-rt model-00001-of-00002.gguf model-00002-of-00002.gguf
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TERMINAL = HERE.parent
TOOLS = TERMINAL / "tools"
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from zipwinner.trunk import Shards  # noqa: E402

# ggml type ids the engine's grouped expert kernels take natively (engine/src/kernels/cuda/iq_kernels.cu is_iq, Q6_K on)
NATIVE_TYPES = {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 29}


def _tool():
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location("zw_qwen4_mtp_rt", TOOLS / "qwen4_mtp_rt.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def experts_format(shards: Shards) -> str:
    """native when the draft block's experts can be read as they are, else q8_0."""
    meta = shards.meta()
    p = "qwen4exp."
    trunk = int(meta[p + "block_count"]) - int(meta.get(p + "nextn_predict_layers", 0) or 0)
    types = {}
    for t in shards.tensors:
        for role in ("gate", "up", "down"):
            if t.name == f"blk.{trunk}.ffn_{role}_exps.weight":
                types[role] = int(t.tensor_type)
    if len(types) == 3 and types["gate"] == types["up"] and types["gate"] in NATIVE_TYPES and types["down"] in NATIVE_TYPES:
        return "native"
    return "q8_0"


def build(files: list, out_dir: Path, experts: str = "auto") -> dict:
    """Write the runtime folder `out_dir` from `files` (the model's shards, or one sidecar GGUF). Written to <out_dir>.part
    first and renamed at the end."""
    out_dir = Path(out_dir)
    part = out_dir.with_name(out_dir.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    shards = Shards(files)
    try:
        fmt = experts_format(shards) if experts == "auto" else experts
        info = _tool()._build_mtp_rt_from_reader(shards, part, experts_fmt=fmt)
        if not (part / "dense.bin").is_file() or not (part / "experts.bin").is_file():
            raise RuntimeError("the draft layer's runtime was not written")
        shutil.rmtree(out_dir, ignore_errors=True)
        os.replace(part, out_dir)
        info["format"] = fmt
        return info
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    finally:
        shards.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--experts", choices=("auto", "native", "q8_0", "iq4_nl", "q4_0"), default="auto")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    info = build(a.files, Path(a.out), a.experts)
    print(f"wrote {a.out}: blk.{info['trunk']}, experts {info['experts_desc']} ({info['format']}), "
          f"dense {info['dense_tensors']} tensors", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
