"""Verify dumped DetailScale-SR presets against the PyTorch template."""

import argparse
import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dump_presets import encode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--preset", required=True)
    ap.add_argument("--scale", type=float, required=True)
    args = ap.parse_args()

    with safe_open(args.model, framework="pt", device="cpu") as f:
        sd = {k: f.get_tensor(k) for k in f.keys()}
    with safe_open(args.preset, framework="pt", device="cpu") as f:
        got_k = f.get_tensor("block_0.k")
        got_v = f.get_tensor("block_0.v")

    k = encode(sd, "proj_k.block_0", args.scale).to(torch.float16)
    v = encode(sd, "proj_v.block_0", args.scale).to(torch.float16)
    want_k = k.transpose(1, 2).contiguous()
    want_v = v.contiguous()

    print("preset k file shape:", tuple(got_k.shape))
    print("preset v file shape:", tuple(got_v.shape))
    print("k bytes equal:", torch.equal(got_k, want_k))
    print("v bytes equal:", torch.equal(got_v, want_v))
    if not (torch.equal(got_k, want_k) and torch.equal(got_v, want_v)):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
