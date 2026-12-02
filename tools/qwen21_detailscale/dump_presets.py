"""Dump DetailScale-SR KV presets from Template-DetailScale/model.safetensors.

Produces safetensors files with keys block_<i>.k ([1, 32, 512, 128]) and
block_<i>.v ([1, 512, 32, 128]), matching the citation form in model.py
(exact reshape(batch, 512, 32, 128), k transposed on axes (1, 2)).
"""

import argparse
import math
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ACTIVE = tuple(range(0, 32, 2))
LEN = 512
HEADS = 32
HEAD_DIM = 128
DIM = 4096


def timestep_embedding(timesteps, embedding_dim, max_period=10000):
    half = embedding_dim // 2
    exponent = (
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=timesteps.device)
        / half
    )
    embedding = timesteps[:, None].float() * torch.exp(exponent)[None]
    embedding = torch.cat([torch.cos(embedding), torch.sin(embedding)], dim=-1)
    if embedding_dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def encode(sd, prefix, value):
    w1 = sd[prefix + ".value_embedder.0.weight"]
    b1 = sd[prefix + ".value_embedder.0.bias"]
    w2 = sd[prefix + ".value_embedder.2.weight"]
    b2 = sd[prefix + ".value_embedder.2.bias"]
    pos = sd[prefix + ".positional_embedding"]

    emb = timestep_embedding(torch.as_tensor([value * 1000.0], dtype=torch.float32), 256)
    emb = emb.to(w1.dtype)
    h = torch.nn.functional.linear(emb, w1, b1)
    h = torch.nn.functional.silu(h)
    h = torch.nn.functional.linear(h, w2, b2)
    tokens = h[:, None] + pos[None]
    return tokens.reshape(1, LEN, HEADS, HEAD_DIM)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scales", default="0.1,0.5,0.9")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    os.makedirs(args.out, exist_ok=True)

    with safe_open(args.model, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        sd = {k: f.get_tensor(k) for k in keys}

    print(f"tensors in template: {len(keys)}")
    for i in ACTIVE:
        for tag in ("proj_k", "proj_v"):
            need = [
                f"{tag}.block_{i}.value_embedder.0.weight",
                f"{tag}.block_{i}.value_embedder.0.bias",
                f"{tag}.block_{i}.value_embedder.2.weight",
                f"{tag}.block_{i}.value_embedder.2.bias",
                f"{tag}.block_{i}.positional_embedding",
            ]
            missing = [n for n in need if n not in sd]
            if missing:
                print("MISSING:", missing[:2])
                return 2

    for s in [float(x) for x in args.scales.split(",")]:
        payload = {}
        for i in ACTIVE:
            k = encode(sd, f"proj_k.block_{i}", s)
            v = encode(sd, f"proj_v.block_{i}", s)
            # ggml reverses axes on load: ne[0] is the fastest axis.
            # k file [1, heads, template_len, head_dim] -> ne = [head_dim, template_len, heads, 1]
            # v file [1, template_len, heads, head_dim] -> ne = [head_dim, heads, template_len, 1]
            payload[f"block_{i}.k"] = k.transpose(1, 2).contiguous().to(dtype)
            payload[f"block_{i}.v"] = v.contiguous().to(dtype)
        name = os.path.join(args.out, f"detailscale_s{int(round(s * 100)):02d}_f16.safetensors")
        save_file(payload, name, metadata={"detail_scale": str(s)})
        k0 = payload["block_0.k"]
        v0 = payload["block_0.v"]
        print(f"s={s}: {name}  k={tuple(k0.shape)} v={tuple(v0.shape)} dtype={k0.dtype}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
