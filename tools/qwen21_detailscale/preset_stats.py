import sys

import torch
from safetensors import safe_open


def load(path):
    with safe_open(path, framework="pt", device="cpu") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def main():
    a = load(sys.argv[1])
    b = load(sys.argv[2])
    for key in ("block_0.k", "block_0.v", "block_16.v", "block_30.v"):
        x = a[key].float().flatten()
        y = b[key].float().flatten()
        rmse = (x - y).pow(2).mean().sqrt().item()
        cos = torch.nn.functional.cosine_similarity(x, y, dim=0).item()
        print(
            f"{key:12s} std10={x.std().item():.4f} std90={y.std().item():.4f} "
            f"rmse_diff={rmse:.4f} cos={cos:.5f}"
        )


if __name__ == "__main__":
    main()