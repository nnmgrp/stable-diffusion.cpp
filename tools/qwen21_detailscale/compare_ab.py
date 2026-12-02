import argparse
import os

import numpy as np
from PIL import Image


def metrics(path):
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float64)
    gray = arr.mean(axis=2)
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    grad = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)
    lap = (
        np.roll(gray, 1, axis=0)
        + np.roll(gray, -1, axis=0)
        + np.roll(gray, 1, axis=1)
        + np.roll(gray, -1, axis=1)
        - 4.0 * gray
    )[1:-1, 1:-1]
    f = np.fft.fftshift(np.abs(np.fft.fft2(gray - gray.mean())))
    h, w = gray.shape
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2)
    high = f[radius > min(h, w) * 0.25].mean()
    total = f.mean() + 1e-12
    return {
        "size": f"{img.width}x{img.height}",
        "mean": gray.mean(),
        "std": gray.std(),
        "grad": grad.mean(),
        "lap_var": lap.var(),
        "hf_ratio": high / total,
    }


def psnr(a_path, b_path):
    a = np.asarray(Image.open(a_path).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(b_path).convert("RGB"), dtype=np.float64)
    if a.shape != b.shape:
        return float("nan")
    mse = np.mean((a - b) ** 2)
    if mse <= 0:
        return float("inf")
    return 10.0 * np.log10(255.0 * 255.0 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--gt", default="")
    args = ap.parse_args()

    rows = []
    for path in args.paths:
        if not os.path.exists(path):
            print("missing", path)
            continue
        m = metrics(path)
        m["name"] = os.path.basename(path)
        if args.gt:
            m["psnr_gt"] = psnr(path, args.gt)
        rows.append(m)

    keys = ["name", "size", "mean", "std", "grad", "lap_var", "hf_ratio"]
    if args.gt:
        keys.append("psnr_gt")
    print(" | ".join(keys))
    for row in rows:
        print(" | ".join(f"{row[k]:.4f}" if isinstance(row[k], float) else str(row[k]) for k in keys))


if __name__ == "__main__":
    main()
