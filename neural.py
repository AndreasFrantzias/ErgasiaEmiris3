#!/usr/bin/env python3
"""Neural parts of assignment 3, called by ./verify (never retrained).

  python3 neural.py dino      --cache DIR [--device auto|cpu|cuda] [--batch-size 32]
  python3 neural.py lightglue --cache DIR --pairs PAIRS.tsv --out LG.tsv [--device ...] [--seed 1]

dino:      official DINO v1 ViT-S/16 (torch.hub facebookresearch/dino, dino_vits16); every image of
           images.tsv -> RGB -> 256x256 bicubic, no crop -> ImageNet norm -> L2-normalised CLS -> dino.f32
lightglue: official LightGlue (cvg/LightGlue, features="sift") on the keypoints/RootSIFT already in
           local.f32; one line per pair: query target K ms i0 j0 ... (ms = matcher time for the pair)
Any failure exits with a non-zero status, which ./verify treats as an error.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

LOCAL_COLS = 132  # x y scale angle(rad) + 128 RootSIFT


def get_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        sys.exit("error: -device cuda requested but CUDA is not available")
    return torch.device(name)


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def read_images(cache):
    rows = []
    with open(os.path.join(cache, "images.tsv"), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            img_id, path, w, h, start, m = line.rstrip("\n").split("\t")
            if not os.path.isabs(path):
                path = os.path.join(cache, path)
            rows.append((img_id, path, int(w), int(h), int(start), int(m)))
    return rows


def dino(args):
    import torchvision.transforms as T
    from PIL import Image

    dev = get_device(args.device)
    model = torch.hub.load("facebookresearch/dino:main", "dino_vits16").to(dev).eval()
    tf = T.Compose([
        T.Resize((256, 256), interpolation=T.InterpolationMode.BICUBIC),  # direct resize, no crop
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    rows = read_images(args.cache)
    out = os.path.join(args.cache, "dino.f32")
    tmp = out + ".tmp"
    with open(tmp, "wb") as f, torch.no_grad():
        for i in range(0, len(rows), args.batch_size):
            batch = torch.stack([tf(Image.open(r[1]).convert("RGB")) for r in rows[i:i + args.batch_size]])
            cls = torch.nn.functional.normalize(model(batch.to(dev)), dim=1)
            f.write(cls.cpu().numpy().astype("<f4").tobytes())
            print(f"\rDINO {min(i + args.batch_size, len(rows))}/{len(rows)}", end="", flush=True)
    print()
    os.replace(tmp, out)  # only a complete file appears under the final name


def lightglue(args):
    from lightglue import LightGlue

    torch.manual_seed(args.seed)
    dev = get_device(args.device)
    matcher = LightGlue(features="sift").to(dev).eval()
    images = {r[0]: r for r in read_images(args.cache)}
    local = np.memmap(os.path.join(args.cache, "local.f32"), dtype="<f4", mode="r").reshape(-1, LOCAL_COLS)

    def feats(img_id):
        _, _, w, h, start, m = images[img_id]
        p = torch.from_numpy(np.array(local[start:start + m])).to(dev)[None]
        return {"keypoints": p[..., 0:2], "scales": p[..., 2], "oris": p[..., 3], "descriptors": p[..., 4:],
                "image_size": torch.tensor([[float(w), float(h)]], device=dev)}

    pairs = []
    with open(args.pairs, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                q, t, _ = line.rstrip("\n").split("\t")
                if q not in images or t not in images:
                    sys.exit(f"error: unknown image id in {args.pairs}: {q} {t}")
                pairs.append((q, t))

    def match(d0, d1):
        if d0["keypoints"].shape[1] == 0 or d1["keypoints"].shape[1] == 0:
            return torch.empty(0, 2, dtype=torch.long)
        return matcher({"image0": d0, "image1": d1})["matches"][0]

    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as out, torch.no_grad():
        if pairs:  # warm-up calls (not timed): first CUDA kernels / allocations are slow
            d0, d1 = feats(pairs[0][0]), feats(pairs[0][1])
            for _ in range(3):
                match(d0, d1)
        for n, (q, t) in enumerate(pairs, 1):
            d0, d1 = feats(q), feats(t)
            sync(dev)
            t0 = time.perf_counter()
            m = match(d0, d1)
            sync(dev)
            ms = (time.perf_counter() - t0) * 1000.0
            idx = m.cpu().numpy().astype(np.int64).ravel().tolist()
            out.write("\t".join([q, t, str(len(idx) // 2), f"{ms:.3f}"] + [str(x) for x in idx]) + "\n")
            if n % 100 == 0 or n == len(pairs):
                print(f"\rLightGlue {n}/{len(pairs)}", end="", flush=True)
    print()
    os.replace(tmp, args.out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["dino", "lightglue"])
    p.add_argument("--cache", required=True)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--pairs")
    p.add_argument("--out")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    if a.command == "dino":
        dino(a)
    else:
        if not a.pairs or not a.out:
            p.error("lightglue needs --pairs and --out")
        lightglue(a)


if __name__ == "__main__":
    main()
