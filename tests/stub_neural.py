# test stand-in for neural.py: same files/format, no torch (random DINO, mutual-NN "LightGlue")
import argparse, os, time, numpy as np
p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("--cache"); p.add_argument("--device")
p.add_argument("--batch-size"); p.add_argument("--pairs"); p.add_argument("--out"); p.add_argument("--seed")
a = p.parse_args()
rows = [l.rstrip("\n").split("\t") for l in open(f"{a.cache}/images.tsv")]
if a.cmd == "dino":
    v = np.random.default_rng(0).normal(size=(len(rows), 384)).astype("<f4")
    for i, r in enumerate(rows):  # same sequence -> similar vectors
        if "/" in r[0]: v[i] = np.random.default_rng(abs(hash(r[0].split("/")[0])) % 2**32).normal(size=384) + .3 * v[i]
    (v / np.linalg.norm(v, axis=1, keepdims=True)).astype("<f4").tofile(f"{a.cache}/dino.f32")
else:
    img = {r[0]: (int(r[4]), int(r[5])) for r in rows}
    L = np.memmap(f"{a.cache}/local.f32", dtype="<f4", mode="r").reshape(-1, 132)
    with open(a.out, "w") as o:
        for line in open(a.pairs):
            q, t, _ = line.split("\t"); t0 = time.perf_counter()
            A = np.array(L[img[q][0]:img[q][0]+img[q][1], 4:]); B = np.array(L[img[t][0]:img[t][0]+img[t][1], 4:])
            m = []
            if len(A) and len(B):
                d = ((A[:, None] - B[None]) ** 2).sum(-1); ab = d.argmin(1); ba = d.argmin(0)
                m = [(i, j) for i, j in enumerate(ab) if ba[j] == i]
            ms = (time.perf_counter() - t0) * 1000
            o.write("\t".join([q, t, str(len(m)), f"{ms:.3f}"] + [str(x) for ij in m for x in ij]) + "\n")
