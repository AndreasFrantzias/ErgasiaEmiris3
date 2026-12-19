import cv2, numpy as np, os, sys
rng = np.random.default_rng(0)
root = sys.argv[1]
def texture(h=240, w=320):
    img = np.full((h, w, 3), 128, np.uint8)
    for _ in range(120):
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        p = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        if rng.random() < .5: cv2.circle(img, p, int(rng.integers(3, 25)), c, -1)
        else: cv2.rectangle(img, p, (p[0]+int(rng.integers(5,40)), p[1]+int(rng.integers(5,40))), c, -1)
    return cv2.GaussianBlur(img, (3, 3), 0)
seqs = [f"v_s{i}" for i in range(4)] + [f"i_s{i}" for i in range(4)] + [f"v_t{i}" for i in range(3)]
split = {s: "train" for s in seqs[:5]}; split.update({s: "validation" for s in seqs[5:8]}); split.update({s: "test" for s in seqs[8:]})
for s in seqs:
    d = os.path.join(root, "hp", s); os.makedirs(d, exist_ok=True)
    base = texture(); cv2.imwrite(f"{d}/1.ppm", base)
    for j in range(2, 7):
        H = np.eye(3) + np.array([[rng.normal(0,.05), rng.normal(0,.05), rng.normal(0,8)],
                                  [rng.normal(0,.05), rng.normal(0,.05), rng.normal(0,8)],
                                  [rng.normal(0,1e-4), rng.normal(0,1e-4), 0]])
        img = cv2.warpPerspective(base, H, (320, 240))
        if s.startswith("i_"): img = np.clip(img * rng.uniform(.6, 1.4), 0, 255).astype(np.uint8)
        cv2.imwrite(f"{d}/{j}.ppm", img); np.savetxt(f"{d}/H_1_{j}", H)
md = os.path.join(root, "mir"); os.makedirs(md, exist_ok=True)
for i in range(1, 41): cv2.imwrite(f"{md}/im{i}.jpg", texture())
cv2.imwrite(f"{md}/im7.jpg", np.full((100, 100, 3), 90, np.uint8))  # flat: no SIFT points -> excluded
open(os.path.join(root, "split.txt"), "w").write("".join(f"{s} {t}\n" for s, t in split.items()))
