"""Datasets: read labels once into a cache, infer the missing flipped labels, split, serve training samples."""
import json, os, re, random
from multiprocessing import Pool
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from common import *

FLIP_C = 451.0      # measured: flipped image x = 451 - original x  (labels are 1-based, image width 450)
PAIRS68 = [(i, 16 - i) for i in range(8)] + [(17, 26), (18, 25), (19, 24), (20, 23), (21, 22), (31, 35), (32, 34),
           (36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46), (48, 54), (49, 53), (50, 52), (58, 56),
           (59, 55), (60, 64), (61, 63), (65, 67)]
PERM = np.arange(68)
for _a, _b in PAIRS68:
    PERM[_a], PERM[_b] = _b, _a


def _pts(arr):
    a = np.asarray(arr, dtype=np.float64)
    if a.shape[0] in (2, 3) and a.shape[1] == 68:
        a = a.T
    return a[:, :2]


def _pose(m):
    return np.degrees(np.asarray(m["Pose_Para"]).reshape(-1)[:3])     # pitch, yaw, roll


def index_pairs(root):
    out = []
    for d, _, files in os.walk(root):
        s = set(files)
        for f in files:
            if f.lower().endswith(".jpg") and f[:-4] + ".mat" in s:
                out.append((os.path.join(d, f), os.path.join(d, f[:-4] + ".mat")))
    return sorted(out)


def index_landmark_files(root):
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            if f.endswith("_pts.mat"):
                out[os.path.basename(d) + "/" + f[:-8]] = os.path.join(d, f)
    return out


def _read(args):
    from scipy.io import loadmat
    kind, mat, lm = args
    m = loadmat(mat)
    if kind == "aflw":
        return _pts(m["pt3d_68"]).astype(np.float32), _pose(m).astype(np.float32)
    return _pts(loadmat(lm)["pts_3d"]).astype(np.float32), _pose(m).astype(np.float32)


def _sign_from(p, pose):
    """+1 if positive yaw already means 'nose points to image right', else -1 (decided from the labels)."""
    ex = p[:, [36, 39, 42, 45], 0].mean(1)
    sel = np.abs(pose[:, 1]) > 15
    return 1.0 if np.corrcoef(pose[sel, 1], (p[:, 30, 0] - ex)[sel])[0, 1] > 0 else -1.0


def build_aflw_cache(aflw_root, out_dir=".", workers=4):
    """AFLW2000-3D only (about a minute). This is all the evaluation needs."""
    ap = index_pairs(aflw_root)
    if not ap:
        raise FileNotFoundError(f"no AFLW2000-3D .jpg/.mat pairs found under {aflw_root}")
    with Pool(workers) as pool:
        res = pool.map(_read, [("aflw", m, None) for _, m in ap], chunksize=64)
    pA, poseA = np.stack([r[0] for r in res]), np.stack([r[1] for r in res])
    sign = _sign_from(pA, poseA)
    poseA[:, 1] *= sign; poseA[:, 2] *= sign
    print(f"AFLW2000-3D: {len(ap)} images; yaw sign multiplier {sign:+.0f} (so positive yaw = nose to image right)")
    np.savez(f"{out_dir}/cache_aflw.npz", jpg=np.array([j for j, _ in ap]), p68=pA, pose=poseA,
             group=np.array([os.path.basename(j) for j, _ in ap]))
    return sign


def build_caches(w300_root, aflw_root, out_dir=".", workers=4, max_orig=None):
    from scipy.io import loadmat
    sign = build_aflw_cache(aflw_root, out_dir, workers)

    # ---- 300W-LP: labels from landmarks/*_pts.mat (pts_3d); flipped images are inferred from their originals
    name300 = "cache_300wlp.npz" if not max_orig else f"cache_300wlp_{max_orig}.npz"
    lms = index_landmark_files(w300_root)
    pairs = index_pairs(w300_root)
    orig, flips = [], []
    for j, m in pairs:
        (flips if os.path.basename(os.path.dirname(j)).lower().endswith("_flip") else orig).append((j, m))
    if max_orig and max_orig < len(orig):       # random subset of the originals (their flips follow)
        random.Random(0).shuffle(orig)
        orig = sorted(orig[:max_orig])
    jobs, keep = [], []
    for j, m in orig:
        k = os.path.basename(os.path.dirname(j)) + "/" + os.path.basename(j)[:-4]
        if k in lms:
            jobs.append(("300w", m, lms[k])); keep.append((j, m, k))
    with Pool(workers) as pool:
        res = pool.map(_read, jobs, chunksize=256)
    P3, POSE3 = np.stack([r[0] for r in res]), np.stack([r[1] for r in res])
    s3 = _sign_from(P3, POSE3)
    print(f"300W-LP: {len(keep)} original images with landmarks; yaw sign multiplier {s3:+.0f}")
    if s3 != sign:
        print("  WARNING: 300W-LP and AFLW disagree on the yaw sign convention; using each dataset's own")
    POSE3[:, 1] *= s3; POSE3[:, 2] *= s3
    by_key = {k: i for i, (_, _, k) in enumerate(keep)}
    jpgs, p_all, pose_all, grp, flip = [], [], [], [], []
    for i, (j, m, k) in enumerate(keep):
        jpgs.append(j); p_all.append(P3[i]); pose_all.append(POSE3[i]); flip.append(False)
        grp.append(k.split("/")[0] + "/" + re.sub(r"_\d+$", "", k.split("/")[1]))
    nf = 0
    for j, m in flips:
        folder = os.path.basename(os.path.dirname(j))[:-5]
        stem = os.path.basename(j)[:-4]
        cand = [f"{folder}/{stem}", f"{folder}/{stem.replace('_Flip', '')}", f"{folder}/{stem}_Flip"]
        i = next((by_key[c] for c in cand if c in by_key), None)
        if i is None:
            continue
        q = P3[i].astype(np.float64)
        q = np.stack([FLIP_C - q[:, 0], q[:, 1]], 1)[PERM]
        ps = POSE3[i].copy(); ps[1] *= -1; ps[2] *= -1
        jpgs.append(j); p_all.append(q.astype(np.float32)); pose_all.append(ps); flip.append(True)
        grp.append(grp[i]); nf += 1
    print(f"  + {nf} flipped images, labels mirrored from their originals ({len(flips) - nf} flipped images had no match and are skipped)")
    np.savez(f"{out_dir}/{name300}", jpg=np.array(jpgs), p68=np.stack(p_all), pose=np.stack(pose_all),
             group=np.array(grp), flip=np.array(flip))


def load_cache(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def get_caches(w300_root, aflw_root, out_dir=".", max_orig=None):
    a = f"{out_dir}/cache_300wlp.npz" if not max_orig else f"{out_dir}/cache_300wlp_{max_orig}.npz"
    b = f"{out_dir}/cache_aflw.npz"
    if not (os.path.exists(a) and os.path.exists(b)):
        build_caches(w300_root, aflw_root, out_dir, max_orig=max_orig)
    return load_cache(a), load_cache(b)


def aflw_split(c, seed=1):
    """AFLW2000-3D -> val 400 (choose the checkpoint) / calib 600 (set the tolerance) / test 1000 (final numbers).
    Stratified by yaw so each part covers every angle; fixed seed so it never changes."""
    order = np.argsort(np.abs(c["pose"][:, 1]))
    rng = np.random.RandomState(seed)
    val, cal, test = [], [], []
    for s in range(0, len(order), 10):
        ch = rng.permutation(order[s:s + 10])
        a, b = int(round(0.2 * len(ch))), int(round(0.5 * len(ch)))
        val += list(ch[:a]); cal += list(ch[a:b]); test += list(ch[b:])
    return {"val": np.array(sorted(val)), "calib": np.array(sorted(cal)), "test": np.array(sorted(test))}


class Faces(Dataset):
    """One sample -> both models' inputs and targets, from the SAME synthetic sketch."""
    def __init__(self, cache, idx, train):
        self.c, self.idx, self.train = cache, np.asarray(idx), train

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        if not self.train:
            random.seed(int(i)); np.random.seed(int(i))
        k = self.idx[i]
        p68, pose = self.c["p68"][k].astype(np.float64), self.c["pose"][k]
        gray = cv2.imread(str(self.c["jpg"][k]), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return self[(i + 1) % len(self)]
        box = head_box(p68[:17])
        if self.train:     # imitate whatever box a face finder would give us
            M = crop_matrix(box, random.uniform(-25, 25), random.uniform(.8, 1.25),
                            (random.uniform(-.08, .08), random.uniform(-.08, .08)))
        else:
            M = crop_matrix(box)
        pts = tf(p68[IDX68], M)
        vis = visibility(float(pose[1]))
        img = sketchify(warp(gray, M), self.train)
        if self.train:
            if random.random() < 0.4:
                img = blank_background(img)
            img, pts = hand_drawn(img, pts)
        det_img, det_pts = img, pts
        if self.train and random.random() < 0.5:       # detector must follow mistakes, not "fix" them
            cands = [f for f in MOVABLE if all(vis[FEATURES[f]] > 0.5)]
            if cands:
                d = np.random.uniform(-0.15, 0.15, 2) * SIZE / 1.6
                det_img, det_pts = shift_feature(img, pts, random.choice(cands), d)
        gui_img = erase_center(img, jitter=self.train)   # fixed region: depends on nothing but the crop
        return (torch.from_numpy(det_img), torch.from_numpy(gui_img),
                torch.tensor(det_pts / SIZE, dtype=torch.float32), torch.tensor(pts / SIZE, dtype=torch.float32),
                torch.from_numpy(vis), torch.tensor([pose[1] / 90.0, pose[0] / 90.0], dtype=torch.float32))


class InfSampler(Sampler):
    """Endless stream of random indices: every batch is a fresh random draw from ALL training images."""
    def __init__(self, n, seed=0):
        self.n, self.seed = n, seed

    def __iter__(self):
        rng = np.random.RandomState(self.seed)
        while True:
            yield from rng.randint(0, self.n, 50000)


def worker_init(_):
    s = torch.initial_seed() % 2**32
    random.seed(s); np.random.seed(s); cv2.setNumThreads(0)
