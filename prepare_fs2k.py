"""Label FS2K sketches from their paired photos (the sketches were traced over them).

python prepare_fs2k.py --root path/to/FS2K
Writes data/calib.json, data/test.json and review sheets data/review_*.jpg.
Delete bad ids by listing them (one per line) in data/exclude.txt, then re-run.
"""
import argparse, glob, json, os
import cv2, numpy as np
from baselines import MediaPipe
from common import *


def find(root, rel):
    hits = glob.glob(os.path.join(root, rel + ".*"))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    os.makedirs("data", exist_ok=True)
    excl = set()
    if os.path.exists("data/exclude.txt"):
        excl = {l.strip() for l in open("data/exclude.txt") if l.strip()}
    mp = MediaPipe()
    for split, name in [("train", "calib"), ("test", "test")]:
        anno = json.load(open(os.path.join(a.root, f"anno_{split}.json")))
        out, tiles, skipped = [], [], 0
        for r in anno:
            rel = r["image_name"]                       # e.g. photo1/image0110
            sid = rel.replace("/", "_")
            if sid in excl:
                continue
            photo = find(a.root, os.path.join("photo", rel))
            sketch = find(a.root, os.path.join("sketch", rel.replace("photo", "sketch").replace("image", "sketch")))
            if not photo or not sketch:
                skipped += 1; continue
            ph, sk = cv2.imread(photo), cv2.imread(sketch, cv2.IMREAD_GRAYSCALE)
            res = mp(ph)
            if res is None:
                skipped += 1; continue
            pts, jaw, (pitch, yaw) = res
            s = np.array([sk.shape[1] / ph.shape[1], sk.shape[0] / ph.shape[0]])
            pts, jaw = pts * s, jaw * s
            out.append(dict(id=sid, sketch=os.path.abspath(sketch), points=pts.tolist(),
                            box=head_box(jaw), angle=angle_name(pitch, yaw),
                            style=r.get("style")))
            if split == "test":
                M = crop_matrix(out[-1]["box"])
                t = cv2.cvtColor(warp(sk, M, cv2.BORDER_CONSTANT), cv2.COLOR_GRAY2BGR)
                for x, y in tf(pts, M):
                    cv2.circle(t, (int(x), int(y)), 3, (0, 0, 255), -1)
                cv2.putText(t, sid, (4, 14), 0, 0.45, (255, 0, 0), 1)
                tiles.append(t)
        json.dump(out, open(f"data/{name}.json", "w"))
        print(f"{name}: {len(out)} labelled, {skipped} skipped")
        print("  angle counts:", {k: sum(o["angle"] == k for o in out) for k in {o["angle"] for o in out}})
        for n in range(0, min(len(tiles), 150), 25):
            chunk = tiles[n:n + 25]
            chunk += [np.full((SIZE, SIZE, 3), 255, np.uint8)] * (25 - len(chunk))
            sheet = np.vstack([np.hstack(chunk[i:i + 5]) for i in range(0, 25, 5)])
            cv2.imwrite(f"data/review_{n // 25}.jpg", sheet)


if __name__ == "__main__":
    main()
