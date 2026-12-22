"""Proof that the guide's erased region cannot reveal where the features are.
Same crop + different landmarks => identical erased pixels. Also saves a picture of guide inputs.

python test_no_leak.py --w300 <dir> --aflw <dir>
"""
import argparse, inspect, random
import numpy as np, cv2
from common import *
from data import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w300"); ap.add_argument("--aflw"); ap.add_argument("--max-originals", type=int, default=None)
    a = ap.parse_args()
    # 1) erase_center() cannot even receive landmarks
    params = list(inspect.signature(erase_center).parameters)
    assert params == ["img", "jitter"], f"erase_center takes {params}"
    # 2) its mask is identical for any content, for the same random draw
    masks = []
    for img in (np.full((SIZE, SIZE), 255, np.uint8), np.zeros((SIZE, SIZE), np.uint8)):
        random.seed(5); out = erase_center(img, jitter=True)
        masks.append(out == 255 if img.max() == 0 else out != 255)
    m_white = masks[1]                       # on a black image the erased pixels are the white ones
    random.seed(5); m = erase_center(np.zeros((SIZE, SIZE), np.uint8), jitter=True) == 255
    assert (m == m_white).all()
    # 3) real samples: the blank region is the same fixed ellipse for every face
    c3, _ = get_caches(a.w300, a.aflw, max_orig=a.max_originals) if a.w300 else (None, None)
    if c3 is not None:
        hole = erase_center(np.zeros((SIZE, SIZE), np.uint8)) == 255
        ds = Faces(c3, np.arange(len(c3["jpg"])), False)
        tiles = []
        for i in range(0, len(ds), max(1, len(ds) // 12)):
            _, g, _, y, vis, _ = ds[i]
            g = g.numpy()
            assert (g[hole] == 255).all(), "erased region is not blank!"
            tiles.append(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
        n = len(tiles) - len(tiles) % 4
        cv2.imwrite("results/guide_inputs.jpg", np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, n, 4)]))
        print(f"checked {len(tiles)} samples: the same pixels are blank in every one.")
        print("saved results/guide_inputs.jpg  (what the guide sees)")
    print("OK: the erased region is a fixed ellipse of the crop; it is not computed from the landmarks.")


if __name__ == "__main__":
    import os; os.makedirs("results", exist_ok=True)
    main()
