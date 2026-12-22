"""Redraw a sketch with flagged features moved to where the guide puts them (a before/after picture).

python correct.py sketch.jpg -o fixed [--jaw ...] [--all] [--strength 1.0]
Hidden features are never moved; the chin is flagged but never moved. Moves are plain translations of the
ink inside a soft oval around the feature - an image edit, not a model.
"""
import argparse
import cv2, numpy as np, torch
from common import *
from overlay import feature_states, draw, load_tol

MOVE = ["left_eye", "right_eye", "nose", "mouth"]


def feature_mask(name, pts, k, shape):
    c = pts.mean(0).copy()
    w = np.ptp(pts[:, 0]) / 2
    if name in ("left_eye", "right_eye"):
        hw, hh, c[1] = w + 5 * k, 14 * k, c[1] - 4 * k
    elif name == "mouth":
        hw, hh = w + 4 * k, 9 * k
    else:
        hw, hh, c[1] = 18 * k, 20 * k, c[1] - 9 * k
    m = np.zeros(shape, np.float32)
    cv2.ellipse(m, (int(c[0]), int(c[1])), (int(max(hw, 3)), int(max(hh, 3))), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(m, (0, 0), max(1.0, 2 * k))


def move_features(gray, M, states, names, strength=1.0):
    """gray: padded page the crop M was taken from. states: output of feature_states."""
    Minv = cv2.invertAffineTransform(M)
    k = 1.0 / float(np.hypot(M[0, 0], M[1, 0]))
    ink = 255.0 - clean_real(gray).astype(np.float32)
    ink[ink < 20] = 0
    for f in names:
        s = states[f]
        if s["hidden"]:
            continue
        pd, pg = tf(s["dpos"][None], Minv)[0], tf(s["gpos"][None], Minv)[0]
        delta = (pg - pd) * strength
        m = feature_mask(f, tf(s["dpts"], Minv), k, ink.shape)
        T = np.float32([[1, 0, delta[0]], [0, 1, delta[1]]])
        moved = cv2.warpAffine(ink * m, T, ink.shape[::-1], flags=cv2.INTER_LINEAR)
        ink = np.maximum(ink * (1 - m), moved)
    return (255 - np.clip(ink, 0, 255)).astype(np.uint8)


def side_by_side(before, after, text_after):
    side = np.hstack([before, np.full((before.shape[0], 6), 128, np.uint8), after])
    side = cv2.cvtColor(side, cv2.COLOR_GRAY2BGR)
    cv2.putText(side, "yours", (8, 22), 0, 0.7, (0, 0, 200), 2)
    cv2.putText(side, text_after, (before.shape[1] + 14, 22), 0, 0.7, (0, 0, 200), 2)
    return side


def main():
    from locate import prepare, save_preview, NotFound
    ap = argparse.ArgumentParser()
    ap.add_argument("sketch"); ap.add_argument("-o", "--out", default="fixed")
    ap.add_argument("--jaw", type=float, nargs=6)
    ap.add_argument("--all", action="store_true"); ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--guide", default="guide.pt"); ap.add_argument("--detector", default="detector.pt")
    ap.add_argument("--tol", help="tolerance json (default: results/tolerance.json, else tolerances/tolerance_relax1.0.json)")
    a = ap.parse_args()
    gray = cv2.imread(a.sketch, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit(f"Cannot read {a.sketch}")
    try:
        gray, box, method = prepare(gray, a.jaw)
    except NotFound:
        raise SystemExit("No head found. Pass --jaw x_left y_left x_chin y_chin x_right y_right")
    save_preview(gray, box, method, a.out + "_crop.png")
    M = crop_matrix(box)
    img = warp(clean_real(gray), M, cv2.BORDER_CONSTANT)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r = infer(load_model(a.guide, dev), load_model(a.detector, dev), [img], dev)[0]
    tol = load_tol(a.tol)
    st = feature_states(r, tol)
    names = [f for f in MOVE if not st[f]["hidden"] and (a.all or st[f]["flag"])]
    fixed = move_features(gray, M, st, names, a.strength)
    cv2.imwrite(a.out + "_compare.png", side_by_side(clean_real(gray), fixed, "moved: " + (", ".join(names) or "nothing")))
    cv2.imwrite(a.out + "_corrected.png", fixed)
    cv2.imwrite(a.out + "_overlay.png", draw(img, r, tol))
    print("moved:", names or "nothing", "->", a.out + "_compare.png")


if __name__ == "__main__":
    main()
