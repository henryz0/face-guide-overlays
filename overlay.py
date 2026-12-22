"""Guide + detector -> per-feature verdicts, and the overlay picture.

Verdict per feature (left_eye, right_eye, nose, mouth, chin):
  hidden  - the guide says the head's turn hides it: nothing is drawn or compared
  ok      - the drawn feature is within tolerance of the guide
  FLAG    - farther than the tolerance: red arrow from where you drew it to where the guide puts it
"""
import argparse, json, os
import cv2, numpy as np, torch
from common import *

BANDS = [0, 30, 60, 90.01]            # tolerance bands (degrees of predicted |yaw|)
DEFAULT_TOL = 8.0
HID = 0.5                             # visibility probability below this = hidden


def band_of(yaw):
    a = abs(yaw)
    return max(0, min(len(BANDS) - 2, int(np.searchsorted(BANDS, a, side="right") - 1)))


def load_tol(path=None):
    """Tolerances: the file given, else results/tolerance.json (written by evaluate.py), else the shipped
    tolerances/tolerance_relax1.0.json, else a flat 8%."""
    if path:
        if not os.path.exists(path):
            raise FileNotFoundError(f"tolerance file {path} not found")
        print("tolerances from", path)
        return json.load(open(path))
    here = os.path.dirname(os.path.abspath(__file__))
    for p in ("results/tolerance.json", os.path.join(here, "tolerances", "tolerance_relax1.0.json")):
        if os.path.exists(p):
            print("tolerances from", p)
            return json.load(open(p))
    print("NOTE: no tolerance file found (run evaluate.py); using a flat 8% tolerance")
    return {"tol": {f: [DEFAULT_TOL] * 3 for f in FEATURES}}


def feature_states(r, tol):
    """-> {feature: dict(hidden, v (px, drawn->guide is -v), pct, tol, flag, gpos, dpos)} for one inference result."""
    yaw = predicted_yaw(r)
    b = band_of(yaw)
    out = {}
    for f, idx in FEATURES.items():
        vis = r["g_vis"][idx] > HID
        if not vis.any():
            out[f] = dict(hidden=True, flag=False, pct=0.0, tol=0.0, v=np.zeros(2), gpos=None, dpos=None, dpts=None)
            continue
        idx = np.array(idx)[vis]
        g, d = r["g_xy"][idx].mean(0), r["d_xy"][idx].mean(0)
        v = d - g
        pct = float(np.linalg.norm(v) * PCT)
        t = float(tol["tol"][f][b])
        out[f] = dict(hidden=False, flag=pct > t, pct=pct, tol=t, v=v, gpos=g, dpos=d, dpts=r["d_xy"][idx])
    return out


def draw(img, r, tol, gt=None, scale=3, title=None):
    """Blue + = guide, light-blue disc = tolerance, orange dot = detector (what was drawn), red arrow = move this."""
    st = feature_states(r, tol)
    W = SIZE * scale
    layer = np.full((W, W, 3), 255, np.uint8)
    for f, s in st.items():
        if not s["hidden"]:
            c = s["gpos"] * scale
            cv2.circle(layer, (int(c[0]), int(c[1])), int(s["tol"] / PCT * scale), (245, 225, 200), -1, cv2.LINE_AA)
    big = cv2.cvtColor(cv2.resize(img, (W, W)), cv2.COLOR_GRAY2BGR)
    out = (layer.astype(np.float32) * big / 255).astype(np.uint8)
    gv, dv = r["g_vis"] > HID, r["d_vis"] > HID
    if gt is not None:
        for x, y in gt * scale:
            cv2.circle(out, (int(x), int(y)), 4, (0, 170, 0), -1, cv2.LINE_AA)
    for i, (x, y) in enumerate(r["g_xy"] * scale):
        if gv[i]:
            cv2.drawMarker(out, (int(x), int(y)), (200, 100, 0), cv2.MARKER_CROSS, 16, 2)
    notes, hidden = [], []
    for f, s in st.items():
        if s["hidden"]:
            hidden.append(f.replace("_", " "))
        elif s["flag"]:
            a = s["dpos"] * scale
            b = s["gpos"] * scale
            cv2.arrowedLine(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 0, 230), 3, cv2.LINE_AA, tipLength=0.25)
            notes.append(f"{f.replace('_', ' ')}: {s['pct']:.0f}% off (limit {s['tol']:.0f}%)")
    for i, (x, y) in enumerate(r["d_xy"] * scale):
        if gv[i]:      # show the detector point only where the guide says the feature is visible
            cv2.circle(out, (int(x), int(y)), 8, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(out, (int(x), int(y)), 6, (0, 150, 255), -1, cv2.LINE_AA)
    y0 = 24
    if title:
        cv2.putText(out, title, (10, y0), 0, 0.55, (60, 60, 60), 1, cv2.LINE_AA); y0 += 24
    cv2.putText(out, f"head turn ~{predicted_yaw(r):+.0f} deg", (10, y0), 0, 0.55, (60, 60, 60), 1, cv2.LINE_AA); y0 += 24
    for t in (notes or ["all visible features within tolerance"]):
        cv2.putText(out, t, (10, y0), 0, 0.6, (0, 0, 200), 2, cv2.LINE_AA); y0 += 24
    for h in hidden:
        cv2.putText(out, f"{h}: hidden by the angle", (10, y0), 0, 0.6, (120, 120, 120), 2, cv2.LINE_AA); y0 += 24
    cv2.putText(out, "blue + guide | orange dot = what you drew | red arrow = move" + (" | green = truth" if gt is not None else ""),
                (10, W - 12), 0, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
    return out


def main():
    from locate import prepare, save_preview, NotFound
    ap = argparse.ArgumentParser()
    ap.add_argument("sketch"); ap.add_argument("-o", "--out", default="overlay.png")
    ap.add_argument("--jaw", type=float, nargs=6)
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
    save_preview(gray, box, method, a.out.rsplit(".", 1)[0] + "_crop.png")
    img = warp(clean_real(gray), crop_matrix(box), cv2.BORDER_CONSTANT)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r = infer(load_model(a.guide, dev), load_model(a.detector, dev), [img], dev)[0]
    cv2.imwrite(a.out, draw(img, r, load_tol(a.tol)))
    print("head found by", method, "->", a.out)


if __name__ == "__main__":
    main()
