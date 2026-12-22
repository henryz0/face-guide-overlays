"""Run the models on YOUR collection of sketches: overlays, a table, angle analysis, and before/after corrections.

python demo.py --dir /path/to/sketches --out demo_out [--correct 12] [--jaw-json jaws.json]
jaws.json (optional): {"file.png": [x_left, y_left, x_chin, y_chin, x_right, y_right]} to place a head by hand.
"""
import argparse, csv, glob, json, os
import cv2, numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
from overlay import BANDS, band_of, draw, feature_states, load_tol
from locate import NotFound, prepare, save_preview
from correct import move_features, MOVE

BAND_NAMES = ["0-30", "30-60", "60-90"]


def sheet(tiles, labels, colors, cols=5, size=340):
    out = []
    for t, l, c in zip(tiles, labels, colors):
        t = cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 0), (size - 1, 22), (255, 255, 255), -1)
        cv2.putText(t, l, (4, 16), 0, 0.45, c, 1, cv2.LINE_AA)
        out.append(t)
    while len(out) % cols:
        out.append(np.full((size, size, 3), 255, np.uint8))
    return np.vstack([np.hstack(out[i:i + cols]) for i in range(0, len(out), cols)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--out", default="demo_out")
    ap.add_argument("--correct", type=int, default=12, help="how many flagged sketches get a before/after picture")
    ap.add_argument("--jaw-json"); ap.add_argument("--all-features", action="store_true", help="in before/after, move every visible feature")
    ap.add_argument("--guide", default="guide.pt"); ap.add_argument("--detector", default="detector.pt")
    ap.add_argument("--tol", help="tolerance json (default: results/tolerance.json, else tolerances/tolerance_relax1.0.json)")
    a = ap.parse_args()
    for d in ("overlays", "crops", "corrections"):
        os.makedirs(f"{a.out}/{d}", exist_ok=True)
    jaws = json.load(open(a.jaw_json)) if a.jaw_json else {}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    G, D = load_model(a.guide, dev), load_model(a.detector, dev)
    tol = load_tol(a.tol)
    paths = sorted(p for p in glob.glob(f"{a.dir}/*") if p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")))
    print(f"{len(paths)} images in {a.dir}")

    found, rows = [], []
    for p in paths:
        name = os.path.basename(p)
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        try:
            pg, box, method = prepare(gray, jaws.get(name))
        except NotFound:
            rows.append({"image": name, "head found by": "NOT FOUND"}); continue
        save_preview(pg, box, method, f"{a.out}/crops/{os.path.splitext(name)[0]}.png")
        M = crop_matrix(box)
        found.append(dict(name=name, page=pg, M=M, img=warp(clean_real(pg), M, cv2.BORDER_CONSTANT), method=method))
    infs = infer(G, D, [f["img"] for f in found], dev) if found else []

    tiles, labels, colors, pts = [], [], [], []
    for f, r in zip(found, infs):
        st = feature_states(r, tol)
        yaw = predicted_yaw(r)
        f["r"], f["st"], f["yaw"] = r, st, yaw
        flagged = [k for k, s in st.items() if s["flag"]]
        hidden = [k for k, s in st.items() if s["hidden"]]
        row = {"image": f["name"], "head found by": f["method"], "predicted turn (deg)": round(yaw), "predicted tilt (deg)": round(float(r["d_pose"][1]))}
        for k, s in st.items():
            row[k] = "hidden" if s["hidden"] else f"{s['pct']:.1f} (limit {s['tol']:.1f})" + (" FLAG" if s["flag"] else "")
        row["flagged"] = len(flagged); row["hidden"] = len(hidden)
        row["verdict"] = "all visible features within tolerance" if not flagged else "FLAG: " + ", ".join(flagged)
        rows.append(row)
        ov = draw(f["img"], r, tol, scale=3)
        cv2.imwrite(f"{a.out}/overlays/{os.path.splitext(f['name'])[0]}.png", ov)
        f["ov"] = ov
        tiles.append(draw(f["img"], r, tol, scale=2))
        labels.append(f"{f['name'][:22]} yaw{yaw:+.0f} " + ("OK" if not flagged else "FLAG " + ",".join(x.split('_')[0][:3] for x in flagged)))
        colors.append((0, 130, 0) if not flagged else (0, 0, 200))
    if tiles:
        cv2.imwrite(f"{a.out}/all_overlays.png", sheet(tiles, labels, colors))

    cols = ["image", "head found by", "predicted turn (deg)", "predicted tilt (deg)"] + list(FEATURES) + ["flagged", "hidden", "verdict"]
    with open(f"{a.out}/results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore", restval="-"); w.writeheader(); w.writerows(rows)

    # ---- angle analysis (no labels needed): how often is each feature flagged / hidden at each predicted angle?
    md = f"# Demo results: {len(paths)} images, {len(found)} with a head found\n\n"
    methods = {}
    for r in rows: methods[r["head found by"]] = methods.get(r["head found by"], 0) + 1
    md += "Head found by: " + ", ".join(f"{k} {v}" for k, v in methods.items()) + "\n\n"
    if found:
        md += "| predicted turn (deg) | images | features flagged | features compared | features hidden by the angle | images with no flags |\n|---|---|---|---|---|---|\n"
        for b in range(3):
            fs = [f for f in found if band_of(f["yaw"]) == b]
            if not fs: continue
            fl = sum(s["flag"] for f in fs for s in f["st"].values())
            hd = sum(s["hidden"] for f in fs for s in f["st"].values())
            tot = sum(not s["hidden"] for f in fs for s in f["st"].values())
            ok = sum(not any(s["flag"] for s in f["st"].values()) for f in fs)
            md += f"| {BAND_NAMES[b]} | {len(fs)} | {fl} | {tot} | {hd} | {ok} |\n"
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for k in FEATURES:
            xs = [abs(f["yaw"]) for f in found if not f["st"][k]["hidden"]]
            ys = [f["st"][k]["pct"] / f["st"][k]["tol"] for f in found if not f["st"][k]["hidden"]]
            ax[0].scatter(xs, ys, label=k, s=22, alpha=.8)
        ax[0].axhline(1, color="r", ls="--"); ax[0].set_xlabel("predicted head turn (deg)"); ax[0].set_ylabel("gap / tolerance  (above 1 = flagged)")
        ax[0].set_title("how far each feature is from the guide, by angle"); ax[0].legend(fontsize=7); ax[0].set_yscale("log")
        counts = np.array([[sum(s["flag"] for f in found if band_of(f["yaw"]) == b for s in f["st"].values()),
                            sum(s["hidden"] for f in found if band_of(f["yaw"]) == b for s in f["st"].values()),
                            sum((not s["flag"]) and (not s["hidden"]) for f in found if band_of(f["yaw"]) == b for s in f["st"].values())] for b in range(3)])
        for j, (lab, c) in enumerate(zip(["flagged", "hidden by angle", "within tolerance"], ["tab:red", "tab:gray", "tab:green"])):
            ax[1].bar(np.arange(3) + (j - 1) * 0.27, counts[:, j], 0.27, label=lab, color=c)
        ax[1].set_xticks(range(3)); ax[1].set_xticklabels(BAND_NAMES); ax[1].set_xlabel("predicted head turn (deg)"); ax[1].set_ylabel("features"); ax[1].legend()
        plt.tight_layout(); plt.savefig(f"{a.out}/analysis_by_angle.png", dpi=120); plt.close()

        # ---- before / after
        cand = [f for f in found if any(f["st"][k]["flag"] and k in MOVE for k in f["st"])]
        cand += [f for f in found if f not in cand] if a.all_features else []
        panels = []
        for f in cand[: a.correct]:
            names = [k for k in MOVE if not f["st"][k]["hidden"] and (a.all_features or f["st"][k]["flag"])]
            fixed = move_features(f["page"], f["M"], f["st"], names)
            after = cv2.cvtColor(warp(fixed, f["M"], cv2.BORDER_CONSTANT), cv2.COLOR_GRAY2BGR)
            before = cv2.cvtColor(f["img"], cv2.COLOR_GRAY2BGR)
            R = lambda im: cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA if im.shape[0] > 512 else cv2.INTER_CUBIC)
            ov = cv2.resize(f["ov"], (512, 512), interpolation=cv2.INTER_AREA)
            panel = np.hstack([R(before), ov, R(after)])
            cv2.putText(panel, "yours", (8, 500), 0, 0.7, (0, 0, 200), 2)
            cv2.putText(panel, "what the models think", (520, 500), 0, 0.7, (0, 0, 200), 2)
            cv2.putText(panel, "moved: " + ", ".join(names), (1032, 500), 0, 0.7, (0, 0, 200), 2)
            cv2.imwrite(f"{a.out}/corrections/{os.path.splitext(f['name'])[0]}_before_after.png", panel)
            panels.append(panel)
        if panels:
            cv2.imwrite(f"{a.out}/corrections.jpg", np.vstack([cv2.resize(p, (1152, 384)) for p in panels]))
        md += f"\nBefore/after pictures made for {len(panels)} of {len(cand)} sketches with a movable flagged feature. Moves are plain translations of the ink around the feature (an image edit), never applied to hidden features or the chin.\n"
    open(f"{a.out}/summary.md", "w").write(md)
    print(md)
    print(f"\nfiles in {a.out}/: all_overlays.png, results.csv, analysis_by_angle.png, corrections.jpg, overlays/, crops/, corrections/, summary.md")


if __name__ == "__main__":
    main()
