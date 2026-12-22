"""Calibrate tolerances, then measure everything. Writes results/results.md, tolerance.json, figures.

python evaluate.py --aflw <AFLW2000-3D dir>     (the dir is only needed the first time, to build cache_aflw.npz)
Optional real sketches: --calib data/calib.json --test data/test.json   (from prepare_fs2k.py)
"""
import argparse, json, os, random
import cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, torch
from common import *
from data import *
from overlay import BANDS, band_of, feature_states, draw

SHIFTS = [0.10, 0.15, 0.20]                # fraction of head size
BAND_NAMES = ["0-30", "30-60", "60-90"]
NO_TOL = {"tol": {f: [1e9] * 3 for f in FEATURES}}


# ---------------------------------------------------------------- helpers
def nme(a, b):                              # per-point error, % of head size
    return np.linalg.norm(a - b, axis=-1) * PCT


def boot(x, n=1000):
    x = np.asarray(x, float)
    if len(x) < 3:
        return (np.nan, np.nan)
    m = np.random.RandomState(0).choice(x, (n, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fmt(x, ci=True):
    x = np.asarray(x, float)
    if len(x) == 0:
        return "-"
    if not ci or len(x) < 3:
        return f"{x.mean():.2f}"
    lo, hi = boot(x)
    return f"{x.mean():.2f} [{lo:.2f}, {hi:.2f}]"


def table(title, header, rows, note=""):
    s = f"\n## {title}\n\n" + (note + "\n\n" if note else "")
    s += "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    return s + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows)


def make_aflw(ca, idx, loose=False):
    out = dict(img=[], gt=[], vis=[], yaw=[], pitch=[])
    for k in idx:
        p68 = ca["p68"][k].astype(np.float64)
        box = head_box(p68[:17])
        M = crop_matrix(box, 0, 0.8, (0.05, -0.05)) if loose else crop_matrix(box)
        gray = cv2.imread(str(ca["jpg"][k]), cv2.IMREAD_GRAYSCALE)
        out["img"].append(sketchify(warp(gray, M), False))
        out["gt"].append(tf(p68[IDX68], M))
        out["vis"].append(visibility(float(ca["pose"][k, 1])))
        out["yaw"].append(float(ca["pose"][k, 1])); out["pitch"].append(float(ca["pose"][k, 0]))
    return {k: (np.array(v) if k != "img" else v) for k, v in out.items()}


def load_real(path):
    for r in json.load(open(path)):
        gray = cv2.imread(r["sketch"], cv2.IMREAD_GRAYSCALE)
        M = crop_matrix(r["box"])
        yield r["id"], warp(clean_real(gray), M, cv2.BORDER_CONSTANT), tf(np.array(r["points"]), M)


def disagreements(res):
    """per image: {feature: (pct, hidden)} using the guide's own visibility call; also predicted yaw."""
    out = []
    for r in res:
        st = feature_states(r, NO_TOL)
        out.append(({f: (s["pct"], s["hidden"]) for f, s in st.items()}, predicted_yaw(r)))
    return out


def tile_sheet(tiles, labels, cols, size=300):
    tiles = [cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA) for t in tiles]
    for t, l in zip(tiles, labels):
        cv2.putText(t, l, (4, size - 6), 0, 0.45, (200, 0, 0), 1, cv2.LINE_AA)
    while len(tiles) % cols:
        tiles.append(np.full((size, size, 3), 255, np.uint8))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w300", help="not needed (kept for old commands)"); ap.add_argument("--aflw", help="AFLW2000-3D folder (only needed to build cache_aflw.npz)")
    ap.add_argument("--calib", default="data/calib.json"); ap.add_argument("--test", default="data/test.json")
    ap.add_argument("--guide", default="guide.pt"); ap.add_argument("--detector", default="detector.pt")
    ap.add_argument("--n-inject", type=int, default=500, help="images used for the shifted-feature tests")
    ap.add_argument("--fail-penalty", type=float, default=100.0)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--relax", type=float, default=None, help="use this relaxation instead of the automatic one")
    a = ap.parse_args()
    random.seed(0); np.random.seed(0)
    os.makedirs("results", exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    G, D = load_model(a.guide, dev), load_model(a.detector, dev)
    if not os.path.exists("cache_aflw.npz"):
        if not a.aflw:
            ap.error("cache_aflw.npz not found here: pass --aflw <AFLW2000-3D folder> so it can be built (about a minute)")
        build_aflw_cache(a.aflw, ".")
    ca = load_cache("cache_aflw.npz")
    sp = aflw_split(ca)
    md = "# Results\n"
    have_fs2k = os.path.exists(a.calib) and os.path.exists(a.test)

    # ------------------------------------------------ 1. tolerance from AFLW calibration sketches
    cal = make_aflw(ca, sp["calib"])
    dis = disagreements(infer(G, D, cal["img"], dev))
    raw, cnt = {}, {}
    for f in FEATURES:
        allv = [d[f][0] for d, y in dis if not d[f][1]] or [d[f][0] for d, y in dis]
        raw[f] = []
        for b in range(3):
            v = [d[f][0] for d, y in dis if not d[f][1] and band_of(y) == b]
            cnt[(f, b)] = len(v)
            raw[f].append(float(np.percentile(v, 90)) if len(v) >= 15 else float(np.percentile(allv, 90)))
    relax = 1.25
    fs_note = "no FS2K files: fixed relaxation 1.25"
    if have_fs2k:
        fdis = []
        for _, img, _ in load_real(a.calib):
            fdis += disagreements(infer(G, D, [img], dev))
        ratios = []
        for f in FEATURES:
            v = [d[f][0] for d, y in fdis if not d[f][1]]
            if len(v) >= 15:
                ratios.append(np.percentile(v, 90) / max(raw[f][0], 1e-3))
        relax = float(np.clip(np.mean(ratios), 1.1, 2.0)) if ratios else 1.25
        fs_note = (f"FS2K real sketches disagree {np.mean(ratios):.2f}x as much as synthetic ones at frontal angles; "
                   f"relaxation used = {relax:.2f} (limited to 1.1-2.0)")
    if a.relax is not None:
        relax = a.relax
        fs_note += f" OVERRIDDEN: relaxation set by hand to {relax:.2f}"
    tol = {"bands": BANDS, "relax": relax, "raw": raw, "tol": {f: [round(v * relax, 2) for v in raw[f]] for f in FEATURES}}
    json.dump(tol, open("results/tolerance.json", "w"), indent=1)
    md += table("Tolerance (guide-vs-detector gap allowed before a feature is flagged, % of head size)",
                ["feature"] + [f"turn {n} deg" for n in BAND_NAMES] + ["calibration images per band"],
                [[f] + [f"{tol['tol'][f][b]:.1f}" for b in range(3)] + ["/".join(str(cnt[(f, b)]) for b in range(3))] for f in FEATURES],
                f"90th percentile of the disagreement on the {len(sp['calib'])} AFLW calibration sketches, per feature and per band of the "
                f"model's own yaw estimate, times a relaxation factor because synthetic sketches are cleaner than real drawings. {fs_note}.")

    # ------------------------------------------------ 2. AFLW test: accuracy by angle
    T = make_aflw(ca, sp["test"])
    template = np.mean(make_aflw(ca, sp["calib"])["gt"], 0)
    tests = {"standard crop": T, "loose crop (head 20% smaller, shifted)": make_aflw(ca, sp["test"], loose=True)}
    R = {}
    for name, X in tests.items():
        res = infer(G, D, X["img"], dev)
        gd = np.stack([r["d_xy"] for r in res]); gg = np.stack([r["g_xy"] for r in res])
        vv = X["vis"] > 0.5
        e = {"d": nme(gd, X["gt"]), "g": nme(gg, X["gt"]), "t": nme(np.broadcast_to(template, X["gt"].shape), X["gt"])}
        R[name] = dict(res=res, e=e, vv=vv, gd=gd, gg=gg)
    X, rr = T, R["standard crop"]
    e, vv, res = rr["e"], rr["vv"], rr["res"]
    vis_vis = lambda E, m: np.array([E[i][vv[i]].mean() for i in np.where(m)[0]])   # per-image mean over visible points
    allp = lambda E, m: E[m].mean(1)
    yb = np.array([yaw_bin(y) for y in X["yaw"]])
    rows = []
    for b in range(len(YAW_BINS) - 1):
        m = yb == b
        if m.sum() == 0:
            continue
        idx = np.where(m)[0]
        gva = np.array([((res[i]["g_vis"] > .5) == vv[i]).mean() for i in idx])
        yerr = np.array([abs(res[i]["d_pose"][0] - X["yaw"][i]) for i in idx])
        rows.append([yaw_bin_label(b), m.sum(), fmt(vis_vis(e["d"], m)), fmt(vis_vis(e["g"], m)), fmt(vis_vis(e["t"], m)),
                     fmt(allp(e["d"], m), False), fmt(allp(e["g"], m), False), f"{100*gva.mean():.0f}%", f"{yerr.mean():.1f}"])
    for lab, m in (("tilted up/down (pitch over 15)", np.abs(X["pitch"]) > 15), ("ALL", np.ones(len(yb), bool))):
        idx = np.where(m)[0]
        if len(idx) == 0:
            continue
        gva = np.array([((res[i]["g_vis"] > .5) == vv[i]).mean() for i in idx])
        yerr = np.array([abs(res[i]["d_pose"][0] - X["yaw"][i]) for i in idx])
        rows.append([lab, m.sum(), fmt(vis_vis(e["d"], m)), fmt(vis_vis(e["g"], m)), fmt(vis_vis(e["t"], m)),
                     fmt(allp(e["d"], m), False), fmt(allp(e["g"], m), False), f"{100*gva.mean():.0f}%", f"{yerr.mean():.1f}"])
    md += table(f"ANGLE ANALYSIS: held-out AFLW2000-3D test sketches (N = {len(yb)}, true 3D labels)",
                ["turn angle (deg)", "n", "detector NME, visible pts [95% CI]", "guide NME, visible pts [95% CI]", "average-face template",
                 "detector, all 8 pts", "guide, all 8 pts", "guide visible/hidden accuracy", "yaw error (deg)"], rows,
                "NME = mean point error as % of head size. 'visible pts' skips points hidden by the turn; 'all 8 pts' includes them "
                "(the models predict where hidden points would be). The template is one fixed average layout, ignoring the angle: "
                "a guide that does not beat it at large angles has not learned the angle. Bands with few images have wide intervals.")
    fr, tu = yb <= 1, np.abs(X["yaw"]) > 30
    gap = lambda E: (vis_vis(E, tu).mean(), vis_vis(E, fr).mean())
    md += table("Frontal vs turned gap (original goal: a small gap)", ["model", "frontal (<30), NME", "turned (>30), NME", "ratio turned/frontal"],
                [[n, f"{gap(e[k])[1]:.2f}", f"{gap(e[k])[0]:.2f}", f"{gap(e[k])[0]/gap(e[k])[1]:.2f}x"] for n, k in
                 (("detector", "d"), ("guide", "g"), ("average-face template", "t"))])
    low, high = np.abs(X["yaw"]) < 30, np.abs(X["yaw"]) >= 30
    lm_rows = []
    for i, nme_name in enumerate(NAMES):
        f = lambda E, m: np.mean([E[j, i] for j in np.where(m)[0] if vv[j, i]]) if any(vv[j, i] for j in np.where(m)[0]) else np.nan
        lm_rows.append([nme_name, f"{f(e['d'], low):.2f}", f"{f(e['d'], high):.2f}", f"{f(e['g'], low):.2f}", f"{f(e['g'], high):.2f}"])
    md += table("Per landmark (visible points only)", ["point", "detector, turn under 30", "detector, turn 30+", "guide, turn under 30", "guide, turn 30+"], lm_rows)
    # hidden handling
    hid = ~vv
    if hid.any():
        gh = np.array([(res[i]["g_vis"][j] < .5) for i, j in zip(*np.where(hid))])
        gv = np.array([(res[i]["g_vis"][j] > .5) for i, j in zip(*np.where(vv))])
        md += f"\nHidden-point handling (guide): {100*gh.mean():.0f}% of the {hid.sum()} truly hidden points were called hidden; {100*gv.mean():.0f}% of the {vv.sum()} visible points were called visible.\n"
    rows = []
    for name, rr2 in R.items():
        E, V = rr2["e"], rr2["vv"]
        rows.append([name] + [f"{np.mean([E['d'][i][V[i]].mean() for i in range(len(V)) if band_of(X['yaw'][i]) == b]):.2f} / "
                              f"{np.mean([E['g'][i][V[i]].mean() for i in range(len(V)) if band_of(X['yaw'][i]) == b]):.2f}" for b in range(3)])
    md += table("Sensitivity to the head crop: detector / guide NME on visible points", ["crop"] + [f"turn {n} deg" for n in BAND_NAMES], rows,
                "A real face finder will not give the exact training crop.")

    # plot
    plt.figure(figsize=(7, 4))
    xs = np.arange(len(YAW_BINS) - 1)
    for k, lab in (("d", "detector"), ("g", "guide"), ("t", "average-face template")):
        ys, lo, hi = [], [], []
        for b in xs:
            v = vis_vis(e[k], yb == b) if (yb == b).sum() else np.array([np.nan])
            ys.append(v.mean()); l, h = boot(v); lo.append(ys[-1] - l); hi.append(h - ys[-1])
        plt.errorbar(xs, ys, [np.nan_to_num(lo), np.nan_to_num(hi)], marker="o", label=lab, capsize=3)
    plt.xticks(xs, [yaw_bin_label(b) for b in xs]); plt.xlabel("head turn |yaw| (deg)"); plt.ylabel("NME % head size (visible pts)")
    plt.title("AFLW2000-3D test sketches, by angle"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig("results/nme_by_yaw.png", dpi=140); plt.close()

    # ------------------------------------------------ 3. shifted-feature test on AFLW (by angle)
    sel = np.arange(len(X["img"]))[:: max(1, len(X["img"]) // a.n_inject)][: a.n_inject]
    hits, falses = {}, {}
    for i in sel:
        batch, meta = [X["img"][i]], [None]
        for f in MOVABLE:
            if not all(X["vis"][i][FEATURES[f]] > .5):
                continue
            for s in SHIFTS:
                th = random.uniform(0, 2 * np.pi)
                bad, _ = shift_feature(X["img"][i], X["gt"][i], f, np.array([np.cos(th), np.sin(th)]) * s * SIZE / 1.6)
                batch.append(bad); meta.append((f, s))
        out = infer(G, D, batch, dev)
        b = band_of(predicted_yaw(out[0]))
        st0 = feature_states(out[0], tol)
        for f, s0 in st0.items():
            if not s0["hidden"]:
                falses.setdefault(b, []).append(s0["flag"])
        for r, mt in zip(out[1:], meta[1:]):
            s1 = feature_states(r, tol)[mt[0]]
            hits.setdefault((b, mt[1]), []).append(bool(s1["flag"]))
    rows = []
    for b in range(3):
        rows.append([BAND_NAMES[b], len(falses.get(b, []))] + [f"{100*np.mean(hits[(b, s)]):.0f}% (n={len(hits[(b, s)])})" if (b, s) in hits else "-" for s in SHIFTS]
                    + [f"{100*np.mean(falses[b]):.1f}%" if b in falses else "-"])
    md += table("Shifted-feature test on AFLW test sketches, by angle (eye or mouth moved by a share of head size)",
                ["turn angle (deg)", "unmodified features checked"] + [f"detected at {int(s*100)}% shift" for s in SHIFTS] + ["false flags (unmodified)"], rows,
                "Tolerance as calibrated above. Only features the guide calls visible can be flagged.")

    # ------------------------------------------------ 4. real FS2K sketches
    fs_rows = []
    if have_fs2k:
        items = list(load_real(a.test))
        base = {}
        if not a.no_baselines:
            from baselines import Dlib, MediaPipe
            for nm, cls in (("MediaPipe", MediaPipe), ("dlib", Dlib)):
                try:
                    base[nm] = cls()
                except Exception as e:      # e.g. no internet to download the model: skip that baseline
                    print(f"WARNING: baseline {nm} unavailable ({type(e).__name__}: {e}); skipping it")
        methods = ["Ours (detector)", "Ours (guide)"] + list(base)
        err = {m: [] for m in methods}
        infs = infer(G, D, [x[1] for x in items], dev)
        for (sid, img, gt), r in zip(items, infs):
            err["Ours (detector)"].append(float(nme(r["d_xy"], gt).mean()))
            err["Ours (guide)"].append(float(nme(r["g_xy"], gt).mean()))
            big = cv2.cvtColor(cv2.resize(img, (512, 512)), cv2.COLOR_GRAY2BGR)
            for nm, fn in base.items():
                q = fn(big)
                err[nm].append(None if q is None else float(nme(q[0] / 2, gt).mean()))
        N = len(items)
        rows = []
        for m in methods:
            ok = [i for i, v in enumerate(err[m]) if v is not None]
            alls = [a.fail_penalty if v is None else v for v in err[m]]
            rows.append([m, f"{np.mean(alls):.2f}", f"{100*len(ok)/N:.1f}%", f"{np.mean([err[m][i] for i in ok]):.2f}",
                         f"{np.mean([err['Ours (detector)'][i] for i in ok]):.2f}"])
        md += table(f"Real hand-drawn sketches (FS2K test, N = {N}); labels come from MediaPipe run on the paired photo",
                    ["method", f"NME (miss = {a.fail_penalty:.0f})", "detection rate", "NME on its detected faces", "our detector on same faces"], rows)
        if base:
            best_all = min(float(r[1]) for r in rows[2:])
            md += f"\nRelative NME reduction vs best baseline (with miss penalty): {100*(1-float(rows[0][1])/best_all):.1f}%\n"
            for r in rows[2:]:
                md += f"On faces {r[0]} detected: {100*(1-float(r[4])/float(r[3])):.1f}% reduction\n"
        # shifted features on real sketches
        h2, f2 = {}, []
        sub = list(range(0, N, max(1, N // a.n_inject)))[: a.n_inject]
        for i in sub:
            sid, img, gt = items[i]
            batch, meta = [img], [None]
            for f in MOVABLE:
                for s in SHIFTS:
                    th = random.uniform(0, 2 * np.pi)
                    bad, _ = shift_feature(img, gt, f, np.array([np.cos(th), np.sin(th)]) * s * SIZE / 1.6)
                    batch.append(bad); meta.append((f, s))
            out = infer(G, D, batch, dev)
            f2 += [s0["flag"] for s0 in feature_states(out[0], tol).values() if not s0["hidden"]]
            for r, mt in zip(out[1:], meta[1:]):
                h2.setdefault(mt[1], []).append(bool(feature_states(r, tol)[mt[0]]["flag"]))
        md += table(f"Shifted-feature test on real FS2K sketches (N = {len(sub)})", ["shift", "detected"],
                    [[f"{int(s*100)}%", f"{100*np.mean(h2[s]):.1f}%"] for s in SHIFTS] + [["false flags (unmodified)", f"{100*np.mean(f2):.1f}%"]],
                    "Project goal: at least 80% of shifts over 10% detected with under 10% false flags.")
        # gallery
        pick = list(range(0, N, max(1, N // 12)))[:12] + list(np.argsort(err["Ours (detector)"])[-6:])
        tiles = [draw(items[i][1], infs[i], tol, gt=items[i][2], scale=2) for i in pick]
        cv2.imwrite("results/gallery_fs2k.jpg", tile_sheet(tiles, [f"{items[i][0]} det {err['Ours (detector)'][i]:.1f}%" for i in pick], 6))

    # ------------------------------------------------ 5. AFLW gallery: every angle band + worst cases
    pick = []
    rng = np.random.RandomState(0)
    for b in range(len(YAW_BINS) - 1):
        ii = np.where(yb == b)[0]
        pick += list(rng.choice(ii, min(4, len(ii)), replace=False))
    worst = np.argsort([e["d"][i][vv[i]].mean() for i in range(len(vv))])[-8:]
    pick += [i for i in worst if i not in pick]
    tiles = [draw(X["img"][i], res[i], tol, gt=X["gt"][i], scale=2) for i in pick]
    labs = [f"yaw {X['yaw'][i]:+.0f}  det {e['d'][i][vv[i]].mean():.1f}%" for i in pick]
    cv2.imwrite("results/gallery_aflw.jpg", tile_sheet(tiles, labs, 4))

    md += ("\n## Files\n\nresults/tolerance.json, nme_by_yaw.png, gallery_aflw.jpg (4 sketches per angle band, then the worst 8; green = true points), "
           "gallery_fs2k.jpg, training_curves.png, guide_inputs.jpg\n")
    open("results/results.md", "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
