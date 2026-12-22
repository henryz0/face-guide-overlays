"""Train guide AND detector together from the same synthetic sketches, for a fixed amount of time.

python train.py --w300 <300W-LP dir> --aflw <AFLW2000-3D dir> --hours 3
python train.py ... --smoke        (a ~3 minute test of the whole pipeline)
"""
import argparse, json, os, time
import numpy as np, torch
from torch.utils.data import DataLoader
from common import *
from data import *


@torch.no_grad()
def validate(G, D, dl, dev):
    acc = {m: {"nv": [], "na": [], "va": [], "ya": []} for m in "gd"}
    for xd, xg, yd, yg, vis, pose in dl:
        for m, net, x, y in (("g", G, xg, yg), ("d", D, xd, yd)):
            o = net(to_gpu(x, dev))
            e = (o["xy"].cpu() - y).norm(dim=-1) * PCT * SIZE            # % of head size, (B,8)
            a = acc[m]
            a["nv"].append((e * vis).sum(1) / vis.sum(1)); a["na"].append(e.mean(1))
            a["va"].append(((o["vis"].cpu() > 0).float() == vis).float().mean(1))
            a["ya"].append((o["pose"][:, 0].cpu() - pose[:, 0]).abs() * 90)
    return {m: {"nme_vis": torch.cat(a["nv"]).mean().item(), "nme_all": torch.cat(a["na"]).mean().item(),
                "vis_acc": torch.cat(a["va"]).mean().item(), "yaw_mae": torch.cat(a["ya"]).mean().item()}
            for m, a in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w300", required=True, help="300W-LP folder (contains AFW, HELEN, ..., landmarks)")
    ap.add_argument("--aflw", required=True, help="AFLW2000-3D folder")
    ap.add_argument("--max-originals", type=int, default=None, help="use only this many of the 61,225 original 300W-LP images (plus their flips)")
    ap.add_argument("--hours", type=float, default=3.0, help="training time budget")
    ap.add_argument("--steps", type=int, default=None, help="train for this many steps instead of a time budget")
    ap.add_argument("--eval-every", type=float, default=900, help="seconds between validations")
    ap.add_argument("--angle-boost", type=float, default=1.0, help="(optional) extra sampling weight for |yaw|>30")
    ap.add_argument("--hidden-weight", type=float, default=0.5, help="loss weight of hidden points")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--arch", default="resnet34")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    c3, ca = get_caches(a.w300, a.aflw, max_orig=a.max_originals)
    sp = aflw_split(ca)
    json.dump({k: v.tolist() for k, v in sp.items()}, open("results/aflw_split.json", "w"))
    n = len(c3["jpg"])
    print(f"300W-LP: {n} training images ({int(c3['flip'].sum())} of them flipped copies)")
    print(f"AFLW2000-3D: val {len(sp['val'])} (pick checkpoint) | calib {len(sp['calib'])} (tolerance) | test {len(sp['test'])} (untouched)")

    idx = np.arange(n)
    if a.smoke:
        a.hours, a.eval_every = 0.04, 45
        idx = np.random.RandomState(0).permutation(n)[:300]
    ds = Faces(c3, idx, True)
    dl_train = DataLoader(ds, a.batch, sampler=InfSampler(len(ds)), num_workers=a.workers, worker_init_fn=worker_init,
                          pin_memory=True, persistent_workers=a.workers > 0,
                          prefetch_factor=4 if a.workers else None, drop_last=True)
    va = sp["val"][:60] if a.smoke else sp["val"]
    dl_val = DataLoader(Faces(ca, va, False), 64, num_workers=min(2, a.workers))

    G = FaceNet(a.arch, not a.no_pretrained).to(dev).to(memory_format=torch.channels_last)
    D = FaceNet(a.arch, not a.no_pretrained).to(dev).to(memory_format=torch.channels_last)
    oG, oD = (torch.optim.AdamW(m.parameters(), a.lr, weight_decay=1e-4) for m in (G, D))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    T = a.hours * 3600
    elapsed0, best, log, step = 0.0, {"g": 1e9, "d": 1e9}, [], 0
    if a.resume and os.path.exists("state_last.pt"):
        st = torch.load("state_last.pt", map_location=dev, weights_only=False)
        G.load_state_dict(st["G"]); D.load_state_dict(st["D"]); oG.load_state_dict(st["oG"]); oD.load_state_dict(st["oD"])
        elapsed0, best, log, step = st["elapsed"], st["best"], st["log"], st["step"]
        print(f"resumed at {elapsed0/3600:.2f} h")

    def lr_at(f):                       # warm-up 2%, then cosine down to 1% over the budget (f = share used, 0..1)
        return a.lr * (f / 0.02 if f < 0.02 else 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * min(1, (f - 0.02) / 0.98))))

    t0, last_eval, run = time.time(), time.time(), [0.0, 0.0, 0]
    print(f"training for {a.steps} steps" if a.steps else f"training for {a.hours} h", f"with {a.workers} workers, batch {a.batch}", flush=True)
    for xd, xg, yd, yg, vis, pose in dl_train:
        t = elapsed0 + time.time() - t0
        frac = step / a.steps if a.steps else t / T
        for o in (oG, oD):
            for g in o.param_groups: g["lr"] = lr_at(min(frac, 1.0))
        xd, xg = to_gpu(xd, dev), to_gpu(xg, dev)
        yd, yg, vis, pose = (v.to(dev) for v in (yd, yg, vis, pose))
        G.train(); D.train()
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            od, og = D(xd), G(xg)
        ld, _ = loss_fn(od, yd, vis, pose, a.hidden_weight)
        lg, _ = loss_fn(og, yg, vis, pose, a.hidden_weight)
        for o in (oG, oD): o.zero_grad(set_to_none=True)
        scaler.scale(ld + lg).backward()
        scaler.step(oD); scaler.step(oG); scaler.update()
        run[0] += lg.item(); run[1] += ld.item(); run[2] += 1; step += 1
        finished = step >= a.steps if a.steps else t > T
        if time.time() - last_eval > a.eval_every or finished:
            last_eval = time.time()
            G.eval(); D.eval()
            v = validate(G, D, dl_val, dev)
            rec = {"hours": t / 3600, "step": step, "train_loss_guide": run[0] / run[2],
                   "train_loss_detector": run[1] / run[2], "val": v}
            log.append(rec)
            print(f"[{t/3600:.2f} h, step {step}, {step*a.batch/max(1, time.time()-t0):.0f} img/s] "
                  f"loss g {rec['train_loss_guide']:.3f} d {rec['train_loss_detector']:.3f} | AFLW val NME (visible pts): "
                  f"guide {v['g']['nme_vis']:.2f}%  detector {v['d']['nme_vis']:.2f}%  "
                  f"(all pts: {v['g']['nme_all']:.2f}/{v['d']['nme_all']:.2f}, visibility acc {v['d']['vis_acc']*100:.0f}%, yaw err {v['d']['yaw_mae']:.1f} deg)",
                  flush=True)
            run = [0.0, 0.0, 0]
            for m, net, nm in (("g", G, "guide"), ("d", D, "detector")):
                s = v[m]["nme_vis"]
                if s < best[m]:
                    best[m] = s
                    torch.save({"model": net.state_dict(), "arch": a.arch, "nme": s}, f"{nm}.pt")
            torch.save({"G": G.state_dict(), "D": D.state_dict(), "oG": oG.state_dict(), "oD": oD.state_dict(),
                        "elapsed": t, "best": best, "log": log, "step": step}, "state_last.pt")
            json.dump(log, open("results/train_log.json", "w"), indent=1)
            if finished:
                break
    print(f"done. best AFLW-val NME (visible points): guide {best['g']:.2f}%  detector {best['d']:.2f}%  -> guide.pt, detector.pt")
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        h = [r["hours"] for r in log]
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
        ax[0].plot(h, [r["train_loss_guide"] for r in log], label="guide"); ax[0].plot(h, [r["train_loss_detector"] for r in log], label="detector")
        ax[0].set_title("training loss"); ax[0].set_xlabel("hours"); ax[0].legend()
        ax[1].plot(h, [r["val"]["g"]["nme_vis"] for r in log], label="guide"); ax[1].plot(h, [r["val"]["d"]["nme_vis"] for r in log], label="detector")
        ax[1].set_title("AFLW validation NME (% head size)"); ax[1].set_xlabel("hours"); ax[1].legend()
        plt.tight_layout(); plt.savefig("results/training_curves.png", dpi=120)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
