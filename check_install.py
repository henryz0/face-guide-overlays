"""Quick self-check: python check_install.py   (about 10 seconds; says what works and what is missing)"""
import importlib, os, sys
ok = True
for m in ("torch", "torchvision", "cv2", "numpy", "scipy", "matplotlib", "pandas"):
    try:
        mod = importlib.import_module(m)
        print(f"  ok   {m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        ok = False; print(f"  MISSING {m}: {e}")
for m in ("mediapipe", "dlib", "gdown"):
    try:
        importlib.import_module(m); print(f"  ok   {m} (optional)")
    except Exception as e:
        print(f"  --   {m} not installed (optional: head finding / baselines / weight download): {e}")
import torch
print("  GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU works, just slower)")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import numpy as np
    from common import load_model, infer, SIZE
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    G, D = load_model("guide.pt", dev), load_model("detector.pt", dev)
    r = infer(G, D, [np.full((SIZE, SIZE), 255, np.uint8)], dev)[0]
    print("  ok   guide.pt and detector.pt load and run; output shapes", r["g_xy"].shape, r["d_xy"].shape)
except FileNotFoundError as e:
    ok = False; print("  MISSING trained models:", e)
except Exception as e:
    ok = False; print("  PROBLEM loading the models:", type(e).__name__, e)
print("ALL GOOD" if ok else "see the lines marked MISSING/PROBLEM above")
