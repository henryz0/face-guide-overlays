"""Get the trained models (guide.pt and detector.pt).

Order: already in the working folder or in models/  ->  a local zip (--zip)  ->  download from Google Drive.
    python get_weights.py                 # puts guide.pt and detector.pt into models/
    python get_weights.py --out .         # ... or into the current folder
    python get_weights.py --zip weights.zip

The Drive file is a zip holding the two .pt files (any names starting with guide / detector are accepted).
If the download fails (Drive quota, no internet), download the zip by hand from the link below, unzip, and put the
two files in models/ named guide.pt and detector.pt.
"""
import argparse, glob, os, shutil, subprocess, sys, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVE_ID = os.environ.get("FACEGUIDE_WEIGHTS_ID", "1be92X0ne0hGbKbA4qqNPqNIFEsOkRV2r")
DRIVE_URL = f"https://drive.google.com/file/d/{DRIVE_ID}/view"


def _have(folder):
    return all(os.path.exists(os.path.join(folder, n)) for n in ("guide.pt", "detector.pt"))


def _from_zip(zpath, out):
    tmp = os.path.join(out, "_weights_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(tmp)
    for role in ("guide", "detector"):
        hits = [p for p in glob.glob(f"{tmp}/**/{role}*.pt", recursive=True) if "__MACOSX" not in p and not os.path.basename(p).startswith("._")]
        if not hits:
            raise FileNotFoundError(f"no {role}*.pt inside {zpath}")
        shutil.copy(hits[0], os.path.join(out, f"{role}.pt"))
    shutil.rmtree(tmp, ignore_errors=True)


def ensure_weights(out=None, zip_path=None, verbose=True):
    """Make sure out/guide.pt and out/detector.pt exist; returns out."""
    out = out or os.path.join(HERE, "models")
    os.makedirs(out, exist_ok=True)
    if _have(out):
        if verbose: print("weights already in", out)
        return out
    for folder in (os.path.join(HERE, "models"), os.getcwd()):          # models already put there by hand
        if _have(folder):
            for n in ("guide.pt", "detector.pt"):
                if os.path.abspath(folder) != os.path.abspath(out):
                    shutil.copy(os.path.join(folder, n), os.path.join(out, n))
            if verbose: print("weights copied from", folder)
            return out
    zip_path = zip_path or os.environ.get("FACEGUIDE_WEIGHTS_ZIP")
    if not zip_path:
        try:
            import gdown
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
            import gdown
        zip_path = os.path.join(out, "weights.zip")
        if verbose: print("downloading the trained models from Google Drive ...")
        try:
            got = gdown.download(id=DRIVE_ID, output=zip_path, quiet=not verbose)
        except Exception as e:
            got = None
            print("download error:", e)
        if not got or not os.path.exists(zip_path) or os.path.getsize(zip_path) < 10**6:
            raise RuntimeError("Could not download the trained models.\n"
                               f"Download the zip by hand from {DRIVE_URL}, unzip it and put the two files in {out} "
                               "named guide.pt and detector.pt.")
    _from_zip(zip_path, out)
    if verbose: print("weights ready in", out, {n: os.path.getsize(os.path.join(out, n)) // 10**6 for n in ("guide.pt", "detector.pt")}, "MB")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="folder for guide.pt / detector.pt (default: models/ next to this file)")
    ap.add_argument("--zip", help="use this local zip instead of downloading")
    a = ap.parse_args()
    ensure_weights(a.out, a.zip)
