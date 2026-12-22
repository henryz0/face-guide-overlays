"""Small helpers used by the notebooks (finding folders, running scripts and showing their output)."""
import glob, os, shutil, subprocess, sys

ON_KAGGLE = os.path.exists("/kaggle/input")
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def find_repo(repo_url="https://github.com/USERNAME/face-guide-overlays", start=None):
    """Folder that holds evaluate.py: here, one level up, a Kaggle input, or (needs internet) a fresh git clone."""
    cands = [start or os.getcwd(), os.path.join(start or os.getcwd(), ".."), os.environ.get("FACEGUIDE_REPO", "")]
    for pat in ("/kaggle/input/*", "/kaggle/input/*/*", "/kaggle/input/*/*/*", "/kaggle/input/*/*/*/*"):
        cands += glob.glob(pat)
    for c in cands:
        if c and os.path.exists(os.path.join(c, "evaluate.py")) and os.path.exists(os.path.join(c, "common.py")):
            return os.path.abspath(c)
    dest = os.path.join(os.getcwd(), "face-guide-overlays")
    if not os.path.exists(dest):
        print("repo not found next to the notebook; cloning", repo_url)
        subprocess.check_call(["git", "clone", "--depth", "1", repo_url, dest])
    return dest


def setup_work(repo, work):
    """Copy the code (and shipped tolerances) into a writable working folder.
    Safe to run twice: if `repo` already is the working folder, nothing is copied."""
    os.makedirs(work, exist_ok=True)
    if os.path.realpath(repo) == os.path.realpath(work):
        return work
    for f in glob.glob(os.path.join(repo, "*.py")):
        shutil.copy(f, work)
    shutil.copytree(os.path.join(repo, "tolerances"), os.path.join(work, "tolerances"), dirs_exist_ok=True)
    if os.path.isdir(os.path.join(repo, "models")):
        shutil.copytree(os.path.join(repo, "models"), os.path.join(work, "models"), dirs_exist_ok=True)
    return work


def find_dir(name=None, has_file=None, roots=None, maxdepth=5):
    """First folder called `name` (or containing the file `has_file`) under the given roots (default /kaggle/input)."""
    roots = roots or (["/kaggle/input"] if ON_KAGGLE else [])
    for root in roots:
        if not os.path.isdir(root):
            continue
        base = root.rstrip("/").count("/")
        for d, subs, files in os.walk(root):
            depth = d.count("/") - base
            if (name and os.path.basename(d) == name) or (has_file and has_file in files):
                return d
            if depth >= maxdepth:
                subs[:] = []
    return None


def find_sketch_dirs(extra=()):
    """Folders of your own sketches: $SKETCH_DIRS (colon separated), `extra`, or (on Kaggle) any input folder whose name
    mentions sketch/heads and that holds images directly. Datasets of the benchmark data are skipped."""
    out = [d for d in os.environ.get("SKETCH_DIRS", "").split(":") if d] + list(extra)
    if ON_KAGGLE:
        for d, subs, files in os.walk("/kaggle/input"):
            low = d.lower()
            if any(k in low for k in ("fs2k", "aflw", "300w", "face-guide", "faceguide")) or d.count("/") - 2 >= 6:
                subs[:] = []
                continue
            n = os.path.basename(low)
            if ("sketch" in n or "heads" in n) and any(f.lower().endswith(IMG_EXT) for f in files):
                out.append(d)
    return [d for d in dict.fromkeys(out) if os.path.isdir(d) and any(f.lower().endswith(IMG_EXT) for f in os.listdir(d))]


def run(cmd, cwd=None, check=True):
    """Run a shell command and stream its output into the notebook. Raises if it fails (unless check=False)."""
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    p.wait()
    if check and p.returncode:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}")
    return p.returncode


def show(paths, width=900):
    from IPython.display import Image, display
    for p in paths:
        if os.path.exists(p):
            print(p)
            display(Image(filename=p, width=width))
