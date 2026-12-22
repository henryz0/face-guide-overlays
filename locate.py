"""Find the head in a sketch with an off-the-shelf face finder. No guessing: if no finder works the image is reported as NOT FOUND.

Order: MediaPipe (uses its jaw outline) -> dlib -> OpenCV. You can always give the jaw yourself:
(x_left, y_left, x_chin, y_chin, x_right, y_right) = outline at eye level on each side, and the chin.
"""
import cv2, numpy as np
from common import clean_real, head_box

PAD = 0.2
_MP, _DEAD = {}, set()


class NotFound(Exception):
    pass


def pad_page(gray):
    p = int(PAD * max(gray.shape))
    return cv2.copyMakeBorder(gray, p, p, p, p, cv2.BORDER_CONSTANT, value=int(np.median(gray))), p


def by_mediapipe(gray):
    from baselines import MediaPipe
    if "mp" not in _MP:
        _MP["mp"] = MediaPipe()
    r = _MP["mp"](cv2.cvtColor(clean_real(gray), cv2.COLOR_GRAY2BGR))
    return None if r is None else head_box(np.asarray(r[1]))


def by_dlib(gray):
    import dlib
    if "dlib" not in _MP:
        _MP["dlib"] = dlib.get_frontal_face_detector()
    g = clean_real(gray)
    f = 1200.0 / max(g.shape)
    small = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    for up in (1, 2):
        rects = _MP["dlib"](small, up)
        if len(rects):
            r = max(rects, key=lambda r: r.area())
            return ((r.left() + r.right()) / 2 / f, (r.top() + r.bottom()) / 2 / f, 1.1 * r.width() / f)
    return None


def by_haar(gray):
    c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if c.empty():
        raise RuntimeError("cascade file missing")
    g = cv2.equalizeHist(clean_real(gray))
    faces = c.detectMultiScale(g, 1.1, 4, minSize=(int(0.08 * min(g.shape)),) * 2)
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return (x + w / 2.0, y + h / 2.0, 1.1 * float(w))


FINDERS = [("mediapipe", by_mediapipe), ("dlib", by_dlib), ("opencv", by_haar)]


def find_head(gray):
    short = min(gray.shape)
    for name, fn in FINDERS:
        if name in _DEAD:
            continue
        try:
            box = fn(gray)
        except Exception as e:
            _DEAD.add(name)
            print(f"  ({name} unavailable: {type(e).__name__}; skipping it from now on)")
            continue
        if box is not None and 0.08 * short < box[2] < 0.9 * short:
            return tuple(float(v) for v in box), name
    raise NotFound("no face finder found a head")


def prepare(gray, jaw=None):
    """Pad the page, then get the head box. Returns (padded gray, box, method). Raises NotFound."""
    gray, p = pad_page(gray)
    if jaw is not None:
        return gray, head_box(np.array(jaw, float).reshape(3, 2) + p), "manual jaw"
    box, method = find_head(gray)
    return gray, box, method


def save_preview(gray, box, method, path):
    """Green square = exactly what the models will see."""
    cx, cy, hs = box
    half = 0.8 * hs
    v = cv2.cvtColor(clean_real(gray), cv2.COLOR_GRAY2BGR)
    t = max(2, int(0.004 * max(v.shape)))
    cv2.rectangle(v, (int(cx - half), int(cy - half)), (int(cx + half), int(cy + half)), (0, 200, 0), t)
    cv2.putText(v, f"head found by: {method}", (10, 10 + 8 * t), 0, 0.0013 * max(v.shape), (0, 0, 220), t)
    cv2.imwrite(path, v)
