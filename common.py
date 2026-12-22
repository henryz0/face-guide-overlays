"""Shared core: landmarks, crops, sketch synthesis, visibility, the network, inference."""
import os
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

SIZE = 256
PCT = 1.6 / SIZE * 100            # crop pixels -> % of head size
NAMES = ["eyeL_outer", "eyeL_inner", "eyeR_inner", "eyeR_outer", "nose", "mouthL", "mouthR", "chin"]
NPTS = len(NAMES)
IDX68 = [36, 39, 42, 45, 30, 48, 54, 8]
FEATURES = {"left_eye": [0, 1], "right_eye": [2, 3], "nose": [4], "mouth": [5, 6], "chin": [7]}
MOVABLE = ["left_eye", "right_eye", "mouth"]
# "left/right" = left/right in the IMAGE.  Convention everywhere: positive yaw = nose points to image right.
# Far side = the side the nose points to.  Heuristic angles (deg) beyond which far-side points are hidden.
HIDE_AT = {"eye_inner": 50.0, "eye_outer": 65.0, "mouth": 75.0}
FAR = {"right": dict(inner=2, outer=3, mouth=6), "left": dict(inner=1, outer=0, mouth=5)}


# ---------------------------------------------------------------- geometry
def head_box(jaw):
    """jaw: (N,2) outline points only. Returns (cx, cy, head_size); crop side = 1.6 * head_size."""
    lo, hi = jaw.min(0), jaw.max(0)
    w, h = hi - lo
    return float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2 - 0.25 * h), float(max(w, h))


def crop_matrix(box, angle=0.0, scale=1.0, shift=(0.0, 0.0)):
    cx, cy, hs = box
    s = SIZE / (1.6 * hs) * scale
    M = cv2.getRotationMatrix2D((cx, cy), angle, s)
    M[0, 2] += SIZE / 2 - cx + shift[0] * SIZE
    M[1, 2] += SIZE / 2 - cy + shift[1] * SIZE
    return M


def warp(gray, M, border=cv2.BORDER_REPLICATE):
    return cv2.warpAffine(gray, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=border, borderValue=255)


def tf(pts, M):
    return pts @ M[:, :2].T + M[:, 2]


def visibility(yaw, th=HIDE_AT):
    """1 = drawn/visible, 0 = hidden by the turn of the head. Far side hides first."""
    v = np.ones(NPTS, np.float32)
    f = FAR["right" if yaw > 0 else "left"]
    a = abs(yaw)
    if a > th["eye_inner"]: v[f["inner"]] = 0
    if a > th["eye_outer"]: v[f["outer"]] = 0
    if a > th["mouth"]: v[f["mouth"]] = 0
    return v


def angle_name(yaw, pitch):
    if abs(pitch) > 15: return "tilted_up_or_down"
    if abs(yaw) > 30: return "turned"
    return "frontal"


YAW_BINS = [0, 15, 30, 45, 60, 75, 91]


def yaw_bin(yaw):
    a = abs(yaw)
    for i in range(len(YAW_BINS) - 1):
        if YAW_BINS[i] <= a < YAW_BINS[i + 1]:
            return i
    return len(YAW_BINS) - 2


def yaw_bin_label(i):
    return f"{YAW_BINS[i]}-{min(YAW_BINS[i+1], 90)}"


# ---------------------------------------------------------------- sketch synthesis
def xdog(gray, sigma=0.8, k=1.6, tau=0.98, eps=-0.1, phi=10.0):
    g = gray.astype(np.float32) / 255.0
    d = cv2.GaussianBlur(g, (0, 0), sigma) - tau * cv2.GaussianBlur(g, (0, 0), sigma * k)
    d = d * 100.0
    out = np.where(d >= eps, 1.0, 1.0 + np.tanh(phi * (d - eps)))
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def sketchify(gray, train=True):
    """White paper, dark lines."""
    if train and random.random() < 0.5:
        blur = cv2.GaussianBlur(gray, (0, 0), random.uniform(0.8, 2.0))
        lo = random.randint(20, 60)
        return 255 - cv2.Canny(blur, lo, lo * random.randint(2, 3))
    if train:
        return xdog(gray, sigma=random.uniform(0.6, 1.4), tau=random.uniform(0.95, 0.99))
    return xdog(gray)


def blank_background(img):
    """White out everything outside a soft ellipse around the head (real sketches have blank paper)."""
    m = np.zeros((SIZE, SIZE), np.uint8)
    cv2.ellipse(m, (SIZE // 2 + random.randint(-6, 6), SIZE // 2 + random.randint(-6, 6)),
                (int(SIZE * random.uniform(0.36, 0.46)), int(SIZE * random.uniform(0.40, 0.50))),
                0, 0, 360, 255, -1)
    m = cv2.GaussianBlur(m, (0, 0), 6).astype(np.float32) / 255
    return (255 - (255 - img.astype(np.float32)) * m).astype(np.uint8)


def hand_drawn(img, pts):
    """Wobble, thickness, broken strokes, noise. pts move with the wobble."""
    amp = random.uniform(0, 3.0)
    dx = cv2.GaussianBlur(np.random.uniform(-1, 1, (SIZE, SIZE)).astype(np.float32), (0, 0), 8)
    dy = cv2.GaussianBlur(np.random.uniform(-1, 1, (SIZE, SIZE)).astype(np.float32), (0, 0), 8)
    dx *= amp / (np.abs(dx).max() + 1e-6)
    dy *= amp / (np.abs(dy).max() + 1e-6)
    gx, gy = np.meshgrid(np.arange(SIZE, dtype=np.float32), np.arange(SIZE, dtype=np.float32))
    img = cv2.remap(img, gx + dx, gy + dy, cv2.INTER_LINEAR, borderValue=255)
    ij = np.clip(pts.round().astype(int), 0, SIZE - 1)
    pts = pts - np.stack([dx[ij[:, 1], ij[:, 0]], dy[ij[:, 1], ij[:, 0]]], 1)
    r = random.random()
    if r < 0.3:
        img = cv2.erode(img, np.ones((2, 2), np.uint8))
    elif r < 0.4:
        img = cv2.dilate(img, np.ones((2, 2), np.uint8))
    for _ in range(random.randint(0, 25)):
        cv2.circle(img, (random.randrange(SIZE), random.randrange(SIZE)), random.randint(2, 6), 255, -1)
    noise = np.random.normal(0, random.uniform(0, 8), img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8), pts


def clean_real(gray):
    """Flatten lighting of a scanned/photographed drawing."""
    bg = cv2.GaussianBlur(gray, (0, 0), 15)
    return cv2.divide(gray, np.maximum(bg, 1), scale=255)


def shift_feature(img, pts, name, delta):
    """Cut a drawn feature and paste it elsewhere (delta in crop pixels)."""
    idx = FEATURES[name]
    p = pts[idx]
    c = p.mean(0)
    half_w = max(np.ptp(p[:, 0]) / 2 + 8, 16)
    half_h = max(np.ptp(p[:, 1]) / 2 + 8, 11)
    mask = np.zeros(img.shape, np.uint8)
    cv2.ellipse(mask, (int(c[0]), int(c[1])), (int(half_w), int(half_h)), 0, 0, 360, 255, -1)
    T = np.float32([[1, 0, delta[0]], [0, 1, delta[1]]])
    patch = cv2.warpAffine(np.where(mask > 0, img, 255).astype(np.uint8), T, (SIZE, SIZE), borderValue=255)
    out = img.copy()
    out[mask > 0] = 255
    out = np.minimum(out, patch)
    new = pts.copy()
    new[idx] += delta
    return out, new


def erase_center(img, jitter=False):
    """Guide input: blank a FIXED region of the crop (never derived from the labels, so its shape leaks nothing)."""
    cx, cy, ax, ay = 0.5, 0.55, 0.29, 0.26
    if jitter:
        cx += random.uniform(-.02, .02); cy += random.uniform(-.02, .02)
        ax *= random.uniform(.93, 1.07); ay *= random.uniform(.93, 1.07)
    out = img.copy()
    cv2.ellipse(out, (int(cx * SIZE), int(cy * SIZE)), (int(ax * SIZE), int(ay * SIZE)), 0, 0, 360, 255, -1)
    return out


# ---------------------------------------------------------------- network
class FaceNet(nn.Module):
    """ResNet + upsampling heatmaps with soft-argmax.
    Outputs: xy (B,8,2) in [0,1] crop fractions; vis (B,8) logits (is the point visible, not hidden by the turn);
    pose (B,2) = yaw, pitch in units of 90 degrees."""
    def __init__(self, arch="resnet34", pretrained=True):
        super().__init__()
        r = getattr(torchvision.models, arch)(weights="DEFAULT" if pretrained else None)
        self.body = nn.Sequential(*list(r.children())[:-2])
        c = r.fc.in_features
        layers, cc = [], c
        for _ in range(3):
            layers += [nn.ConvTranspose2d(cc, 256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU()]
            cc = 256
        self.up = nn.Sequential(*layers, nn.Conv2d(256, NPTS, 1))
        self.vis, self.pose = nn.Linear(c, NPTS), nn.Linear(c, 2)

    def forward(self, x):
        f = self.body(x)
        h = self.up(f)
        B, N, H, W = h.shape
        p = h.flatten(2).float().softmax(-1).view(B, N, H, W)
        xs = (torch.arange(W, device=x.device) + 0.5) / W
        ys = (torch.arange(H, device=x.device) + 0.5) / H
        xy = torch.stack([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1)
        g = f.mean((2, 3)).float()
        return {"xy": xy, "vis": self.vis(g), "pose": self.pose(g)}


def loss_fn(out, xy, vis, pose, hidden_w=0.5):
    """Heatmap coordinate loss (hidden points count less), visibility, pose."""
    w = vis + (1 - vis) * hidden_w
    e = F.smooth_l1_loss(out["xy"], xy, beta=0.02, reduction="none").sum(-1)
    l_xy = (e * w).sum() / w.sum()
    l_vis = F.binary_cross_entropy_with_logits(out["vis"].float(), vis)
    l_pose = F.smooth_l1_loss(out["pose"].float(), pose, beta=0.05)
    return 50 * l_xy + 0.3 * l_vis + 5 * l_pose, (l_xy.item(), l_vis.item(), l_pose.item())


def to_gpu(u8, dev):
    """uint8 (B,H,W) or (B,1,H,W) -> normalised 3-channel float."""
    x = u8.to(dev, non_blocking=True).float()
    if x.dim() == 3:
        x = x[:, None]
    return ((x / 255.0 - 0.5) / 0.25).expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)


def load_model(path, dev):
    if not os.path.exists(path):        # also look in <code folder>/models/
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", os.path.basename(path))
        if os.path.exists(alt):
            path = alt
        else:
            raise FileNotFoundError(f"{path} not found. Put guide.pt / detector.pt in the working folder or in models/ "
                                    "(python get_weights.py downloads them).")
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = FaceNet(ck["arch"], pretrained=False)
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()


@torch.no_grad()
def infer(G, D, imgs, dev, bs=64):
    """imgs: list of 256x256 uint8 sketches. Returns one dict per image (positions in crop pixels):
    g_xy/d_xy (8,2), g_vis/d_vis (8,) probabilities that the point is visible, g_pose/d_pose (yaw,pitch) deg."""
    out = []
    for i in range(0, len(imgs), bs):
        ch = imgs[i:i + bs]
        t = torch.from_numpy(np.stack(ch))
        te = torch.from_numpy(np.stack([erase_center(c) for c in ch]))
        od, og = D(to_gpu(t, dev)), G(to_gpu(te, dev))
        for j in range(len(ch)):
            r = {}
            for k, o in (("d", od), ("g", og)):
                r[k + "_xy"] = o["xy"][j].cpu().numpy() * SIZE
                r[k + "_vis"] = torch.sigmoid(o["vis"][j]).cpu().numpy()
                r[k + "_pose"] = o["pose"][j].cpu().numpy() * 90.0
            out.append(r)
    return out


def predicted_yaw(r):
    return float((r["g_pose"][0] + r["d_pose"][0]) / 2)
