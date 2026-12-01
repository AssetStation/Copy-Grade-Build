import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import cv2
import numpy as np
from PIL import Image, ImageOps

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def load_image_bgr_and_alpha(path, max_input_dim=4096):
    """Load an image Unicode-safely via PIL, respecting EXIF orientation, downscaling extreme images if needed, and preserving alpha."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")

    # Set safety limit on PIL Image decompression bomb (120M pixels)
    Image.MAX_IMAGE_PIXELS = 120_000_000

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        w, h = im.size
        longest = max(w, h)
        if max_input_dim and longest > max_input_dim:
            scale = max_input_dim / float(longest)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
        if has_alpha:
            rgba = im.convert("RGBA")
            arr = np.array(rgba, dtype=np.uint8)
            bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
            alpha = arr[:, :, 3]
            return bgr, alpha
        rgb = im.convert("RGB")
        arr = np.array(rgb, dtype=np.uint8)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return bgr, None


def save_image_bgr(path, bgr, alpha=None):
    """Save BGR image (preserving optional alpha channel) Unicode-safely via PIL."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    ext = os.path.splitext(path)[1].lower()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if alpha is not None and ext in (".png", ".webp", ".tif", ".tiff"):
        rgba = np.dstack([rgb, alpha])
        Image.fromarray(rgba, mode="RGBA").save(path)
        return

    out_im = Image.fromarray(rgb, mode="RGB")
    if ext in (".jpg", ".jpeg"):
        out_im.save(path, quality=95, subsampling=0)
    else:
        out_im.save(path)


def resize_max_dim(img_bgr, max_dim):
    if not max_dim or max_dim <= 0:
        return img_bgr
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img_bgr
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def bgr_to_lab_float(img_bgr):
    img_f = np.clip(img_bgr.astype(np.float32) / 255.0, 0.0, 1.0)
    return cv2.cvtColor(img_f, cv2.COLOR_BGR2Lab)


def mkl_matrix(cov_src, cov_ref, eps=1e-4):
    """Closed-form Monge-Kantorovich Linear optimal transport 3x3 matrix between 3D Gaussians."""
    vals_s, vecs_s = np.linalg.eigh(cov_src + eps * np.eye(3))
    vals_s = np.maximum(vals_s, eps)
    cov_s_half = vecs_s @ np.diag(np.sqrt(vals_s)) @ vecs_s.T
    cov_s_inv_half = vecs_s @ np.diag(1.0 / np.sqrt(vals_s)) @ vecs_s.T

    mid = cov_s_half @ cov_ref @ cov_s_half
    vals_m, vecs_m = np.linalg.eigh(mid + eps * np.eye(3))
    vals_m = np.maximum(vals_m, eps)
    mid_half = vecs_m @ np.diag(np.sqrt(vals_m)) @ vecs_m.T

    return cov_s_inv_half @ mid_half @ cov_s_inv_half


def smooth_1d_gaussian(arr, sigma=4.0):
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(arr, radius, mode="edge")
    return np.convolve(pad, k, mode="valid")


def smooth_3d_lut_grid(lut_grid, sigma=1.35):
    """Separable 3D Gaussian smoothing of LUT displacement (LUT - Identity) to guarantee smooth gradients."""
    if sigma <= 0.05:
        return np.clip(lut_grid, 0.0, 1.0)

    size = lut_grid.shape[0]
    vals = np.linspace(0.0, 1.0, size, dtype=np.float32)
    b_g, g_g, r_g = np.meshgrid(vals, vals, vals, indexing="ij")
    identity = np.stack([r_g, g_g, b_g], axis=-1)
    delta = lut_grid - identity

    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()

    for axis in (0, 1, 2):
        pad_width = [(0, 0)] * 4
        pad_width[axis] = (radius, radius)
        padded = np.pad(delta, pad_width, mode="edge")
        out = np.zeros_like(delta)
        for i, w in enumerate(k):
            sl = [slice(None)] * 4
            sl[axis] = slice(i, i + size)
            out += w * padded[tuple(sl)]
        delta = out

    return np.clip(identity + delta, 0.0, 1.0)


def fit_regularized_ot_lut(
    ref_lab_flat,
    tgt_lab_flat,
    lut_size=33,
    style_strength=0.85,
    tone_match=0.45,
    preserve_luminance=False,
    lut_sigma=1.35,
    seed=42,
):
    """
    Hybrid Color Transfer LUT Solver:
    1. Warm-start with Monge-Kantorovich Linear (MKL) 3D covariance OT in CIELAB.
    2. Refine with slope-clamped, smoothed Sliced OT to capture split-toning & S-curves.
    3. Evaluate onto a 3D RGB LUT lattice and Gaussian-smooth the displacement field.
    """
    effective_tone = float(np.clip(tone_match, 0.0, 1.0))
    if preserve_luminance:
        effective_tone = min(effective_tone, 0.25)
    effective_style = float(np.clip(style_strength, 0.0, 1.5))

    rng = np.random.default_rng(seed)
    n_samples = 16000
    idx_r = rng.choice(len(ref_lab_flat), size=min(n_samples, len(ref_lab_flat)), replace=len(ref_lab_flat) < 256)
    idx_t = rng.choice(len(tgt_lab_flat), size=min(n_samples, len(tgt_lab_flat)), replace=len(tgt_lab_flat) < 256)

    r_pts = ref_lab_flat[idx_r].astype(np.float32, copy=True)
    t_pts_orig = tgt_lab_flat[idx_t].astype(np.float32, copy=True)

    # Step 1: MKL warm-start
    mu_r = r_pts.mean(axis=0)
    mu_t = t_pts_orig.mean(axis=0)
    cov_r = np.cov(r_pts, rowvar=False)
    cov_t = np.cov(t_pts_orig, rowvar=False)
    T_mkl = mkl_matrix(cov_t, cov_r).astype(np.float32)

    t_pts = (t_pts_orig - mu_t) @ T_mkl.T + mu_r

    # Step 2: Slope-clamped Sliced OT refinement
    q_grid = np.linspace(0.0, 1.0, 256)
    steps = []
    n_iters = 15
    alpha = 0.55

    for _ in range(n_iters):
        q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        q_mat = q_mat.astype(np.float32)
        r_proj = r_pts @ q_mat
        t_proj = t_pts @ q_mat
        step_luts = []

        for ch in range(3):
            t_q = np.quantile(t_proj[:, ch], q_grid).astype(np.float32)
            r_q = np.quantile(r_proj[:, ch], q_grid).astype(np.float32)
            r_q_smooth = smooth_1d_gaussian(r_q, sigma=4.0)
            t_q = np.maximum.accumulate(t_q)

            max_step = 2.2 * np.maximum(np.diff(t_q), 1e-4)
            diffs = np.clip(np.diff(r_q_smooth), -max_step, max_step)
            r_q_clamped = np.concatenate([[r_q_smooth[0]], r_q_smooth[0] + np.cumsum(diffs)]).astype(np.float32)

            mapped = np.interp(t_proj[:, ch], t_q, r_q_clamped)
            t_proj[:, ch] = t_proj[:, ch] + alpha * (mapped - t_proj[:, ch])
            step_luts.append((t_q, r_q_clamped, alpha))

        t_pts = t_proj @ q_mat.T
        steps.append((q_mat, step_luts))

    # Step 3: Evaluate onto 3D RGB LUT lattice (standard .cube B, G, R axis order)
    vals = np.linspace(0.0, 1.0, lut_size, dtype=np.float32)
    b_g, g_g, r_g = np.meshgrid(vals, vals, vals, indexing="ij")
    bgr_grid = np.stack([b_g, g_g, r_g], axis=-1).reshape(-1, 1, 3)
    lab_grid = cv2.cvtColor(bgr_grid, cv2.COLOR_BGR2Lab).reshape(-1, 3)

    cur = (lab_grid - mu_t) @ T_mkl.T + mu_r
    for q_mat, step_luts in steps:
        proj = cur @ q_mat
        for ch, (t_q, r_q, step_alpha) in enumerate(step_luts):
            mapped = np.interp(proj[:, ch], t_q, r_q)
            proj[:, ch] = proj[:, ch] + step_alpha * (mapped - proj[:, ch])
        cur = proj @ q_mat.T

    out_lab = lab_grid.copy()
    out_lab[:, 0] = lab_grid[:, 0] + effective_tone * (cur[:, 0] - lab_grid[:, 0])
    out_lab[:, 1] = lab_grid[:, 1] + effective_style * (cur[:, 1] - lab_grid[:, 1])
    out_lab[:, 2] = lab_grid[:, 2] + effective_style * (cur[:, 2] - lab_grid[:, 2])

    out_lab[:, 0] = np.clip(out_lab[:, 0], 0.0, 100.0)
    out_lab[:, 1] = np.clip(out_lab[:, 1], -127.0, 127.0)
    out_lab[:, 2] = np.clip(out_lab[:, 2], -127.0, 127.0)

    out_bgr = cv2.cvtColor(out_lab.reshape(-1, 1, 3), cv2.COLOR_Lab2BGR).reshape(lut_size, lut_size, lut_size, 3)
    out_rgb = np.clip(out_bgr[..., ::-1], 0.0, 1.0)

    return smooth_3d_lut_grid(out_rgb, sigma=lut_sigma)


def apply_lut_3d(img_bgr, lut):
    """Trilinear interpolation through a [B, G, R, 3] float32 RGB LUT in [0, 1]."""
    size = lut.shape[0]
    rgb = np.clip(img_bgr[:, :, ::-1].astype(np.float32) / 255.0, 0.0, 1.0) * (size - 1)

    r0 = np.floor(rgb[..., 0]).astype(np.int32)
    g0 = np.floor(rgb[..., 1]).astype(np.int32)
    b0 = np.floor(rgb[..., 2]).astype(np.int32)
    r1 = np.minimum(r0 + 1, size - 1)
    g1 = np.minimum(g0 + 1, size - 1)
    b1 = np.minimum(b0 + 1, size - 1)

    dr = (rgb[..., 0] - r0)[..., None]
    dg = (rgb[..., 1] - g0)[..., None]
    db = (rgb[..., 2] - b0)[..., None]

    c00 = lut[b0, g0, r0] * (1.0 - dr) + lut[b0, g0, r1] * dr
    c01 = lut[b0, g1, r0] * (1.0 - dr) + lut[b0, g1, r1] * dr
    c10 = lut[b1, g0, r0] * (1.0 - dr) + lut[b1, g0, r1] * dr
    c11 = lut[b1, g1, r0] * (1.0 - dr) + lut[b1, g1, r1] * dr

    c0 = c00 * (1.0 - dg) + c01 * dg
    c1 = c10 * (1.0 - dg) + c11 * dg
    out_rgb = c0 * (1.0 - db) + c1 * db
    return np.clip(out_rgb[:, :, ::-1] * 255.0 + 0.5, 0, 255).astype(np.uint8)


def compute_skin_mask(img_bgr):
    """Soft skin-likelihood mask in [0, 1] using YCrCb + Lab chroma priors."""
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]

    # Soft Gaussian distance around canonical skin chroma (Cr~150, Cb~105)
    d_cr = (cr - 150.0) / 14.0
    d_cb = (cb - 105.0) / 14.0
    luma_gate = np.clip((ycrcb[:, :, 0] - 25.0) / 30.0, 0.0, 1.0) * np.clip((245.0 - ycrcb[:, :, 0]) / 25.0, 0.0, 1.0)
    skin = np.exp(-0.5 * (d_cr ** 2 + d_cb ** 2)) * luma_gate

    k = max(5, (min(img_bgr.shape[:2]) // 60) | 1)
    skin = cv2.GaussianBlur(skin, (k, k), 0)
    return np.clip(skin, 0.0, 1.0)


def apply_skin_protection(orig_bgr, graded_bgr, protection_strength=0.6):
    """Preserve natural skin hues while keeping tonal contrast from the grade."""
    skin_mask = compute_skin_mask(orig_bgr)
    if float(skin_mask.max()) < 0.08:
        return graded_bgr, 0.0

    orig_lab = bgr_to_lab_float(orig_bgr)
    grad_lab = bgr_to_lab_float(graded_bgr)

    weight = (skin_mask * float(np.clip(protection_strength, 0.0, 1.0)))[..., None]
    # Keep graded luminance (L*), blend chroma (a*, b*) softly back toward original skin tone
    blended_lab = grad_lab.copy()
    blended_lab[:, :, 1:] = grad_lab[:, :, 1:] * (1.0 - weight) + orig_lab[:, :, 1:] * weight

    blended_lab[:, :, 0] = np.clip(blended_lab[:, :, 0], 0.0, 100.0)
    blended_lab[:, :, 1] = np.clip(blended_lab[:, :, 1], -127.0, 127.0)
    blended_lab[:, :, 2] = np.clip(blended_lab[:, :, 2], -127.0, 127.0)
    out_f = cv2.cvtColor(blended_lab, cv2.COLOR_Lab2BGR)
    out_bgr = np.clip(out_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out_bgr, float(skin_mask.mean())


def write_cube_lut(lut, lut_path, title="AssetStation_CopyGrade"):
    parent = os.path.dirname(os.path.abspath(lut_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    size = lut.shape[0]
    flat_rgb = lut.reshape(-1, 3)
    with open(lut_path, "w", encoding="utf-8") as f:
        f.write(f'TITLE "{title}"\n')
        f.write(f"LUT_3D_SIZE {size}\n")
        f.write("DOMAIN_MIN 0.0 0.0 0.0\n")
        f.write("DOMAIN_MAX 1.0 1.0 1.0\n")
        for r, g, b in flat_rgb:
            f.write(f"{r:.6f} {g:.6f} {b:.6f}\n")


def estimate_lumetri_params(orig_bgr, graded_bgr):
    """Estimate approximate Adobe Lumetri Color parameters from target vs. graded image deltas."""
    o_small = resize_max_dim(orig_bgr, 360)
    g_small = resize_max_dim(graded_bgr, 360)

    o_lab = bgr_to_lab_float(o_small).reshape(-1, 3)
    g_lab = bgr_to_lab_float(g_small).reshape(-1, 3)

    o_L, g_L = o_lab[:, 0], g_lab[:, 0]
    o_a, g_a = o_lab[:, 1], g_lab[:, 1]
    o_b, g_b = o_lab[:, 2], g_lab[:, 2]

    # Exposure & Contrast
    mean_dL = float(g_L.mean() - o_L.mean())
    exposure = round(float(np.clip(mean_dL / 18.0, -3.5, 3.5)), 2)

    std_ratio = float((g_L.std() + 1e-4) / (o_L.std() + 1e-4))
    contrast = round(float(np.clip((std_ratio - 1.0) * 85.0, -80.0, 80.0)), 1)

    # Tonal zone offsets
    o_p05, o_p25, o_p75, o_p95 = np.percentile(o_L, [5, 25, 75, 95])
    g_p05, g_p25, g_p75, g_p95 = np.percentile(g_L, [5, 25, 75, 95])

    blacks = round(float(np.clip((g_p05 - o_p05 - mean_dL * 0.4) * 2.2, -100.0, 100.0)), 1)
    shadows = round(float(np.clip((g_p25 - o_p25 - mean_dL * 0.6) * 2.0, -100.0, 100.0)), 1)
    highlights = round(float(np.clip((g_p75 - o_p75 - mean_dL * 0.6) * 2.0, -100.0, 100.0)), 1)
    whites = round(float(np.clip((g_p95 - o_p95 - mean_dL * 0.4) * 2.2, -100.0, 100.0)), 1)
    black_lift = max(0.0, (g_p05 - o_p05) - max(0.0, mean_dL * 0.35))
    faded_film = round(float(np.clip(black_lift * 1.8, 0.0, 45.0)), 1)

    # Global White Balance (Lab b* = blue/yellow -> Temp, a* = green/magenta -> Tint)
    temp = round(float(np.clip((g_b.mean() - o_b.mean()) * 2.1, -100.0, 100.0)), 1)
    tint = round(float(np.clip((g_a.mean() - o_a.mean()) * 2.1, -100.0, 100.0)), 1)

    # Saturation & Vibrance
    o_chroma = np.sqrt(o_a ** 2 + o_b ** 2)
    g_chroma = np.sqrt(g_a ** 2 + g_b ** 2)
    sat_ratio = float((g_chroma.mean() + 1e-4) / (o_chroma.mean() + 1e-4))
    saturation = round(float(np.clip(sat_ratio * 100.0, 0.0, 200.0)), 1)

    low_sat = o_chroma < np.percentile(o_chroma, 40)
    high_sat = o_chroma > np.percentile(o_chroma, 75)
    low_boost = float((g_chroma[low_sat].mean() + 1e-4) / (o_chroma[low_sat].mean() + 1e-4)) if low_sat.any() else 1.0
    high_boost = float((g_chroma[high_sat].mean() + 1e-4) / (o_chroma[high_sat].mean() + 1e-4)) if high_sat.any() else 1.0
    vibrance = round(float(np.clip((low_boost - high_boost) * 65.0, -100.0, 100.0)), 1)

    # 3-Way Color Wheels (RGB shifts in Shadow / Midtone / Highlight zones)
    o_rgb = cv2.cvtColor(o_small, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float32) / 255.0
    g_rgb = cv2.cvtColor(g_small, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float32) / 255.0
    L_norm = o_L / 100.0

    w_s = np.clip(1.0 - L_norm / 0.40, 0.0, 1.0) ** 2
    w_h = np.clip((L_norm - 0.60) / 0.40, 0.0, 1.0) ** 2
    w_m = np.maximum(0.0, 1.0 - w_s - w_h)

    def zone_rgb_shift(wt):
        s = wt.sum() + 1e-6
        d = ((g_rgb - o_rgb) * wt[:, None]).sum(axis=0) / s
        # Zero-center luminance component so wheels represent pure color cast
        d = d - d.mean()
        return [round(float(np.clip(x * 1.5, -0.5, 0.5)), 4) for x in d]

    shadow_wheel = zone_rgb_shift(w_s)
    midtone_wheel = zone_rgb_shift(w_m)
    highlight_wheel = zone_rgb_shift(w_h)

    # Shadow / Highlight Tint colors in 0..1 RGB centered at neutral [0.5, 0.5, 0.5]
    def tint_color(shift):
        base = np.array([0.5, 0.5, 0.5], dtype=np.float32) + np.array(shift, dtype=np.float32) * 0.75
        base = np.clip(base, 0.15, 0.85)
        return [round(float(x), 4) for x in base]

    return {
        "basic": {
            "temperature": temp,
            "tint": tint,
            "exposure": exposure,
            "contrast": contrast,
            "highlights": highlights,
            "shadows": shadows,
            "whites": whites,
            "blacks": blacks,
            "saturation": saturation,
        },
        "creative": {
            "fadedFilm": faded_film,
            "vibrance": vibrance,
            "saturation": 100.0,
            "shadowTint": tint_color(shadow_wheel),
            "highlightTint": tint_color(highlight_wheel),
        },
        "colorWheels": {
            "shadows": shadow_wheel,
            "midtones": midtone_wheel,
            "highlights": highlight_wheel,
        },
    }


def make_neutral_reference_lab(n=24000, seed=7):
    """Balanced photographic neutral baseline in CIELAB (zero color cast, natural chroma/tone spread)."""
    rng = np.random.default_rng(seed)
    rgb = rng.beta(2.1, 2.1, size=(n, 3)).astype(np.float32)
    bgr = rgb[:, ::-1].reshape(-1, 1, 3)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).reshape(-1, 3)
    lab[:, 1] -= lab[:, 1].mean()
    lab[:, 2] -= lab[:, 2].mean()
    return lab


def load_cube_lut(lut_path):
    """Load a .cube 3D LUT file into a [B, G, R, 3] float32 RGB array."""
    size = 33
    rows = []
    with open(lut_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.upper().startswith("LUT_3D_SIZE"):
                size = int(s.split()[1])
                continue
            if s[0].isalpha():
                continue
            parts = s.split()
            if len(parts) >= 3:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
    arr = np.array(rows, dtype=np.float32)
    return arr.reshape(size, size, size, 3)


def run_color_grade(args):
    t_start = time.perf_counter()

    config = {}
    if args.config:
        if os.path.exists(args.config):
            with open(args.config, "r", encoding="utf-8") as f:
                config = json.load(f)
        else:
            config = json.loads(args.config)

    style_strength = float(config.get("styleStrength", args.style_strength))
    tone_match = float(config.get("toneMatch", args.tone_match))
    preserve_luminance = bool(config.get("preserveLuminance", args.preserve_luminance))
    protect_skin = bool(config.get("protectSkin", args.protect_skin))
    skin_protection_strength = float(config.get("skinProtectionStrength", 0.6))
    lut_size = int(config.get("lutSize", args.lut_size))
    lut_sigma = float(config.get("lutSigma", args.lut_sigma))

    # Fast Batch Mode: apply an already-extracted .cube LUT to multiple images
    if args.apply_lut and args.batch_targets:
        lut = load_cube_lut(args.apply_lut)
        out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.batch_targets[0]))
        os.makedirs(out_dir, exist_ok=True)
        saved_files = []
        for idx, img_path in enumerate(args.batch_targets):
            bgr, alpha = load_image_bgr_and_alpha(img_path)
            graded = apply_lut_3d(bgr, lut)
            if protect_skin:
                graded, _ = apply_skin_protection(bgr, graded, skin_protection_strength)
            stem, ext = os.path.splitext(os.path.basename(img_path))
            out_ext = ".png" if (alpha is not None or ext.lower() == ".png") else (".jpg" if ext.lower() in (".jpg", ".jpeg") else ext)
            out_path = os.path.join(out_dir, f"{stem}_graded{out_ext}")
            save_image_bgr(out_path, graded, alpha=alpha)
            saved_files.append(out_path)
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        print(json.dumps({"status": "success", "elapsedMs": elapsed_ms, "outputs": {"batchFiles": saved_files}}))
        return

    if not args.ref:
        raise ValueError("--ref is required unless using --apply-lut with --batch-targets.")

    ref_bgr, _ = load_image_bgr_and_alpha(args.ref)
    ref_work = resize_max_dim(ref_bgr, 768)
    ref_lab = bgr_to_lab_float(ref_work).reshape(-1, 3)

    is_ref_only = not bool(args.target)
    if is_ref_only:
        tgt_lab = make_neutral_reference_lab()
        if args.preview_sample and os.path.exists(args.preview_sample):
            tgt_bgr, tgt_alpha = load_image_bgr_and_alpha(args.preview_sample)
        else:
            # Synthesize a neutral preview frame if no sample photo was provided
            tgt_bgr = np.clip(
                cv2.cvtColor(tgt_lab[:22500].reshape(150, 150, 3), cv2.COLOR_Lab2BGR) * 255.0, 0, 255
            ).astype(np.uint8)
            tgt_alpha = None
        tgt_work = resize_max_dim(tgt_bgr, 768)
    else:
        tgt_bgr, tgt_alpha = load_image_bgr_and_alpha(args.target)
        tgt_work = resize_max_dim(tgt_bgr, 768)
        tgt_lab = bgr_to_lab_float(tgt_work).reshape(-1, 3)

    lut = fit_regularized_ot_lut(
        ref_lab,
        tgt_lab,
        lut_size=lut_size,
        style_strength=style_strength,
        tone_match=tone_match,
        preserve_luminance=preserve_luminance,
        lut_sigma=lut_sigma,
    )

    outputs = {}
    skin_coverage = 0.0

    # Generate preview image (fast, capped resolution for chat UI)
    if args.out_preview:
        prev_src = resize_max_dim(tgt_bgr, args.preview_max_dim)
        prev_alpha = None
        if tgt_alpha is not None:
            prev_alpha = cv2.resize(tgt_alpha, (prev_src.shape[1], prev_src.shape[0]), interpolation=cv2.INTER_AREA)
        prev_graded = apply_lut_3d(prev_src, lut)
        if protect_skin:
            prev_graded, skin_coverage = apply_skin_protection(prev_src, prev_graded, skin_protection_strength)
        save_image_bgr(args.out_preview, prev_graded, alpha=prev_alpha)
        outputs["previewPath"] = args.out_preview

    # Generate full-resolution graded image if requested
    graded_for_lumetri = None
    if args.out_image:
        full_graded = apply_lut_3d(tgt_bgr, lut)
        if protect_skin:
            full_graded, skin_coverage = apply_skin_protection(tgt_bgr, full_graded, skin_protection_strength)
        save_image_bgr(args.out_image, full_graded, alpha=tgt_alpha)
        outputs["imagePath"] = args.out_image
        graded_for_lumetri = full_graded

    # Write .cube 3D LUT if requested
    if args.out_lut:
        write_cube_lut(lut, args.out_lut)
        outputs["lutPath"] = args.out_lut

    # Estimate Lumetri parameters if requested
    lumetri_params = None
    if args.out_lumetri:
        if is_ref_only:
            # Measure color/tone delta on a clean neutral photographic cloud for unbiased Lumetri sliders
            neutral_probe = make_neutral_reference_lab(n=10000, seed=11).reshape(100, 100, 3)
            probe_bgr = np.clip(cv2.cvtColor(neutral_probe, cv2.COLOR_Lab2BGR) * 255.0, 0, 255).astype(np.uint8)
            probe_graded = apply_lut_3d(probe_bgr, lut)
            lumetri_params = estimate_lumetri_params(probe_bgr, probe_graded)
        else:
            if graded_for_lumetri is None:
                graded_for_lumetri = apply_lut_3d(tgt_work, lut)
                if protect_skin:
                    graded_for_lumetri, skin_coverage = apply_skin_protection(
                        tgt_work, graded_for_lumetri, skin_protection_strength
                    )
                ref_for_lum = tgt_work
            else:
                ref_for_lum = tgt_bgr
            lumetri_params = estimate_lumetri_params(ref_for_lum, graded_for_lumetri)

        parent = os.path.dirname(os.path.abspath(args.out_lumetri))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.out_lumetri, "w", encoding="utf-8") as f:
            json.dump(lumetri_params, f, indent=2)
        outputs["lumetriPath"] = args.out_lumetri

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    result = {
        "status": "success",
        "mode": "reference_only" if is_ref_only else "paired",
        "elapsedMs": elapsed_ms,
        "targetSize": [int(tgt_bgr.shape[1]), int(tgt_bgr.shape[0])],
        "styleStrength": style_strength,
        "toneMatch": tone_match,
        "preserveLuminance": preserve_luminance,
        "protectSkin": protect_skin,
        "skinCoverage": round(skin_coverage, 4),
        "outputs": outputs,
        "lumetri": lumetri_params,
    }
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description="Asset Station Hybrid Color Grade Engine")
    parser.add_argument("--ref", default="", help="Path to graded reference image")
    parser.add_argument("--target", default="", help="Optional path to target ungraded image/frame")
    parser.add_argument("--preview-sample", default="", help="Optional neutral sample image for ref-only preview")
    parser.add_argument("--apply-lut", default="", help="Existing .cube LUT path for batch image grading")
    parser.add_argument("--batch-targets", nargs="*", default=[], help="Target image paths for batch LUT grading")
    parser.add_argument("--out-dir", default="", help="Output directory for batch graded images")
    parser.add_argument("--config", default="", help="JSON string or path to JSON config")
    parser.add_argument("--style-strength", type=float, default=0.85, help="Color style strength (0.0-1.5)")
    parser.add_argument("--tone-match", type=float, default=0.45, help="Tone/contrast match weight (0.0-1.0)")
    parser.add_argument("--preserve-luminance", action="store_true", help="Cap tone transfer to preserve exposure")
    parser.add_argument("--protect-skin", action="store_true", help="Protect natural skin tones")
    parser.add_argument("--lut-size", type=int, default=33, help="3D LUT cube dimension (default 33)")
    parser.add_argument("--lut-sigma", type=float, default=1.35, help="3D LUT Gaussian smoothing sigma")
    parser.add_argument("--preview-max-dim", type=int, default=900, help="Max pixel dimension for preview image")
    parser.add_argument("--out-preview", default="", help="Output path for UI preview image")
    parser.add_argument("--out-image", default="", help="Output path for full-resolution graded image")
    parser.add_argument("--out-lut", default="", help="Output path for .cube 3D LUT")
    parser.add_argument("--out-lumetri", default="", help="Output path for estimated Lumetri JSON")

    args = parser.parse_args()
    try:
        run_color_grade(args)
    except Exception as exc:
        print(json.dumps({"status": "error", "message": str(exc)}))
        sys.exit(1)


if __name__ == "__main__":
    main()
