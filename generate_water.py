"""
Cinematic 3D Dusk Water Reflection Banner Generator (v3 — Cinema Grade)
========================================================================
Offline physically based optical render at 2x supersampling (1920x520 ->
Lanczos downscale to 960x260) for razor-clean anti-aliased film quality:

  - True 3D camera ray-plane intersection (virtual 50mm telephoto lens)
  - 18-octave directional wave field with integer loop harmonics
  - Spatial wind "catspaw" modulation (glassy calm patches + rippled gusts)
  - True 3D mirror reflection R = D - 2(D·N)N + bilinear HDR sky sampling
  - Distance-adapted Nyquist filtering + dual-lobe GGX moon glitter
  - 3-layer fractal Western Ghats ridges with aerial perspective & valley mist
  - Perspective-projected fBm dusk clouds warmly backlit near the moon
  - HDR highlight bloom + whisper-thin anamorphic moonlight lens flare
  - Cinema teal-and-amber color grade, ACES Filmic rolloff & subtle film grain
  - Crisp 2x supersampled Georgia typography in calm left negative space

Usage:
    python3 generate_water.py
Outputs:
    water-banner-v3.webp       (24-bit seamless 3.0s loop)
    water-banner-v3.gif        (universal animated GIF fallback)
    water-banner-v3-still.png  (lossless reference frame)
"""

import math
import os
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------- Output & 2x Supersample Config ----------------
OUT_W, OUT_H = 960, 260
SS = 2                              # 2x supersampling -> silky anti-aliased film edges!
W, H = OUT_W * SS, OUT_H * SS
HORIZON_Y = 142 * SS
MOON_X = 790.0 * SS
MOON_Y = 64.0 * SS
MOON_R = 24.5 * SS
FRAMES = 60                         # Seamless 3.0s loop @ 20 fps
FPS = 20
TWO_PI = 2.0 * math.pi

# Camera & optical constants
CAM_HEIGHT = 2.75
FOCAL_PX = 990.0 * SS
F0 = 0.02
DEEP_WATER = np.array([0.003, 0.013, 0.020], dtype=np.float32)

# 18 directional wave components: (angle_rad, wavelength_m, steepness, int_cycles)
# Spread broadly across diagonals so water forms organic overlapping swells
# rather than flat horizontal slats.
WAVES = [
    # Broad heavy dusk swells
    (1.38,  34.0, 0.020, 1),
    (1.94,  24.5, 0.017, 1),
    (0.92,  18.0, 0.015, 1),
    (2.36,  13.5, 0.0125, 1),
    # Mid interlocking wind waves
    (0.62,   9.8, 0.011, 2),
    (1.62,   7.2, 0.0095, 2),
    (2.58,   5.5, 0.0082, 2),
    (1.06,   4.2, 0.0072, 3),
    (2.14,   3.25, 0.0062, 3),
    # Fine capillary shimmer
    (0.54,   2.50, 0.0050, 3),
    (1.36,   1.92, 0.0042, 4),
    (2.28,   1.48, 0.0035, 4),
    (2.74,   1.14, 0.0028, 4),
    (0.84,   0.88, 0.0023, 5),
    (1.84,   0.68, 0.0018, 5),
    (1.18,   0.52, 0.0013, 6),
    (2.46,   0.40, 0.0010, 6),
    (1.52,   0.30, 0.0007, 6),
]

# Delicate soaring birds strictly on the moon side
BIRDS = [
    (46, -12, 0.36, -12),
    (82, -22, 0.24,  10),
    (-34, -26, 0.20, 15),
    (-62, -38, 0.14, -9),
]


def load_font(candidates, size):
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


# ---------------- Smooth Value Noise & fBm ----------------
def hash2(ix, iy):
    n = np.sin(ix * 127.1 + iy * 311.7) * 43758.5453123
    return n - np.floor(n)


def value_noise(x, y):
    ix = np.floor(x)
    iy = np.floor(y)
    fx = x - ix
    fy = y - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    a = hash2(ix, iy)
    b = hash2(ix + 1.0, iy)
    c = hash2(ix, iy + 1.0)
    d = hash2(ix + 1.0, iy + 1.0)
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy


def fbm(x, y, octaves=5):
    val = np.zeros_like(x, dtype=np.float32)
    amp = 0.5
    freq = 1.0
    for _ in range(octaves):
        val += amp * value_noise(x * freq, y * freq)
        x = x * 1.04 + 19.7
        y = y * 1.04 + 11.3
        freq *= 2.03
        amp *= 0.5
    return val


def build_ridges(x):
    """3-layer fractal Western Ghats mountain silhouettes with realistic crag variation."""
    xn = x / W
    far_m = (
        18.0 * np.exp(-((xn - 0.16) / 0.16) ** 2)
        + 31.0 * np.exp(-((xn - 0.43) / 0.17) ** 2)
        + 24.0 * np.exp(-((xn - 0.69) / 0.16) ** 2)
        + 16.0 * np.exp(-((xn - 0.92) / 0.13) ** 2)
    )
    far = (far_m + (fbm(xn * 7.2, np.full_like(xn, 1.3), octaves=5) - 0.46) * 16.0) * SS

    mid_m = (
        12.0 * np.exp(-((xn - 0.08) / 0.13) ** 2)
        + 16.5 * np.exp(-((xn - 0.34) / 0.15) ** 2)
        + 14.0 * np.exp(-((xn - 0.59) / 0.14) ** 2)
        + 17.5 * np.exp(-((xn - 0.90) / 0.13) ** 2)
    )
    mid = (mid_m + (fbm(xn * 9.5, np.full_like(xn, 4.7), octaves=4) - 0.46) * 10.5) * SS

    near_m = (
        7.5 * np.exp(-((xn - 0.03) / 0.10) ** 2)
        + 6.5 * np.exp(-((xn - 0.25) / 0.11) ** 2)
        + 9.5 * np.exp(-((xn - 0.96) / 0.10) ** 2)
    )
    near = (near_m + (fbm(xn * 12.0, np.full_like(xn, 8.2), octaves=4) - 0.48) * 5.0) * SS

    return np.clip(far, 2 * SS, 48 * SS), np.clip(mid, 1 * SS, 32 * SS), np.clip(near, 0, 22 * SS)


def build_sky_hdr():
    """Cinema HDR twilight sky with Rayleigh/Mie scattering, backlit clouds, stars & 3-layer ridges."""
    sy = np.arange(HORIZON_Y, dtype=np.float32)[:, None]
    sx = np.arange(W, dtype=np.float32)[None, :]
    sx, sy = np.broadcast_arrays(sx, sy)
    t = np.clip((HORIZON_Y - sy) / HORIZON_Y, 0.0, 1.0)

    # Cinematic twilight teal -> cool slate -> luminous amber-peach horizon
    zenith = np.array([0.007, 0.025, 0.044], dtype=np.float32)
    mid_sky = np.array([0.022, 0.078, 0.112], dtype=np.float32)
    hor_cool = np.array([0.088, 0.175, 0.205], dtype=np.float32)
    hor_warm = np.array([0.66, 0.34, 0.145], dtype=np.float32)

    s1 = np.power(t, 0.62)[..., None]
    col = mid_sky * (1.0 - s1) + zenith * s1
    hb = np.exp(-t * 4.5)[..., None]
    col = col * (1.0 - hb) + hor_cool * hb

    dx = sx - MOON_X
    dy = sy - MOON_Y
    dist = np.sqrt(dx * dx + dy * dy)
    az = np.exp(-(dx / (330.0 * SS)) ** 2)[..., None]
    col = col + hor_warm * az * np.exp(-t * 2.9)[..., None] * 1.15

    # Soft pinpoint stars in darker zenith (subtle halo so no harsh pixel dots)
    rng = np.random.default_rng(2026)
    for _ in range(44):
        st_x = int(rng.uniform(28 * SS, W - 80 * SS))
        st_y = int(rng.uniform(10 * SS, HORIZON_Y * 0.52))
        d_m = math.hypot(st_x - MOON_X, st_y - MOON_Y)
        if d_m < 175 * SS:
            continue
        vis = float(rng.uniform(0.12, 0.48)) * min(1.0, (d_m - 175 * SS) / (260 * SS))
        tint = np.array([1.0, 0.96, 0.90], dtype=np.float32) if rng.random() > 0.55 else np.array([0.86, 0.93, 1.0], dtype=np.float32)
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                w = 1.0 if (ox == 0 and oy == 0) else 0.32
                if 0 <= st_y + oy < HORIZON_Y and 0 <= st_x + ox < W:
                    col[st_y + oy, st_x + ox] += tint * (vis * w)

    # Multi-octave fBm perspective-projected clouds lit warmly from beneath!
    cz = 1.0 / (t + 0.16)
    cu = (sx - W * 0.5) * cz * (0.0019 / SS) + 3.6
    cv = cz * 0.42 + 1.2
    cn = fbm(cu * 1.6, cv * 1.2, octaves=6)
    c_raw = np.clip((cn - 0.42) / 0.40, 0.0, 1.0)
    c_density = c_raw * c_raw * (3.0 - 2.0 * c_raw)
    c_density *= np.clip(t / 0.16, 0.0, 1.0) * np.clip((1.0 - t) / 0.28, 0.0, 1.0)

    c_lit_dir = np.clip((fbm(cu * 1.6 + 0.16, cv * 1.2 + 0.07, octaves=4) - cn) * 3.4 + 0.5, 0.0, 1.0)
    moon_prox = np.exp(-dist / (270.0 * SS))
    c_dark = np.array([0.016, 0.039, 0.056], dtype=np.float32)
    c_silver = np.array([0.21, 0.27, 0.31], dtype=np.float32)
    c_amber = np.array([1.28, 0.78, 0.36], dtype=np.float32)
    c_color = c_dark + (c_silver * 0.50 + c_amber * (moon_prox[..., None] * 0.92)) * (0.26 + 0.74 * c_lit_dir[..., None])
    col = col * (1.0 - (c_density * 0.64)[..., None]) + c_color * (c_density * 0.64)[..., None]

    # Moon Mie scattering halo + textured HDR disc (visible maria without clipping pure white)
    halo_core = np.exp(-(dist / (MOON_R * 2.15)) ** 1.38)
    halo_mid = np.exp(-(dist / (MOON_R * 5.6)) ** 1.20)
    halo_wide = np.exp(-(dist / (MOON_R * 13.0)) ** 1.10)
    col = col + np.array([1.55, 1.08, 0.58], dtype=np.float32) * (halo_core * 0.44)[..., None]
    col = col + np.array([0.46, 0.33, 0.20], dtype=np.float32) * (halo_mid * 0.34)[..., None]
    col = col + np.array([0.13, 0.115, 0.095], dtype=np.float32) * (halo_wide * 0.25)[..., None]

    disc = np.clip((MOON_R + 1.0 - dist) / 2.2, 0.0, 1.0)
    limb = np.sqrt(np.clip(1.0 - (dist / MOON_R) ** 2, 0.0, 1.0))
    m_noise = fbm((dx / MOON_R) * 3.1 + 4.2, (dy / MOON_R) * 3.1 + 1.9, octaves=5)
    m_crater = fbm((dx / MOON_R) * 7.5 - 1.4, (dy / MOON_R) * 7.5 + 3.2, octaves=3)
    mare = 0.56 + 0.42 * m_noise + 0.12 * (m_crater - 0.5)
    # Soft dusk warm-ivory gradient toward lower limb
    vert_tint = np.clip(0.5 + 0.5 * (dy / MOON_R), 0.0, 1.0)[..., None]
    moon_tint = np.array([2.15, 1.88, 1.44], dtype=np.float32) * (1.0 - 0.16 * vert_tint) + np.array([1.95, 1.38, 0.88], dtype=np.float32) * (0.16 * vert_tint)
    moon_hdr = moon_tint * ((0.70 + 0.38 * limb) * mare)[..., None]
    col = col * (1.0 - disc[..., None]) + moon_hdr * disc[..., None]

    # 3-layer fractal mountain ridges with aerial perspective & drifting valley mist!
    far_h, mid_h, near_h = build_ridges(sx)

    # Far ridge (heavily veiled in warm-teal dusk haze)
    far_mask = np.clip((sy - (HORIZON_Y - far_h) + 0.8) / 1.6, 0.0, 1.0)
    far_col = np.array([0.024, 0.062, 0.076], dtype=np.float32) + np.array([0.088, 0.056, 0.028], dtype=np.float32) * az
    col = col * (1.0 - far_mask[..., None]) + far_col * far_mask[..., None]

    # Valley mist layer #1 (between far and mid ridge)
    m1 = np.exp(-((sy - (HORIZON_Y - 12.0 * SS)) / (6.5 * SS)) ** 2) * (0.45 + 0.55 * fbm(sx * (0.011 / SS), sy * (0.04 / SS), octaves=4))
    m1_col = np.array([0.14, 0.21, 0.23], dtype=np.float32) + np.array([0.38, 0.24, 0.11], dtype=np.float32) * az
    col = col + m1_col * (m1 * 0.42)[..., None]

    # Mid ridge
    mid_mask = np.clip((sy - (HORIZON_Y - mid_h) + 0.8) / 1.6, 0.0, 1.0)
    mid_col = np.array([0.010, 0.028, 0.036], dtype=np.float32) + np.array([0.028, 0.019, 0.010], dtype=np.float32) * az
    col = col * (1.0 - mid_mask[..., None]) + mid_col * mid_mask[..., None]

    # Valley mist layer #2 (delicate bright ribbon right on water edge)
    m2 = np.exp(-((sy - (HORIZON_Y - 3.5 * SS)) / (3.2 * SS)) ** 2) * (0.4 + 0.6 * fbm(sx * (0.015 / SS) + 5.0, sy * (0.05 / SS), octaves=3))
    col = col + m1_col * (m2 * 0.28)[..., None]

    # Near headland silhouette
    near_mask = np.clip((sy - (HORIZON_Y - near_h) + 0.8) / 1.6, 0.0, 1.0)
    near_col = np.array([0.004, 0.011, 0.016], dtype=np.float32) + np.array([0.006, 0.004, 0.002], dtype=np.float32) * az
    col = col * (1.0 - near_mask[..., None]) + near_col * near_mask[..., None]

    return col


def build_bird_mask(phase):
    img = Image.new("L", (W, HORIZON_Y), 0)
    draw = ImageDraw.Draw(img)
    pts = [
        (-36, -15), (-18, -12), (-4, -2), (0, -6), (4, -2),
        (18, -12), (36, -15), (16, -9), (4, 3), (6, 9),
        (0, 5), (-6, 9), (-4, 3), (-16, -9)
    ]
    dx = 3.8 * SS * math.sin(phase)
    dy = -2.0 * SS * math.cos(phase)
    for i, (ox, oy, sc, deg) in enumerate(BIRDS):
        ang = math.radians(deg + 2.0 * math.sin(phase + i * 1.3))
        ca, sa = math.cos(ang), math.sin(ang)
        cx = MOON_X + ox * SS + dx * (0.6 + 0.4 * sc)
        cy = MOON_Y + oy * SS + dy * (0.6 + 0.4 * sc)
        poly = []
        for bx, by in pts:
            flap = (abs(bx) / 36.0) * 4.2 * math.sin(phase * 2.0 + i * 1.1) if abs(bx) > 10 else 0.0
            sx, sy = bx * sc * SS, (by + flap) * sc * SS
            poly.append((cx + sx * ca - sy * sa, cy + sx * sa + sy * ca))
        draw.polygon(poly, fill=255)
    return np.asarray(img, dtype=np.float32) / 255.0


def bilinear_sample(img, fx, fy):
    h, w, _ = img.shape
    fx = np.clip(fx, 0.0, w - 1.001)
    fy = np.clip(fy, 0.0, h - 1.001)
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    tx = (fx - x0)[..., None]
    ty = (fy - y0)[..., None]
    c00 = img[y0, x0]
    c10 = img[y0, x0 + 1]
    c01 = img[y0 + 1, x0]
    c11 = img[y0 + 1, x0 + 1]
    return (c00 * (1.0 - tx) + c10 * tx) * (1.0 - ty) + (c01 * (1.0 - tx) + c11 * tx) * ty


def ggx_ndf(ndh, alpha):
    a2 = alpha * alpha
    denom = ndh * ndh * (a2 - 1.0) + 1.0
    return a2 / (math.pi * denom * denom + 1e-6)


def aces_tonemap(x):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def apply_cinema_bloom(hdr):
    """HDR Gaussian bloom + restrained local anamorphic moonlight streak (stops before title!)."""
    # Extract super-white highlights (moon & brightest water sparkles!)
    hi = np.clip(hdr - 0.98, 0.0, 6.0)
    # Downscale to 1/4 for super fast silky wide-radius bloom
    hi_u8 = (np.clip(hi / 4.0, 0.0, 1.0) * 255.0).astype(np.uint8)
    small_w, small_h = W // 4, H // 4
    hi_img = Image.fromarray(hi_u8, mode="RGB").resize((small_w, small_h), Image.Resampling.BILINEAR)

    b_tight = np.asarray(hi_img.filter(ImageFilter.GaussianBlur(radius=4)), dtype=np.float32) / 255.0 * 4.0
    b_wide = np.asarray(hi_img.filter(ImageFilter.GaussianBlur(radius=14)), dtype=np.float32) / 255.0 * 4.0
    bloom_small = b_tight * 0.28 + b_wide * 0.20
    bloom_full = np.asarray(
        Image.fromarray((np.clip(bloom_small / 4.0, 0.0, 1.0) * 255.0).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR),
        dtype=np.float32
    ) / 255.0 * 4.0

    # Warm halation tint on bloom
    bloom_full *= np.array([1.08, 0.97, 0.84], dtype=np.float32)

    # Restrained anamorphic streak that fades gently before reaching the left typography
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    flare_y = np.exp(-((yy - MOON_Y) / (2.5 * SS)) ** 2)
    flare_x = np.exp(-((xx - MOON_X) / (155.0 * SS)) ** 2)
    flare_core = np.exp(-((xx - MOON_X) / (68.0 * SS)) ** 2) * np.exp(-((yy - MOON_Y) / (1.5 * SS)) ** 2)
    anamorphic = (
        np.array([0.48, 0.66, 0.86], dtype=np.float32) * (flare_y * flare_x * 0.085)[..., None]
        + np.array([1.25, 0.94, 0.62], dtype=np.float32) * (flare_core * 0.14)[..., None]
    )

    return hdr + bloom_full + anamorphic


def cinema_grade(rgb):
    """Subtle teal-shadows / warm-highlights split-tone film grade."""
    lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])[..., None]
    shadow_w = np.power(np.clip(1.0 - lum, 0.0, 1.0), 2.2)
    hi_w = np.power(np.clip(lum, 0.0, 1.0), 1.8)
    teal_lift = np.array([-0.015, 0.012, 0.024], dtype=np.float32)
    amber_push = np.array([0.032, 0.014, -0.016], dtype=np.float32)
    return np.clip(rgb + shadow_w * teal_lift + hi_w * amber_push, 0.0, 1.0)


def build_text_masks():
    serif = [
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
        "/System/Library/Fonts/Supplemental/Georgia.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    ]
    sans = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    f_t = load_font(serif, 43 * SS)
    f_s = load_font(sans, 10 * SS)
    t_img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(t_img).text((50 * SS, 42 * SS), "Kunal Chaugule", font=f_t, fill=255)
    s_img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(s_img).text((52 * SS, 96 * SS), "COMPUTATIONAL IMAGING   ·   COMPUTER VISION   ·   GRAPHICS", font=f_s, fill=220)
    return np.asarray(t_img, dtype=np.float32) / 255.0, np.asarray(s_img, dtype=np.float32) / 255.0


def precompute_water_geometry():
    wy = np.arange(HORIZON_Y, H, dtype=np.float32)[:, None]
    wx = np.arange(W, dtype=np.float32)[None, :]
    wx, wy = np.broadcast_arrays(wx, wy)

    rx = (wx - W * 0.5) / FOCAL_PX
    ry = (HORIZON_Y - wy - 0.5) / FOCAL_PX
    rz = np.ones_like(rx)
    rlen = np.sqrt(rx * rx + ry * ry + rz * rz)
    dx, dy, dz = rx / rlen, ry / rlen, rz / rlen

    t_hit = -CAM_HEIGHT / np.minimum(dy, -1e-4)
    xw = dx * t_hit
    zw = dz * t_hit

    lmx = (MOON_X - W * 0.5) / FOCAL_PX
    lmy = (HORIZON_Y - MOON_Y) / FOCAL_PX
    lmz = 1.0
    lml = math.sqrt(lmx * lmx + lmy * lmy + lmz * lmz)
    L = (lmx / lml, lmy / lml, lmz / lml)

    footprint = t_hit / FOCAL_PX

    # Spatial wind "catspaw" map: glassy calm pockets next to softly rippled gusts!
    # That single optical irregularity sells instant photorealism!
    catspaw = np.clip(0.32 + 0.92 * fbm(xw * 0.085 + 2.1, zw * 0.055 - 1.4, octaves=4), 0.25, 1.15)
    return dx, dy, dz, xw, zw, t_hit, footprint, L, catspaw


def render_frame(frame_idx, sky_static, wgeo, text_mask, sub_mask, static_grain):
    phase = TWO_PI * (frame_idx / FRAMES)
    dx, dy, dz, xw, zw, t_hit, footprint, L, catspaw = wgeo

    bird_mask = build_bird_mask(phase)
    sky = sky_static * (1.0 - bird_mask[..., None]) + np.array([0.004, 0.010, 0.015], dtype=np.float32) * bird_mask[..., None]

    # Sum 18 directional wave gradients with wind catspaw modulation!
    dhdx = np.zeros_like(xw)
    dhdz = np.zeros_like(zw)
    for ang, wl, steep, cyc in WAVES:
        k = TWO_PI / wl
        kx = math.cos(ang) * k
        kz = math.sin(ang) * k
        nyquist_fade = np.exp(-((footprint * k) ** 2) * 0.28)
        amp_k = steep * nyquist_fade * catspaw
        arg = kx * xw + kz * zw - cyc * phase
        c = np.cos(arg)
        dhdx += amp_k * math.cos(ang) * c
        dhdz += amp_k * math.sin(ang) * c

    nx = -dhdx
    nz = -dhdz
    nlen = np.sqrt(nx * nx + 1.0 + nz * nz)
    nx /= nlen
    ny = 1.0 / nlen
    nz /= nlen

    dn = dx * nx + dy * ny + dz * nz
    ndv = np.clip(-dn, 0.002, 1.0)
    fresnel = F0 + (1.0 - F0) * np.power(1.0 - ndv, 5.0)

    # True 3D mirror ray R = D - 2(D·N)N
    rx = dx - 2.0 * dn * nx
    ry = np.maximum(dy - 2.0 * dn * ny, 0.001)
    rz = np.maximum(dz - 2.0 * dn * nz, 0.05)

    px_r = W * 0.5 + (rx / rz) * FOCAL_PX
    py_r = HORIZON_Y - (ry / rz) * FOCAL_PX
    refl_col = bilinear_sample(sky, px_r, py_r)

    # Dual-lobe GGX specular moonlight path (roughness modulated by wind catspaws!)
    vx, vy, vz = -dx, -dy, -dz
    hx = vx + L[0]
    hy = vy + L[1]
    hz = vz + L[2]
    hlen = np.sqrt(hx * hx + hy * hy + hz * hz + 1e-6)
    hx /= hlen
    hy /= hlen
    hz /= hlen
    ndh = np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0)

    alpha_sharp = np.clip((0.024 + footprint * 0.060) * (0.7 + 0.5 * catspaw), 0.022, 0.12)
    alpha_broad = np.clip((0.105 + footprint * 0.090) * (0.8 + 0.35 * catspaw), 0.095, 0.24)
    spec_sharp = ggx_ndf(ndh, alpha_sharp) * fresnel
    spec_broad = ggx_ndf(ndh, alpha_broad) * fresnel
    moon_spec = (
        np.array([1.05, 0.76, 0.44], dtype=np.float32) * np.clip(spec_broad * 0.068, 0.0, 1.35)[..., None]
        + np.array([2.65, 2.15, 1.48], dtype=np.float32) * np.clip(spec_sharp * 0.026, 0.0, 3.4)[..., None]
    )

    # Subtle subsurface teal-emerald scatter + soft sky bounce so troughs never clip dead black
    crest = np.clip(-dhdz * 3.8 + 0.18, 0.0, 1.0) * np.exp(-t_hit / 42.0)
    sss = np.array([0.012, 0.048, 0.056], dtype=np.float32) * crest[..., None]
    ambient_bounce = np.array([0.012, 0.028, 0.036], dtype=np.float32)

    water = (DEEP_WATER + ambient_bounce + sss) * (1.0 - fresnel[..., None]) + refl_col * fresnel[..., None] + moon_spec

    # Horizon aerial perspective fusion
    atm = np.clip((t_hit - 115.0) / 360.0, 0.0, 0.38)
    hor_mist = np.array([0.048, 0.092, 0.102], dtype=np.float32)
    water = water * (1.0 - atm[..., None]) + hor_mist * atm[..., None]

    # Subtle grounded foreground darkening
    row_v = np.linspace(0.0, 1.0, H - HORIZON_Y, dtype=np.float32)[:, None, None]
    water *= (1.0 - 0.20 * np.power(row_v, 2.1))

    hdr = np.vstack([sky, water])

    # Apply real HDR cinema bloom & whisper-thin anamorphic moonlight streak!
    hdr = apply_cinema_bloom(hdr)

    # Composite crisp 2x typography cleanly in calm upper-left zenith (post-bloom so letters stay razor sharp!)
    title_col = np.array([1.22, 1.19, 1.12], dtype=np.float32)
    sub_col = np.array([0.58, 0.72, 0.76], dtype=np.float32)
    hdr = hdr * (1.0 - text_mask[..., None]) + title_col * text_mask[..., None]
    hdr = hdr * (1.0 - sub_mask[..., None]) + sub_col * sub_mask[..., None]

    # Optical vignette -> ACES Filmic tone mapping -> sRGB -> teal/amber film grade
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    vig = 1.0 - 0.22 * np.clip(((xx - W * 0.5) / (W * 0.54)) ** 2 + ((yy - H * 0.5) / (H * 0.62)) ** 2, 0.0, 1.35)
    mapped = aces_tonemap(hdr * vig[..., None] * 1.16)
    srgb = np.power(mapped, 1.0 / 2.2)
    graded = cinema_grade(srgb)

    # Downsample 2x -> 960x260 with high-order Lanczos filtering!
    img_hi = Image.fromarray((np.clip(graded, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    img_out = img_hi.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)
    arr_out = np.asarray(img_out, dtype=np.float32) / 255.0
    # Whisper-subtle static cinema film grain (preserves tight WebP/GIF compression!)
    arr_out = np.clip(arr_out + static_grain, 0.0, 1.0)
    return (arr_out * 255.0).astype(np.uint8)


def main():
    print("Precomputing 2x HDR dusk sky, fBm clouds, 3-layer ridges & wind catspaws...")
    sky_static = build_sky_hdr()
    wgeo = precompute_water_geometry()
    text_mask, sub_mask = build_text_masks()
    rng = np.random.default_rng(77)
    mono_g = (rng.random((OUT_H, OUT_W, 1), dtype=np.float32) - 0.5) * 0.011
    static_grain = np.repeat(mono_g, 3, axis=2)

    os.makedirs("v3_frames", exist_ok=True)
    for i in range(FRAMES):
        arr = render_frame(i, sky_static, wgeo, text_mask, sub_mask, static_grain)
        img = Image.fromarray(arr, mode="RGB")
        img.save(f"v3_frames/f_{i:03d}.png")
        if i == 0:
            img.save("water-banner-v3-still.png")
        if (i + 1) % 15 == 0:
            print(f"  rendered {i + 1}/{FRAMES} frames (2x supersampled)")

    print("Encoding water-banner-v3.webp (24-bit seamless loop)...")
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", "v3_frames/f_%03d.png",
        "-c:v", "libwebp", "-lossless", "0", "-q:v", "84", "-preset", "photo",
        "-loop", "0", "water-banner-v3.webp"
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Subtle film grain that keeps stars clean; use lower palette dither in GIF
    print("Encoding water-banner-v3.gif (optimized palette)...")
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", "v3_frames/f_%03d.png",
        "-vf", "palettegen=max_colors=160:stats_mode=diff",
        "v3_frames/palette.png"
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", "v3_frames/f_%03d.png",
        "-i", "v3_frames/palette.png",
        "-lavfi", "paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
        "-loop", "0", "water-banner-v3.gif"
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for fn in os.listdir("v3_frames"):
        os.remove(os.path.join("v3_frames", fn))
    os.rmdir("v3_frames")

    for out in ["water-banner-v3-still.png", "water-banner-v3.webp", "water-banner-v3.gif"]:
        print(f"  {out}: {os.path.getsize(out) / 1024.0:.1f} KB")
    print("Done!")


if __name__ == "__main__":
    main()
