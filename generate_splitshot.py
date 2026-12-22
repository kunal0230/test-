"""
Hyper-Realistic Over-Under Dome-Port Split-Shot Banner Generator
================================================================
Physically inspired split-water optical render (960x280, seamless loop):
  1. Above water: Rayleigh/Mie golden-hour sky, warm sun disc, distant ridge,
     tiny soaring birds (sun side only), upper water surface glitter.
  2. Waterline meniscus: Curved glossy glass-port seam with specular lip,
     dark refracted underside, and subtle chromatic dispersion fringe.
  3. Below water:
     - Underside of waves: Snell's Window sky refraction + liquid-silver TIR
     - Beer-Lambert RGB spectral absorption (R absorbs fastest -> deep teal/blue)
     - Volumetric diagonal crepuscular god rays focused by surface waves
     - Caustic interference web projected onto a gentle rocky seabed
     - Drifting backlit marine snow & rising micro-bubbles
  4. ACES Filmic tone mapping + gentle vignette + static spatial dithering.

Usage:
    python3 generate_splitshot.py
Outputs:
    split-shot.webp       (compact 24-bit seamless animated loop)
    split-shot.gif        (universal animated GIF)
    split-shot-still.png  (crisp reference frame)
"""

import math
import os
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------- Configuration ----------------
W, H = 960, 280
MEAN_WL = 136.0          # Mean dome-port waterline height (px)
HORIZON_Y = 104.0        # Distant atmospheric horizon (visible above waterline)
SUN_X = 768.0
SUN_Y = 58.0
SUN_R = 17.0
FRAMES = 48              # Seamless 3.0s loop @ 16 fps
FPS = 16
TWO_PI = 2.0 * math.pi

# Beer-Lambert seawater absorption coefficients (R absorbs fastest!)
SIGMA = np.array([0.55, 0.115, 0.058], dtype=np.float32)

# Small delicate birds strictly on the sun side
BIRDS = [
    (44, -10, 0.34, -11),
    (78, -22, 0.23,  9),
    (-32, -24, 0.19, 14),
]

# Pre-seed subtle suspended marine snow & micro-bubbles (far fewer, softer, more natural)
_rng = np.random.default_rng(2026)
NUM_PARTICLES = 68
PARTICLES = {
    "x": _rng.uniform(0, W, NUM_PARTICLES).astype(np.float32),
    "y": _rng.uniform(MEAN_WL + 14, H - 14, NUM_PARTICLES).astype(np.float32),
    "r": np.power(_rng.uniform(0, 1, NUM_PARTICLES), 3.6) * 2.1 + 0.4,
    "spd": _rng.integers(1, 3, NUM_PARTICLES),
    "ph": _rng.uniform(0, TWO_PI, NUM_PARTICLES),
    "kind": _rng.uniform(0, 1, NUM_PARTICLES),
}


def load_font(candidates, size):
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def waterline_profile(x, phase):
    """Graceful rolling dome-port waterline curve (periodic in phase)."""
    xn = x / W
    wl = (
        MEAN_WL
        + 10.5 * np.sin(xn * TWO_PI * 1.15 - phase)
        + 5.2 * np.sin(xn * TWO_PI * 2.4 + phase * 1.0 + 0.8)
        + 2.4 * np.cos(xn * TWO_PI * 4.3 - phase * 2.0 + 1.5)
        + 1.1 * np.sin(xn * TWO_PI * 8.1 + phase * 2.0)
        - 4.5 * np.exp(-((xn - 0.52) / 0.34) ** 2)
    )
    return wl


def waterline_slope(x, phase):
    """Spatial derivative dwl/dx for realistic meniscus rim lighting."""
    eps = 1.5
    return (waterline_profile(x + eps, phase) - waterline_profile(x - eps, phase)) / (2.0 * eps)


def ridge_height(x):
    """Distant coastal headlands along the horizon."""
    xn = x / W
    h = (
        11.0 * np.exp(-((xn - 0.14) / 0.16) ** 2)
        + 14.5 * np.exp(-((xn - 0.38) / 0.15) ** 2)
        + 8.5 * np.exp(-((xn - 0.62) / 0.12) ** 2)
        + 12.0 * np.exp(-((xn - 0.93) / 0.11) ** 2)
        + 1.8 * np.sin(xn * 37.0)
    )
    return np.clip(h, 0.0, 22.0)


def build_sky(xx, yy):
    """Rich golden-hour dusk sky with Mie sun glow, sunlit clouds, and coastal ridge."""
    t = np.clip((HORIZON_Y - yy) / HORIZON_Y, 0.0, 1.0)

    # Deeper dramatic zenith for crisp white typography + photoreal golden-hour contrast
    zenith = np.array([0.022, 0.085, 0.145], dtype=np.float32)
    mid = np.array([0.068, 0.195, 0.265], dtype=np.float32)
    hor_cool = np.array([0.24, 0.39, 0.44], dtype=np.float32)
    hor_warm = np.array([1.28, 0.72, 0.32], dtype=np.float32)

    s1 = np.power(t, 0.62)[..., None]
    col = mid * (1.0 - s1) + zenith * s1
    hb = np.exp(-t * 3.6)[..., None]
    col = col * (1.0 - hb) + hor_cool * hb

    # Mie scattering glow around sun azimuth
    dx = xx - SUN_X
    dy = yy - SUN_Y
    dist = np.sqrt(dx * dx + dy * dy)
    az = np.exp(-(dx / 300.0) ** 2)[..., None]
    col = col + hor_warm * az * np.exp(-t * 2.5)[..., None] * 0.72

    # Soft sunlit wispy clouds
    c1 = np.exp(-((t - 0.44) / 0.14) ** 2) * np.clip(np.sin(xx * 0.011 + 0.4) * np.cos(xx * 0.0055 - yy * 0.055) + 0.12, 0.0, 1.0)
    c2 = np.exp(-((t - 0.22) / 0.09) ** 2) * np.clip(np.cos(xx * 0.017 + 1.2) * np.sin(xx * 0.008 + yy * 0.07) + 0.18, 0.0, 1.0)
    cloud = (c1 * 0.65 + c2 * 0.48)[..., None]
    cloud_col = np.array([0.30, 0.42, 0.48], dtype=np.float32) + np.array([1.15, 0.74, 0.34], dtype=np.float32) * np.exp(-dist / 250.0)[..., None]
    col = col * (1.0 - cloud * 0.46) + cloud_col * (cloud * 0.46)

    # Solar Mie halo + crisp HDR sun disc
    halo_t = np.exp(-(dist / (SUN_R * 2.3)) ** 1.3)
    halo_w = np.exp(-(dist / (SUN_R * 8.5)) ** 1.15)
    col = col + np.array([2.2, 1.48, 0.76], dtype=np.float32) * (halo_t * 0.7)[..., None]
    col = col + np.array([0.85, 0.58, 0.30], dtype=np.float32) * (halo_w * 0.42)[..., None]

    disc = np.clip((SUN_R + 0.9 - dist) / 1.8, 0.0, 1.0)
    col = col * (1.0 - disc[..., None]) + np.array([5.8, 4.5, 2.9], dtype=np.float32) * disc[..., None]

    # Distant atmospheric coastal silhouette
    rh = ridge_height(xx)
    r_mask = np.clip((yy - (HORIZON_Y - rh) + 0.6) / 1.2, 0.0, 1.0) * np.clip((HORIZON_Y + 0.6 - yy) / 1.2, 0.0, 1.0)
    r_col = np.array([0.025, 0.072, 0.095], dtype=np.float32) + np.array([0.12, 0.075, 0.035], dtype=np.float32) * az
    col = col * (1.0 - r_mask[..., None]) + r_col * r_mask[..., None]

    return col


def build_bird_mask(phase):
    img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)
    pts = [
        (-36, -15), (-18, -12), (-4, -2), (0, -6), (4, -2),
        (18, -12), (36, -15), (16, -9), (4, 3), (6, 9),
        (0, 5), (-6, 9), (-4, 3), (-16, -9)
    ]
    dx = 4.5 * math.sin(phase)
    dy = -2.2 * math.cos(phase)
    for i, (ox, oy, sc, deg) in enumerate(BIRDS):
        ang = math.radians(deg + 2.5 * math.sin(phase + i * 1.4))
        ca, sa = math.cos(ang), math.sin(ang)
        cx, cy = SUN_X + ox + dx * (0.6 + 0.4 * sc), SUN_Y + oy + dy * (0.6 + 0.4 * sc)
        poly = []
        for bx, by in pts:
            flap = (abs(bx) / 36.0) * 5.0 * math.sin(phase * 2.0 + i * 1.2) if abs(bx) > 10 else 0.0
            sx, sy = bx * sc, (by + flap) * sc
            poly.append((cx + sx * ca - sy * sa, cy + sx * sa + sy * ca))
        draw.polygon(poly, fill=255)
    return np.asarray(img, dtype=np.float32) / 255.0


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
    f_t = load_font(serif, 40)
    f_s = load_font(sans, 10)
    t_img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(t_img).text((46, 30), "Kunal Chaugule", font=f_t, fill=255)
    s_img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(s_img).text((48, 76), "COMPUTATIONAL IMAGING  ·  COMPUTER VISION  ·  GRAPHICS", font=f_s, fill=235)
    return np.asarray(t_img, dtype=np.float32) / 255.0, np.asarray(s_img, dtype=np.float32) / 255.0


def caustic_pattern(u, v, phase):
    """Organic multi-scale caustic cell filaments (Voronoi-like ridge interference)."""
    a = np.sin(u * 0.08 + phase) * np.cos(v * 0.06 - phase)
    b = np.sin(u * 0.13 - v * 0.09 + phase * 2.0) * np.cos(u * 0.05 + v * 0.14 - phase)
    c = np.cos(u * 0.045 - v * 0.075 + phase) + np.sin(u * 0.095 + v * 0.045 - phase * 2.0)
    # Sharp web ridges near zero crossings of domain-warped fields
    w1 = 1.0 - np.abs(np.sin((u + a * 11.0 + b * 7.0) * 0.095))
    w2 = 1.0 - np.abs(np.sin((v + b * 10.0 - a * 8.0) * 0.115))
    w3 = 1.0 - np.abs(np.sin((u * 0.7 - v * 0.8 + c * 9.0) * 0.085))
    web = np.maximum(np.power(np.clip(w1 * w2, 0.0, 1.0), 3.0), np.power(np.clip(w2 * w3, 0.0, 1.0), 3.4))
    return np.clip(web, 0.0, 1.0)


def aces_tonemap(x):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def render_frame(frame_idx, yy, xx, sky_static, text_mask, sub_mask, static_dither):
    phase = TWO_PI * (frame_idx / FRAMES)

    # 1. Sky + subtle gliding birds
    bird_mask = build_bird_mask(phase)
    sky = sky_static * (1.0 - bird_mask[..., None]) + np.array([0.02, 0.04, 0.05], dtype=np.float32) * bird_mask[..., None]

    # 2. Above-water surface band (between distant HORIZON_Y and foreground waterline)
    wl_row = waterline_profile(xx[0], phase)[None, :]       # (1, W)
    wl_slp = waterline_slope(xx[0], phase)[None, :]         # (1, W)
    signed_d = yy - wl_row                                  # < 0 air, > 0 water

    # Upper water surface (visible right above meniscus, between HORIZON_Y and wl_row)
    dy_top = np.maximum(yy - HORIZON_Y, 0.6)
    z_top = 80.0 / dy_top
    dh_top = (
        0.045 * np.cos(xx * 0.015 + z_top * 2.6 - phase)
        + 0.028 * np.cos(-xx * 0.024 + z_top * 4.5 + phase)
        + 0.016 * np.cos(xx * 0.042 + z_top * 8.2 - phase * 2.0)
    )
    dhx_top = (
        -0.022 * np.sin(xx * 0.035 + z_top * 3.1 - phase)
        + 0.016 * np.sin(xx * 0.058 - z_top * 6.2 + phase * 2.0)
    )
    v_top = np.clip(dy_top / np.maximum(wl_row - HORIZON_Y, 1.0), 0.0, 1.0)
    fres_top = 0.04 + 0.96 * np.power(1.0 - np.clip(0.08 + 0.45 * v_top - dh_top * 0.6, 0.02, 1.0), 5.0)

    # Reflected sky lookup for top water surface
    rx_t = np.clip(np.round(xx + dhx_top * 55.0).astype(np.int32), 0, W - 1)
    ry_t = np.clip(np.round(HORIZON_Y - dy_top * 1.15 + dh_top * 75.0).astype(np.int32), 0, int(HORIZON_Y) - 1)
    refl_top = sky[ry_t, rx_t]

    # Sparkling sun-glitter path on the UPPER water surface!
    dx_s = (xx - SUN_X) / (16.0 + 78.0 * np.power(v_top, 0.85))
    gl_env = np.exp(-((dx_s - dhx_top * 3.5) ** 2) * 1.35)
    gl_crest = np.clip(-dh_top * 12.0 + 0.35, 0.0, 1.0)
    glitter_top = (
        np.array([1.8, 1.25, 0.62], dtype=np.float32) * (gl_env * np.power(gl_crest, 1.6) * 0.9)[..., None]
        + np.array([3.6, 3.0, 2.1], dtype=np.float32) * (np.power(gl_env, 2.2) * np.power(gl_crest, 3.4) * 1.5)[..., None]
    )
    base_sea_top = np.array([0.025, 0.145, 0.185], dtype=np.float32)
    above_water_sea = base_sea_top * (1.0 - fres_top[..., None]) + refl_top * fres_top[..., None] + glitter_top

    above_mask = (yy >= HORIZON_Y)[..., None].astype(np.float32)
    above_col = sky * (1.0 - above_mask) + above_water_sea * above_mask

    # 3. UNDERWATER VOLUME (deep emerald-sapphire contrast for dramatic god rays!)
    depth = np.maximum(signed_d, 0.0)                      # px below waterline
    depth_m = depth / 20.0                                 # ~0 to 7.4 m visual optical depth
    transmittance = np.exp(-depth_m[..., None] * SIGMA)    # Spectral Beer-Lambert decay!

    # Deep pelagic ambient gradient (dramatic sunlit turquoise -> dark sapphire)
    shallow_col = np.array([0.055, 0.34, 0.38], dtype=np.float32)
    deep_col = np.array([0.002, 0.022, 0.058], dtype=np.float32)
    d_norm = np.clip(depth / (H - MEAN_WL), 0.0, 1.0)[..., None]
    sun_side = np.exp(-((xx - SUN_X) / 420.0) ** 2)[..., None]
    uw = deep_col * (1.0 - np.exp(-d_norm * 2.3)) + shallow_col * np.exp(-d_norm * 2.15) * (0.42 + 0.85 * sun_side)

    # 3a. Snell's Window & turbulent liquid-silver TIR underside right below meniscus
    tir_band = np.exp(-depth / 22.0)
    warp_u = np.sin(xx * 0.024 + depth * 0.18 - phase) * 8.0 + np.cos(xx * 0.051 - depth * 0.31 + phase * 2.0) * 4.5
    und_rip = (
        np.sin((xx + warp_u) * 0.048 + depth * 0.52 - phase * 1.0) * 0.45
        + np.cos((xx - warp_u * 0.7) * 0.095 - depth * 0.68 + phase * 2.0) * 0.35
        + np.sin((xx + warp_u * 1.3) * 0.18 + depth * 1.05 - phase * 2.0) * 0.20
    )
    snell_env = np.exp(-((xx - SUN_X) / 240.0) ** 2)
    snell_col = np.array([1.25, 1.35, 1.02], dtype=np.float32) * (snell_env * np.power(np.clip(und_rip + 0.55, 0.0, 1.0), 1.4))[..., None]
    tir_silver = np.array([0.09, 0.32, 0.36], dtype=np.float32) * np.power(np.clip(-und_rip + 0.55, 0.0, 1.0), 1.6)[..., None]
    tir_spec = np.array([0.65, 0.92, 0.95], dtype=np.float32) * np.power(np.clip(und_rip * 0.8 + 0.3, 0.0, 1.0), 6.0)[..., None]
    uw = uw + (snell_col * 0.78 + tir_silver * 0.95 + tir_spec * 0.55) * tir_band[..., None]

    # 3b. VOLUMETRIC CREPUSCULAR GOD RAYS (high-contrast diagonal refracted shafts!)
    ray_ox = SUN_X + 26.0
    ray_oy = MEAN_WL - 68.0
    rdx = xx - ray_ox
    rdy = np.maximum(yy - ray_oy, 1.0)
    ray_ang = np.arctan2(rdx, rdy)
    shaft_a = np.power(np.clip(np.sin(ray_ang * 17.0 - phase * 1.0) * 0.5 + 0.5, 0.0, 1.0), 5.2)
    shaft_b = np.power(np.clip(np.sin(ray_ang * 29.0 + phase * 2.0 + 1.1) * 0.5 + 0.5, 0.0, 1.0), 6.0)
    shaft_c = np.power(np.clip(np.cos(ray_ang * 11.0 - phase * 1.0 + 2.2) * 0.5 + 0.5, 0.0, 1.0), 4.0)
    shafts = shaft_a * 0.62 + shaft_b * 0.44 + shaft_c * 0.34

    cone = np.exp(-((ray_ang + 0.42) / 0.88) ** 2) + 0.55 * np.exp(-((ray_ang - 0.04) / 0.40) ** 2)
    ray_fade = np.exp(-depth_m * 0.38) * np.clip(depth / 10.0, 0.0, 1.0)
    ray_radiance = np.array([2.25, 2.15, 1.65], dtype=np.float32) * transmittance * (shafts * cone * ray_fade * 1.18)[..., None]
    scatter_glow = np.array([0.16, 0.40, 0.42], dtype=np.float32) * transmittance * (cone * ray_fade * 0.25)[..., None]
    uw = uw + ray_radiance + scatter_glow

    # 3c. Sloped seabed with organic caustic cell web
    xn = xx / W
    bed_h = (
        28.0
        + 14.0 * np.exp(-((xn - 0.72) / 0.26) ** 2)
        + 9.0 * np.exp(-((xn - 0.22) / 0.22) ** 2)
        + 3.5 * np.sin(xn * 22.0 + 0.7)
        + 1.6 * np.cos(xn * 47.0)
    )
    bed_top = H - bed_h
    bed_mask = np.clip((yy - bed_top + 2.5) / 5.0, 0.0, 1.0)
    by = np.maximum(yy - bed_top + 10.0, 1.0)
    bu = (xx - W * 0.5) * (62.0 / (by + 42.0))
    bv = 1200.0 / (by + 30.0)
    caust = caustic_pattern(bu, bv, phase)
    sand_base = np.array([0.025, 0.085, 0.095], dtype=np.float32)
    sand_lit = sand_base * (0.4 + 0.85 * cone[..., None]) + np.array([0.65, 0.95, 0.80], dtype=np.float32) * (caust * (0.35 + 0.95 * sun_side[..., 0]) * 1.15)[..., None] * transmittance
    fog = np.clip((bed_top + 26.0 - yy) / 34.0, 0.0, 0.82)[..., None]
    bed_final = sand_lit * (1.0 - fog) + uw * fog
    uw = uw * (1.0 - bed_mask[..., None]) + bed_final * bed_mask[..., None]

    # 3d. Subtle drifting marine snow & tiny backlit bubbles (much more delicate!)
    p_layer = np.zeros((H, W, 3), dtype=np.float32)
    for k in range(NUM_PARTICLES):
        px_k = (PARTICLES["x"][k] + 6.0 * math.sin(phase + PARTICLES["ph"][k])) % W
        span = H - MEAN_WL - 18.0
        py_k = MEAN_WL + 12.0 + ((PARTICLES["y"][k] - MEAN_WL - (phase / TWO_PI) * span * PARTICLES["spd"][k]) % span)
        r_k = PARTICLES["r"][k]
        if py_k < float(waterline_profile(np.array([px_k]), phase)[0]) + 5.0:
            continue
        x0, x1 = max(0, int(px_k - r_k - 2)), min(W, int(px_k + r_k + 3))
        y0, y1 = max(0, int(py_k - r_k - 2)), min(H, int(py_k + r_k + 3))
        if x1 <= x0 or y1 <= y0:
            continue
        gy, gx = np.ogrid[y0:y1, x0:x1]
        d = np.sqrt((gx - px_k) ** 2 + (gy - py_k) ** 2)
        if PARTICLES["kind"][k] > 0.84:
            alpha = np.exp(-((d - r_k * 0.78) / 0.6) ** 2) * 0.36
            col_p = np.array([0.85, 1.12, 1.05], dtype=np.float32)
        else:
            alpha = np.exp(-(d / max(r_k * 0.85, 0.55)) ** 2) * 0.22
            col_p = np.array([0.65, 0.95, 0.90], dtype=np.float32)
        boost = 0.25 + 0.95 * math.exp(-((px_k - (SUN_X - 180.0)) / 360.0) ** 2)
        p_layer[y0:y1, x0:x1] += col_p * (alpha * boost)[..., None]
    uw = uw + p_layer

    # 4. Composite air/water along the thick curved glass-port meniscus!
    is_water = np.clip((signed_d + 1.2) / 2.4, 0.0, 1.0)[..., None]
    frame = above_col * (1.0 - is_water) + uw * is_water

    # Glossy meniscus glass seam: bright sky specular lip + dark refracted underside + subtle prism fringe
    lip_top = np.exp(-((signed_d + 1.7) / 1.55) ** 2)
    lip_mid = np.exp(-((signed_d - 0.8) / 2.2) ** 2)
    lip_dark = np.exp(-((signed_d - 3.6) / 2.1) ** 2)
    # Catch light strongest along slopes facing the sun
    slope_lit = np.clip(0.55 + wl_slp * 1.8, 0.25, 1.35)
    # Chromatic dispersion hint (tiny red shift on top, cyan shift below!)
    frame = frame * (1.0 - lip_dark[..., None] * 0.62)
    frame = frame + np.array([0.35, 0.55, 0.58], dtype=np.float32) * (lip_mid * 0.45)[..., None]
    frame = frame + np.array([1.35, 1.18, 0.88], dtype=np.float32) * (lip_top * slope_lit * 0.55)[..., None]
    frame[..., 0] += lip_top * 0.14   # subtle red fringe above
    frame[..., 2] += lip_mid * 0.16   # subtle cyan fringe below

    # 5. Clean restrained typography in the calm upper-left sky
    title_col = np.array([1.35, 1.32, 1.24], dtype=np.float32)
    sub_col = np.array([0.92, 0.96, 0.94], dtype=np.float32)
    # Subtle soft drop shadow for legibility against bright morning sky
    shadow_t = np.roll(np.roll(text_mask, 1, axis=0), 1, axis=1)
    shadow_s = np.roll(np.roll(sub_mask, 1, axis=0), 1, axis=1)
    frame = frame * (1.0 - shadow_t[..., None] * 0.35 - shadow_s[..., None] * 0.30)
    frame = frame * (1.0 - text_mask[..., None]) + title_col * text_mask[..., None]
    frame = frame * (1.0 - sub_mask[..., None]) + sub_col * sub_mask[..., None]

    # 6. Soft dome-port peripheral optical vignette + ACES Filmic tone mapping
    vx = (xx - W * 0.5) / (W * 0.55)
    vy = (yy - H * 0.5) / (H * 0.62)
    vig = 1.0 - 0.18 * np.clip(vx * vx + vy * vy, 0.0, 1.4)
    mapped = aces_tonemap(frame * vig[..., None] * 1.08)
    srgb = np.power(mapped, 1.0 / 2.2)
    srgb = np.clip(srgb + static_dither, 0.0, 1.0)
    return (srgb * 255.0).astype(np.uint8)


def main():
    print("Precomputing sky & masks...")
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    xx, yy = np.broadcast_arrays(xx, yy)
    sky_static = build_sky(xx, yy)
    text_mask, sub_mask = build_text_masks()
    rng = np.random.default_rng(7)
    static_dither = (rng.random((H, W, 3), dtype=np.float32) - 0.5) * 0.004

    os.makedirs("split_frames", exist_ok=True)
    for i in range(FRAMES):
        arr = render_frame(i, yy, xx, sky_static, text_mask, sub_mask, static_dither)
        img = Image.fromarray(arr, mode="RGB")
        img.save(f"split_frames/f_{i:03d}.png")
        if i == 0:
            img.save("split-shot-still.png")
        if (i + 1) % 16 == 0:
            print(f"  rendered {i + 1}/{FRAMES} frames")

    print("Encoding split-shot.webp...")
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", "split_frames/f_%03d.png",
        "-c:v", "libwebp", "-lossless", "0", "-q:v", "78", "-preset", "photo",
        "-loop", "0", "split-shot.webp"
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print("Encoding split-shot.gif...")
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", "split_frames/f_%03d.png",
        "-vf", "palettegen=max_colors=128:stats_mode=diff",
        "split_frames/palette.png"
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", "split_frames/f_%03d.png",
        "-i", "split_frames/palette.png",
        "-lavfi", "paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
        "-loop", "0", "split-shot.gif"
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for fn in os.listdir("split_frames"):
        os.remove(os.path.join("split_frames", fn))
    os.rmdir("split_frames")

    for out in ["split-shot-still.png", "split-shot.webp", "split-shot.gif"]:
        print(f"  {out}: {os.path.getsize(out) / 1024.0:.1f} KB")
    print("Done!")


if __name__ == "__main__":
    main()
