"""
Physically Based 3D Dusk Water Reflection Banner Generator (v2)
================================================================
Upgraded optical engine featuring:
  - Real 3D camera ray-plane intersection (virtual telephoto lens)
  - 14-octave directional capillary & swell wave field with exact
    integer loop harmonics (100% seamless loop)
  - True 3D mirror reflection ray R = D - 2(D·N)N
  - Bilinear-filtered HDR sky sampling (zero pixel stair-stepping!)
  - Multi-octave fBm cirrus & altostratus clouds lit warmly from beneath
  - Atmospheric mist ribbon along the distant Western Ghats ridges
  - Faint stars in the darker left zenith + small birds on the moon side
  - Dual-lobe GGX specular moon glitter path + distance roughness anti-aliasing
  - Schlick Fresnel reflectance (F0 = 0.02) + deep water absorption
  - ACES Filmic tone mapping + static spatial dithering

Usage:
    python3 generate_water.py
Outputs:
    water-banner.webp       (compact 24-bit seamless animated loop)
    water-banner.gif        (universal animated GIF fallback)
    water-banner-still.png  (full-quality reference PNG)
"""

import math
import os
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------- Configuration ----------------
W, H = 960, 260
HORIZON_Y = 144          # Sky rows: [0, HORIZON_Y), Water rows: [HORIZON_Y, H)
MOON_X = 796.0
MOON_Y = 66.0
MOON_R = 24.0
FRAMES = 60              # Seamless 3.0s loop @ 20 fps
FPS = 20
TWO_PI = 2.0 * math.pi

# Camera & optics
CAM_HEIGHT = 2.6         # Virtual camera height above water (meters)
FOCAL_PX = 980.0         # Telephoto focal length in px (natural compression!)
F0 = 0.02                # Water Fresnel reflectance at normal incidence
DEEP_WATER = np.array([0.004, 0.015, 0.022], dtype=np.float32)

# 16 directional wave components: (angle_rad, wavelength_m, steepness, int_cycles)
# Wider angular spread breaks horizontal striping into organic 3D lake wavelets!
WAVES = [
    # Broad lazy swells
    (1.48,  28.0, 0.026, 1),
    (1.92,  21.0, 0.020, 1),
    (1.06,  15.5, 0.017, 1),
    (2.24,  11.8, 0.014, 2),
    # Mid interlocking wind waves
    (0.86,   8.6, 0.013, 2),
    (1.68,   6.4, 0.012, 2),
    (2.42,   5.0, 0.010, 3),
    (1.22,   3.9, 0.009, 3),
    # Cross-chop & capillary wavelets (breaks up linear bands!)
    (0.72,   2.9, 0.0075, 3),
    (2.08,   2.2, 0.0062, 4),
    (1.42,   1.7, 0.0052, 4),
    (2.58,   1.3, 0.0042, 4),
    (0.96,   0.98, 0.0033, 5),
    (1.88,   0.74, 0.0026, 5),
    (1.18,   0.56, 0.0020, 6),
    (2.30,   0.42, 0.0015, 6),
]

# Delicate soaring birds strictly on the moon side
BIRDS = [
    (38,  -8, 0.40, -12),
    (74, -20, 0.26,  10),
    (-28, -24, 0.22, 15),
    (-54, -36, 0.15, -9),
]


def load_font(candidates, size):
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


# ---------------- Smooth Value Noise & fBm (for real clouds & ridges) ----------------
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
        x = x * 1.05 + 17.3
        y = y * 1.05 + 9.1
        freq *= 2.02
        amp *= 0.5
    return val


def build_ridge_height(x):
    """Natural fractal-detailed Western Ghats silhouette (far & near layers)."""
    xn = x / W
    far_macro = (
        16.0 * np.exp(-((xn - 0.14) / 0.15) ** 2)
        + 27.0 * np.exp(-((xn - 0.42) / 0.17) ** 2)
        + 21.0 * np.exp(-((xn - 0.68) / 0.16) ** 2)
        + 15.0 * np.exp(-((xn - 0.91) / 0.13) ** 2)
    )
    far_detail = (fbm(xn * 6.5, np.full_like(xn, 1.3), octaves=4) - 0.45) * 14.0
    far = far_macro + far_detail

    near_macro = (
        10.0 * np.exp(-((xn - 0.04) / 0.11) ** 2)
        + 12.5 * np.exp(-((xn - 0.30) / 0.14) ** 2)
        + 10.5 * np.exp(-((xn - 0.55) / 0.13) ** 2)
        + 13.5 * np.exp(-((xn - 0.94) / 0.12) ** 2)
    )
    near_detail = (fbm(xn * 9.0, np.full_like(xn, 4.7), octaves=4) - 0.45) * 8.0
    near = near_macro + near_detail
    return np.clip(far, 2.0, 44.0), np.clip(near, 1.0, 26.0)


def build_sky_hdr():
    """Precompute rich HDR linear dusk sky, backlit fBm clouds, moon, stars, and ridges."""
    sy = np.arange(HORIZON_Y, dtype=np.float32)[:, None]
    sx = np.arange(W, dtype=np.float32)[None, :]
    sx, sy = np.broadcast_arrays(sx, sy)

    t = np.clip((HORIZON_Y - sy) / HORIZON_Y, 0.0, 1.0)

    # Rich dusk sky gradient: deep midnight-teal zenith -> slate -> muted peach/amber horizon
    zenith = np.array([0.009, 0.032, 0.052], dtype=np.float32)
    mid_sky = np.array([0.026, 0.092, 0.126], dtype=np.float32)
    hor_cool = np.array([0.095, 0.190, 0.215], dtype=np.float32)
    hor_warm = np.array([0.56, 0.31, 0.14], dtype=np.float32)

    s1 = np.power(t, 0.62)[..., None]
    col = mid_sky * (1.0 - s1) + zenith * s1
    hb = np.exp(-t * 4.4)[..., None]
    col = col * (1.0 - hb) + hor_cool * hb

    # Azimuthal twilight warm scatter under moon
    dx = sx - MOON_X
    dy = sy - MOON_Y
    dist = np.sqrt(dx * dx + dy * dy)
    az = np.exp(-(dx / 320.0) ** 2)[..., None]
    col = col + hor_warm * az * np.exp(-t * 3.0)[..., None] * 1.10

    # Faint stars in the darker upper-left zenith (realistic dusk magnitude)
    rng = np.random.default_rng(101)
    for _ in range(38):
        st_x = int(rng.uniform(18, W - 40))
        st_y = int(rng.uniform(8, HORIZON_Y * 0.56))
        # Fade stars near the bright moon halo
        d_m = math.hypot(st_x - MOON_X, st_y - MOON_Y)
        if d_m < 140:
            continue
        vis = float(rng.uniform(0.18, 0.62)) * min(1.0, (d_m - 140) / 220.0)
        col[st_y, st_x] += np.array([0.9, 0.94, 1.0], dtype=np.float32) * vis

    # Multi-octave fBm perspective-projected clouds lit warmly from beneath!
    cz = 1.0 / (t + 0.14)
    cu = (sx - W * 0.5) * cz * 0.0022 + 3.4
    cv = cz * 0.42 + 1.1
    cn = fbm(cu * 1.6, cv * 1.2, octaves=5)
    c_density = np.clip((cn - 0.46) / 0.34, 0.0, 1.0)
    c_density *= np.clip(t / 0.16, 0.0, 1.0) * np.clip((1.0 - t) / 0.25, 0.0, 1.0)

    # Cloud underside lighting (silver-gold near moon, cool slate away)
    c_lit_dir = np.clip((fbm(cu * 1.6 + 0.18, cv * 1.2 + 0.08, octaves=4) - cn) * 3.2 + 0.5, 0.0, 1.0)
    moon_prox = np.exp(-dist / 240.0)
    c_dark = np.array([0.022, 0.048, 0.064], dtype=np.float32)
    c_silver = np.array([0.26, 0.31, 0.33], dtype=np.float32)
    c_gold = np.array([1.25, 0.80, 0.42], dtype=np.float32)
    c_color = c_dark + (c_silver * 0.55 + c_gold * (moon_prox[..., None] * 0.88)) * (0.28 + 0.72 * c_lit_dir[..., None])
    col = col * (1.0 - (c_density * 0.68)[..., None]) + c_color * (c_density * 0.68)[..., None]

    # Moon Mie scattering halo + crisp HDR disc with realistic soft mare shading
    halo_core = np.exp(-(dist / (MOON_R * 2.0)) ** 1.35)
    halo_mid = np.exp(-(dist / (MOON_R * 5.2)) ** 1.18)
    halo_wide = np.exp(-(dist / (MOON_R * 11.0)) ** 1.1)
    col = col + np.array([1.55, 1.14, 0.66], dtype=np.float32) * (halo_core * 0.48)[..., None]
    col = col + np.array([0.46, 0.34, 0.22], dtype=np.float32) * (halo_mid * 0.36)[..., None]
    col = col + np.array([0.14, 0.13, 0.11], dtype=np.float32) * (halo_wide * 0.26)[..., None]

    disc = np.clip((MOON_R + 0.7 - dist) / 1.4, 0.0, 1.0)
    limb = np.sqrt(np.clip(1.0 - (dist / MOON_R) ** 2, 0.0, 1.0))
    m_noise = fbm((dx / MOON_R) * 2.8 + 4.2, (dy / MOON_R) * 2.8 + 1.9, octaves=4)
    mare = 0.78 + 0.26 * m_noise
    moon_hdr = np.array([3.3, 2.82, 2.05], dtype=np.float32) * ((0.76 + 0.30 * limb) * mare)[..., None]
    col = col * (1.0 - disc[..., None]) + moon_hdr * disc[..., None]

    # Layered fractal mountain ridges with atmospheric haze & mist ribbon!
    far_h, near_h = build_ridge_height(sx)
    far_top = HORIZON_Y - far_h
    far_mask = np.clip((sy - far_top + 0.6) / 1.2, 0.0, 1.0)
    far_col = np.array([0.018, 0.048, 0.060], dtype=np.float32) + np.array([0.055, 0.038, 0.020], dtype=np.float32) * az
    col = col * (1.0 - far_mask[..., None]) + far_col * far_mask[..., None]

    # Soft valley mist ribbon hugging the base of the far ridge
    mist_band = np.exp(-((sy - (HORIZON_Y - 7.0)) / 5.5) ** 2) * (0.55 + 0.45 * fbm(sx * 0.012, sy * 0.04, octaves=3))
    mist_col = np.array([0.14, 0.22, 0.23], dtype=np.float32) + np.array([0.28, 0.19, 0.10], dtype=np.float32) * az
    col = col + mist_col * (mist_band * 0.38)[..., None]

    near_top = HORIZON_Y - near_h
    near_mask = np.clip((sy - near_top + 0.6) / 1.2, 0.0, 1.0)
    near_col = np.array([0.005, 0.016, 0.022], dtype=np.float32) + np.array([0.012, 0.009, 0.005], dtype=np.float32) * az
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
    dx = 3.8 * math.sin(phase)
    dy = -2.2 * math.cos(phase)
    for i, (ox, oy, sc, deg) in enumerate(BIRDS):
        ang = math.radians(deg + 2.0 * math.sin(phase + i * 1.3))
        ca, sa = math.cos(ang), math.sin(ang)
        cx = MOON_X + ox + dx * (0.6 + 0.4 * sc)
        cy = MOON_Y + oy + dy * (0.6 + 0.4 * sc)
        poly = []
        for bx, by in pts:
            flap = (abs(bx) / 36.0) * 4.2 * math.sin(phase * 2.0 + i * 1.1) if abs(bx) > 10 else 0.0
            sx, sy = bx * sc, (by + flap) * sc
            poly.append((cx + sx * ca - sy * sa, cy + sx * sa + sy * ca))
        draw.polygon(poly, fill=255)
    return np.asarray(img, dtype=np.float32) / 255.0


def bilinear_sample(img, fx, fy):
    """Smooth bilinear HDR sky lookup (eliminates jagged reflection stair-steps)."""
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
    f_t = load_font(serif, 42)
    f_s = load_font(sans, 10.5)
    t_img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(t_img).text((48, 42), "Kunal Chaugule", font=f_t, fill=255)
    s_img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(s_img).text((50, 94), "COMPUTATIONAL IMAGING   ·   COMPUTER VISION   ·   GRAPHICS", font=f_s, fill=220)
    return np.asarray(t_img, dtype=np.float32) / 255.0, np.asarray(s_img, dtype=np.float32) / 255.0


def precompute_water_geometry():
    """Real 3D camera ray-plane intersection coordinates for every water pixel."""
    wy = np.arange(HORIZON_Y, H, dtype=np.float32)[:, None]
    wx = np.arange(W, dtype=np.float32)[None, :]
    wx, wy = np.broadcast_arrays(wx, wy)

    # Camera ray direction D = (dx, dy, dz) in world space (+z away, +y up, +x right)
    rx = (wx - W * 0.5) / FOCAL_PX
    ry = (HORIZON_Y - wy - 0.35) / FOCAL_PX      # strictly negative below horizon
    rz = np.ones_like(rx)
    rlen = np.sqrt(rx * rx + ry * ry + rz * rz)
    dx, dy, dz = rx / rlen, ry / rlen, rz / rlen

    # Intersect water plane y = 0 from camera y = CAM_HEIGHT
    t_hit = -CAM_HEIGHT / np.minimum(dy, -1e-4)
    xw = dx * t_hit
    zw = dz * t_hit

    # Moon light direction unit vector (pointing toward the moon in 3D space!)
    lmx = (MOON_X - W * 0.5) / FOCAL_PX
    lmy = (HORIZON_Y - MOON_Y) / FOCAL_PX
    lmz = 1.0
    lml = math.sqrt(lmx * lmx + lmy * lmy + lmz * lmz)
    L = (lmx / lml, lmy / lml, lmz / lml)

    # Approximate pixel footprint size on the water for distance roughness anti-aliasing!
    footprint = t_hit / FOCAL_PX

    return dx, dy, dz, xw, zw, t_hit, footprint, L


def render_frame(frame_idx, sky_static, wgeo, text_mask, sub_mask, static_dither):
    phase = TWO_PI * (frame_idx / FRAMES)
    dx, dy, dz, xw, zw, t_hit, footprint, L = wgeo

    # Sky + gliding birds
    bird_mask = build_bird_mask(phase)
    sky = sky_static * (1.0 - bird_mask[..., None]) + np.array([0.005, 0.012, 0.017], dtype=np.float32) * bird_mask[..., None]

    # Sum directional wave gradients (dh/dx, dh/dz) in TRUE world meters!
    dhdx = np.zeros_like(xw)
    dhdz = np.zeros_like(zw)
    for ang, wl, steep, cyc in WAVES:
        k = TWO_PI / wl
        kx = math.cos(ang) * k
        kz = math.sin(ang) * k
        nyquist_fade = np.exp(-((footprint * k) ** 2) * 0.24)
        amp_k = steep * nyquist_fade
        arg = kx * xw + kz * zw - cyc * phase
        c = np.cos(arg)
        dhdx += amp_k * math.cos(ang) * c * 1.35
        dhdz += amp_k * math.sin(ang) * c

    # Construct true unit surface normal N = normalize(-dhdx, 1, -dhdz)
    nx = -dhdx
    nz = -dhdz
    nlen = np.sqrt(nx * nx + 1.0 + nz * nz)
    nx /= nlen
    ny = 1.0 / nlen
    nz /= nlen

    # Clamp grazing view dot product & compute Schlick Fresnel reflectance
    dn = dx * nx + dy * ny + dz * nz
    ndv = np.clip(-dn, 0.002, 1.0)
    fresnel = F0 + (1.0 - F0) * np.power(1.0 - ndv, 5.0)

    # True 3D mirror reflection ray: R = D - 2 (D·N) N
    rx = dx - 2.0 * dn * nx
    ry = np.maximum(dy - 2.0 * dn * ny, 0.001)   # bounce upward toward sky hemisphere
    rz = np.maximum(dz - 2.0 * dn * nz, 0.05)

    # Project reflected ray back into sky image coordinates (smooth bilinear lookup!)
    px_r = W * 0.5 + (rx / rz) * FOCAL_PX
    py_r = HORIZON_Y - (ry / rz) * FOCAL_PX
    refl_col = bilinear_sample(sky, px_r, py_r)

    # True 3D GGX Dual-Lobe Specular Moonlight Glitter!
    vx, vy, vz = -dx, -dy, -dz
    hx = vx + L[0]
    hy = vy + L[1]
    hz = vz + L[2]
    hlen = np.sqrt(hx * hx + hy * hy + hz * hz + 1e-6)
    hx /= hlen
    hy /= hlen
    hz /= hlen
    ndh = np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0)

    # Distance-adapted microfacet roughness keeps far horizon silky & breaks moonlight into organic facets!
    alpha_sharp = np.clip(0.026 + footprint * 0.065, 0.026, 0.115)
    alpha_broad = np.clip(0.115 + footprint * 0.095, 0.115, 0.22)
    spec_sharp = ggx_ndf(ndh, alpha_sharp) * fresnel
    spec_broad = ggx_ndf(ndh, alpha_broad) * fresnel
    moon_spec = (
        np.array([1.05, 0.80, 0.50], dtype=np.float32) * np.clip(spec_broad * 0.085, 0.0, 1.35)[..., None]
        + np.array([2.7, 2.30, 1.65], dtype=np.float32) * np.clip(spec_sharp * 0.036, 0.0, 3.6)[..., None]
    )

    # Subsurface emerald scatter on sunlit wave crests near camera
    crest_scatter = np.clip(-dhdz * 3.5 + 0.15, 0.0, 1.0) * np.exp(-t_hit / 42.0)
    sss_col = np.array([0.012, 0.048, 0.052], dtype=np.float32) * crest_scatter[..., None]

    # Combine reflection + deep absorption + subsurface + GGX moon glitter
    water = (DEEP_WATER + sss_col) * (1.0 - fresnel[..., None]) + refl_col * fresnel[..., None] + moon_spec

    # Subtle atmospheric horizon blending (fuses distant water cleanly into mist!)
    atm = np.clip((t_hit - 120.0) / 380.0, 0.0, 0.35)
    hor_mist = np.array([0.045, 0.095, 0.105], dtype=np.float32)
    water = water * (1.0 - atm[..., None]) + hor_mist * atm[..., None]

    # Gentle foreground edge vignette for calm grounded framing
    row_v = np.linspace(0.0, 1.0, H - HORIZON_Y, dtype=np.float32)[:, None, None]
    water *= (1.0 - 0.18 * np.power(row_v, 2.0))

    frame = np.vstack([sky, water])

    # Crisp static typography in calm upper-left zenith
    title_col = np.array([1.16, 1.13, 1.05], dtype=np.float32)
    sub_col = np.array([0.54, 0.68, 0.72], dtype=np.float32)
    frame = frame * (1.0 - text_mask[..., None]) + title_col * text_mask[..., None]
    frame = frame * (1.0 - sub_mask[..., None]) + sub_col * sub_mask[..., None]

    # ACES Filmic tone mapping + gamma + subtle vignette
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    vig = 1.0 - 0.14 * np.clip(((xx - W * 0.5) / (W * 0.56)) ** 2 + ((yy - H * 0.5) / (H * 0.65)) ** 2, 0.0, 1.3)
    mapped = aces_tonemap(frame * vig[..., None] * 1.18)
    srgb = np.power(mapped, 1.0 / 2.2)
    srgb = np.clip(srgb + static_dither, 0.0, 1.0)
    return (srgb * 255.0).astype(np.uint8)


def main():
    print("Precomputing HDR dusk sky, fBm clouds & 3D water rays...")
    sky_static = build_sky_hdr()
    wgeo = precompute_water_geometry()
    text_mask, sub_mask = build_text_masks()
    rng = np.random.default_rng(42)
    static_dither = (rng.random((H, W, 3), dtype=np.float32) - 0.5) * 0.0045

    os.makedirs("wframes", exist_ok=True)
    for i in range(FRAMES):
        arr = render_frame(i, sky_static, wgeo, text_mask, sub_mask, static_dither)
        img = Image.fromarray(arr, mode="RGB")
        img.save(f"wframes/f_{i:03d}.png")
        if i == 0:
            img.save("water-banner-still.png")
        if (i + 1) % 20 == 0:
            print(f"  rendered {i + 1}/{FRAMES} frames")

    print("Encoding water-banner.webp (24-bit seamless loop)...")
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", "wframes/f_%03d.png",
        "-c:v", "libwebp", "-lossless", "0", "-q:v", "82", "-preset", "photo",
        "-loop", "0", "water-banner.webp"
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print("Encoding water-banner.gif (optimized palette)...")
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", "wframes/f_%03d.png",
        "-vf", "palettegen=max_colors=160:stats_mode=diff",
        "wframes/palette.png"
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", "wframes/f_%03d.png",
        "-i", "wframes/palette.png",
        "-lavfi", "paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
        "-loop", "0", "water-banner.gif"
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for fn in os.listdir("wframes"):
        os.remove(os.path.join("wframes", fn))
    os.rmdir("wframes")

    for out in ["water-banner-still.png", "water-banner.webp", "water-banner.gif"]:
        print(f"  {out}: {os.path.getsize(out) / 1024.0:.1f} KB")
    print("Done!")


if __name__ == "__main__":
    main()
