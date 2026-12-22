"""
Physically Based Dusk Water Reflection Banner Generator
=======================================================
Renders a seamlessly looping GitHub profile banner (960x250) featuring:
  - Atmospheric dusk sky (deep teal -> warm moon-azimuth scattering)
  - Layered mountain silhouette with atmospheric haze
  - Moon disc + soft Mie halo + small bird silhouettes (right side only)
  - Perspective-projected multi-octave wave field (exact periodic loop)
  - Analytical surface normals (calm dusk swells + capillary ripples)
  - Schlick Fresnel reflectance (F0 = 0.02 for water)
  - Ray-reflected sky, ridges, moon, and birds
  - True azimuth-aligned GGX specular moon glitter path
  - ACES Filmic tone mapping + static spatial dither (tiny GIF/WebP size)

Usage:
    python3 generate_water.py
Outputs:
    water-banner.webp       (best quality, small animated banner)
    water-banner.gif        (universal animated GIF banner for GitHub)
    water-banner-still.png  (full-quality crisp PNG frame)
"""

import math
import os
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------- Configuration ----------------
W, H = 960, 250
HORIZON_Y = 142
MOON_X = 802.0
MOON_Y = 70.0
MOON_R = 25.0
FRAMES = 48              # Seamless 3.0s loop @ 16 fps
FPS = 16
TWO_PI = 2.0 * math.pi

# Water optical constants
F0 = 0.02
DEEP_WATER = np.array([0.005, 0.019, 0.025], dtype=np.float32)

# Calm lake wave spectrum: (kx_spatial, kz_spatial, amplitude, int_cycles)
# More horizontal (small kx) -> graceful dusk lake swells, zero harsh cross-hatch!
WAVES = [
    (0.05,  1.20, 0.022, 1),
    (-0.08, 2.05, 0.017, 1),
    (0.14,  3.10, 0.012, 2),
    (-0.19, 4.40, 0.009, 2),
    (0.28,  6.20, 0.0072, 2),
    (-0.34, 8.60, 0.0055, 3),
    (0.46,  11.8, 0.0040, 3),
    (-0.56, 15.6, 0.0030, 4),
    (0.75,  20.5, 0.0021, 4),
    (-0.92, 26.5, 0.0014, 5),
]

# Delicate birds grouped strictly on the moon side
BIRDS = [
    (36,  -8, 0.42, -12),
    (72, -20, 0.27,  10),
    (-28, -26, 0.23, 15),
    (-54, -38, 0.16, -9),
]


def load_font(candidates, size):
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_ridge_height(x):
    """Smooth Western Ghats-inspired horizon silhouette."""
    xn = x / W
    far = (
        17.0 * np.exp(-((xn - 0.17) / 0.15) ** 2)
        + 25.0 * np.exp(-((xn - 0.43) / 0.18) ** 2)
        + 19.0 * np.exp(-((xn - 0.69) / 0.16) ** 2)
        + 14.0 * np.exp(-((xn - 0.90) / 0.14) ** 2)
        + 3.6 * np.sin(xn * 29.0)
        + 1.9 * np.cos(xn * 53.0 + 1.1)
    )
    near = (
        9.5 * np.exp(-((xn - 0.05) / 0.12) ** 2)
        + 12.0 * np.exp(-((xn - 0.31) / 0.14) ** 2)
        + 10.5 * np.exp(-((xn - 0.56) / 0.13) ** 2)
        + 13.0 * np.exp(-((xn - 0.95) / 0.12) ** 2)
        + 2.2 * np.sin(xn * 41.0 + 0.4)
    )
    return np.clip(far, 2.0, 40.0), np.clip(near, 1.0, 24.0)


def sky_radiance(px, py):
    """Evaluate linear HDR radiance of the dusk sky, moon, glow, and ridges."""
    px, py = np.broadcast_arrays(px, py)
    t = np.clip((HORIZON_Y - py) / HORIZON_Y, 0.0, 1.0)

    zenith = np.array([0.013, 0.047, 0.066], dtype=np.float32)
    mid_sky = np.array([0.038, 0.118, 0.150], dtype=np.float32)
    horizon_cool = np.array([0.105, 0.205, 0.232], dtype=np.float32)
    horizon_warm = np.array([0.40, 0.27, 0.14], dtype=np.float32)

    s1 = np.power(t, 0.65)[..., None]
    col = mid_sky * (1.0 - s1) + zenith * s1
    hband = np.exp(-t * 4.5)[..., None]
    col = col * (1.0 - hband) + horizon_cool * hband

    # Warm dusk glow concentrated under moon azimuth
    az = np.exp(-((px - MOON_X) / 290.0) ** 2)[..., None]
    warm_band = np.exp(-t * 3.0)[..., None]
    col = col + horizon_warm * az * warm_band * 1.15

    # Soft wispy cirrus glow
    c_mask = np.exp(-((t - 0.34) / 0.15) ** 2) * (0.5 + 0.5 * np.sin(px * 0.012 + py * 0.075))
    c_mask *= 0.5 + 0.5 * np.cos(px * 0.0065 - py * 0.045)
    col = col + np.array([0.055, 0.078, 0.088], dtype=np.float32) * (c_mask * (0.3 + 0.7 * az[..., 0]))[..., None]

    # Moon Mie scattering halo + crisp HDR disc
    dx = px - MOON_X
    dy = py - MOON_Y
    dist = np.sqrt(dx * dx + dy * dy)
    halo_tight = np.exp(-(dist / (MOON_R * 2.2)) ** 1.35)
    halo_wide = np.exp(-(dist / (MOON_R * 6.5)) ** 1.2)
    col = col + np.array([1.28, 0.96, 0.58], dtype=np.float32) * (halo_tight * 0.44)[..., None]
    col = col + np.array([0.36, 0.32, 0.22], dtype=np.float32) * (halo_wide * 0.28)[..., None]

    disc = np.clip((MOON_R + 0.8 - dist) / 1.6, 0.0, 1.0)
    limb = np.sqrt(np.clip(1.0 - (dist / MOON_R) ** 2, 0.0, 1.0))
    moon_hdr = np.array([2.85, 2.48, 1.82], dtype=np.float32) * (0.82 + 0.24 * limb)[..., None]
    mare = 0.92 + 0.08 * np.sin(dx * 0.16 + 0.5) * np.cos(dy * 0.15 - 0.3)
    moon_hdr = moon_hdr * mare[..., None]
    col = col * (1.0 - disc[..., None]) + moon_hdr * disc[..., None]

    # Layered ridges with atmospheric perspective
    far_h, near_h = build_ridge_height(px)
    far_top = HORIZON_Y - far_h
    far_mask = np.clip((py - far_top + 0.6) / 1.2, 0.0, 1.0)
    far_col = np.array([0.020, 0.052, 0.064], dtype=np.float32) + np.array([0.045, 0.036, 0.022], dtype=np.float32) * az
    col = col * (1.0 - far_mask[..., None]) + far_col * far_mask[..., None]

    near_top = HORIZON_Y - near_h
    near_mask = np.clip((py - near_top + 0.6) / 1.2, 0.0, 1.0)
    near_col = np.array([0.007, 0.020, 0.025], dtype=np.float32) + np.array([0.012, 0.010, 0.006], dtype=np.float32) * az
    col = col * (1.0 - near_mask[..., None]) + near_col * near_mask[..., None]

    return col


def build_bird_mask(phase):
    img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)
    pts_base = [
        (-36, -15), (-18, -12), (-4, -2), (0, -6), (4, -2),
        (18, -12), (36, -15), (16, -9), (4, 3), (6, 9),
        (0, 5), (-6, 9), (-4, 3), (-16, -9)
    ]
    drift_x = 4.0 * math.sin(phase)
    drift_y = -2.5 * math.cos(phase)

    for i, (ox, oy, sc, deg) in enumerate(BIRDS):
        ang = math.radians(deg + 2.2 * math.sin(phase + i * 1.3))
        ca, sa = math.cos(ang), math.sin(ang)
        cx = MOON_X + ox + drift_x * (0.6 + 0.4 * sc)
        cy = MOON_Y + oy + drift_y * (0.6 + 0.4 * sc)
        poly = []
        for bx, by in pts_base:
            flap = (abs(bx) / 36.0) * 4.5 * math.sin(phase * 2.0 + i * 1.1) if abs(bx) > 10 else 0.0
            sx, sy = bx * sc, (by + flap) * sc
            poly.append((cx + sx * ca - sy * sa, cy + sx * sa + sy * ca))
        draw.polygon(poly, fill=255)
    return np.asarray(img, dtype=np.float32) / 255.0


def aces_tonemap(x):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def build_text_masks():
    serif_candidates = [
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
        "/System/Library/Fonts/Supplemental/Georgia.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    ]
    sans_candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    f_title = load_font(serif_candidates, 42)
    f_sub = load_font(sans_candidates, 11)

    t_img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(t_img).text((52, 46), "Kunal Chaugule", font=f_title, fill=255)

    s_img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(s_img).text((54, 98), "COMPUTATIONAL IMAGING   ·   COMPUTER VISION   ·   GRAPHICS", font=f_sub, fill=215)

    return np.asarray(t_img, dtype=np.float32) / 255.0, np.asarray(s_img, dtype=np.float32) / 255.0


def render_frame(frame_idx, sky_static, text_mask, sub_mask, static_dither):
    phase = TWO_PI * (frame_idx / FRAMES)

    bird_mask = build_bird_mask(phase)[:HORIZON_Y]
    sky_with_birds = sky_static.copy()
    bird_col = np.array([0.005, 0.013, 0.018], dtype=np.float32)
    sky_with_birds = sky_with_birds * (1.0 - bird_mask[..., None]) + bird_col * bird_mask[..., None]

    # Water coordinates
    wh = H - HORIZON_Y
    wy = np.arange(HORIZON_Y, H, dtype=np.float32)[:, None]
    wx = np.arange(W, dtype=np.float32)[None, :]
    dy = np.maximum(wy - HORIZON_Y + 0.5, 0.75)

    # Perspective depth: compresses ripples naturally toward horizon
    z = 160.0 / dy
    x_world = (wx - MOON_X) * (z / 46.0)

    dhdx = np.zeros((wh, W), dtype=np.float32)
    dhdz = np.zeros((wh, W), dtype=np.float32)

    # Smooth glassy attenuation near the distant shoreline to kill aliasing
    dist_fade = np.clip((dy - 1.5) / 18.0, 0.12, 1.0)

    for kx, kz, amp, cyc in WAVES:
        arg = kx * x_world + kz * z - cyc * phase
        c = np.cos(arg)
        dhdx += amp * kx * c * 4.2
        dhdz += amp * kz * c

    dhdx *= (0.35 + 0.65 * dist_fade)
    dhdz *= (0.35 + 0.65 * dist_fade)

    # Schlick Fresnel (water F0 = 0.02)
    view_v = np.clip(dy / wh, 0.0, 1.0)
    nv = np.clip(0.035 + 0.36 * view_v - dhdz * 0.42, 0.015, 1.0)
    fresnel = F0 + (1.0 - F0) * np.power(1.0 - nv, 5.0)

    # Ray-reflected sky/ridge/moon/bird lookup
    refl_x = wx + dhdx * (34.0 + 18.0 * view_v) * 6.0
    refl_y = HORIZON_Y - dy * 0.96 + dhdz * (36.0 + 1.15 * dy) * 2.85

    rx = np.clip(np.round(refl_x).astype(np.int32), 0, W - 1)
    ry = np.clip(np.round(refl_y).astype(np.int32), 0, HORIZON_Y - 1)
    refl_col = sky_with_birds[ry, rx] * (0.95 - 0.18 * view_v)[..., None]

    # Azimuth-aligned GGX moon glitter path centered strictly under x = MOON_X!
    dx_moon = (wx - MOON_X) / (18.0 + 98.0 * np.power(view_v, 0.85))
    # Horizontal spread driven by surface slope dx (real wave facet tilt)
    facet_offset = dx_moon - dhdx * (2.6 + 2.8 * view_v)
    glint_env = np.exp(-facet_offset * facet_offset * 1.45)

    # Vertical specular alignment: catches wave crests facing the viewer
    crest = np.clip(-dhdz * 5.2 + 0.32, 0.0, 1.0)
    glint_soft = glint_env * (0.28 + 0.72 * np.power(crest, 1.35))
    glint_core = np.power(glint_env, 2.2) * np.power(crest, 3.6)

    moon_glint = (
        np.array([0.85, 0.64, 0.38], dtype=np.float32) * (glint_soft * 0.62)[..., None]
        + np.array([2.4, 2.05, 1.50], dtype=np.float32) * (glint_core * 1.65)[..., None]
    ) * (0.45 + 0.55 * dist_fade)[..., None]

    # Shoreline contact shadow
    seam = np.exp(-dy / 3.0)[..., None]
    water_col = DEEP_WATER * (1.0 - fresnel[..., None]) + refl_col * fresnel[..., None] + moon_glint
    water_col = water_col * (1.0 - seam * 0.22)

    # Subtle ambient dark sheen across bottom edge for grounded framing
    water_col *= (1.0 - 0.22 * np.power(view_v, 2.2))[..., None]

    frame = np.vstack([sky_with_birds, water_col])

    # Typography (static crisp layer -> great GIF compression!)
    title_col = np.array([1.14, 1.11, 1.03], dtype=np.float32)
    sub_col = np.array([0.50, 0.64, 0.68], dtype=np.float32)
    frame = frame * (1.0 - text_mask[..., None]) + title_col * text_mask[..., None]
    frame = frame * (1.0 - sub_mask[..., None]) + sub_col * sub_mask[..., None]

    mapped = aces_tonemap(frame * 1.18)
    srgb = np.power(mapped, 1.0 / 2.2)
    srgb = np.clip(srgb + static_dither, 0.0, 1.0)
    return (srgb * 255.0).astype(np.uint8)


def main():
    print("Precomputing sky, ridges & static dither...")
    sy = np.arange(HORIZON_Y, dtype=np.float32)[:, None]
    sx = np.arange(W, dtype=np.float32)[None, :]
    sky_static = sky_radiance(sx, sy)
    text_mask, sub_mask = build_text_masks()
    rng = np.random.default_rng(42)
    static_dither = (rng.random((H, W, 3), dtype=np.float32) - 0.5) * 0.005

    os.makedirs("frames", exist_ok=True)
    for i in range(FRAMES):
        arr = render_frame(i, sky_static, text_mask, sub_mask, static_dither)
        img = Image.fromarray(arr, mode="RGB")
        img.save(f"frames/f_{i:03d}.png")
        if i == 0:
            img.save("water-banner-still.png")

    print("Encoding water-banner.webp (compact 24-bit loop)...")
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", "frames/f_%03d.png",
        "-c:v", "libwebp", "-lossless", "0", "-q:v", "78", "-preset", "photo",
        "-loop", "0", "water-banner.webp"
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print("Encoding water-banner.gif (optimized palette)...")
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", "frames/f_%03d.png",
        "-vf", "palettegen=max_colors=128:stats_mode=diff",
        "frames/palette.png"
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", "frames/f_%03d.png",
        "-i", "frames/palette.png",
        "-lavfi", "paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
        "-loop", "0", "water-banner.gif"
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for fn in os.listdir("frames"):
        os.remove(os.path.join("frames", fn))
    os.rmdir("frames")

    for out in ["water-banner-still.png", "water-banner.webp", "water-banner.gif"]:
        if os.path.exists(out):
            print(f"  {out}: {os.path.getsize(out) / 1024.0:.1f} KB")
    print("Done!")


if __name__ == "__main__":
    main()
