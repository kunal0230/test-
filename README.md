# Realistic Water Reflection Banners

Experiments in physically based water reflection graphics for use as a GitHub profile banner.

## 1. Physically Based Animated Water (`water-banner.webp` — 859 KB)

Rendered with analytical wave normals, Schlick Fresnel reflectance ($F_0 = 0.02$), ray-reflected sky/ridges/moon/birds, azimuth-aligned GGX moon-glitter specular column, ACES Filmic tone mapping, and a seamless 3-second periodic loop (`48` frames @ `16 fps`).

![Water Reflection Banner — WebP](./water-banner.webp)

## 2. Universal GIF Version (`water-banner.gif` — 2.2 MB)

Same physically based render quantized to an optimized 128-color palette with static spatial dithering for clean gradients.

![Water Reflection Banner — GIF](./water-banner.gif)

## 3. Pure Vector SVG (`water-reflection.svg` — 3 KB)

Lightweight GitHub-native SVG using animated `<feTurbulence>` + `<feDisplacementMap>` optical refraction on a mirrored dusk scene.

![Water Reflection Banner — SVG](./water-reflection.svg)

---

## Regenerate / Tweak

Requires Python 3, `numpy`, `Pillow`, and `ffmpeg`:

```bash
python3 generate_water.py
```

Key constants at the top of [`generate_water.py`](./generate_water.py):
- `W`, `H`, `HORIZON_Y` — canvas dimensions & horizon row
- `MOON_X`, `MOON_Y`, `MOON_R` — moon position & size
- `WAVES` — `(kx, kz, amplitude, int_cycles)` directional wave spectrum (integer cycles guarantee a seamless loop)
- `F0`, `DEEP_WATER` — Schlick Fresnel base reflectance & water absorption color
