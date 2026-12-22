# Realistic Water Reflection & Over-Under Split-Shot Banners

Experiments in physically based water graphics for use as a GitHub profile banner.

## 0. Over-Under Dome-Port Split-Shot (`split-shot.webp` — 838 KB)

Half-above, half-below water optical render (`960×280`, 48 seamless frames @ 16 fps) combining:
- **Curved glass meniscus** with specular rim, dark refracted underside & subtle red/cyan chromatic fringe
- **Snell's Window + Total Internal Reflection (TIR)** silver wave underside ripples
- **Volumetric diagonal crepuscular god rays** refracted from the sun
- **Beer-Lambert spectral absorption** (red absorbs fastest → deep emerald/sapphire)
- **Domain-warped caustic web** projected onto the seabed + backlit drifting micro-bubbles

![Over-Under Split-Shot Banner — WebP](./split-shot.webp)

### GIF fallback (`split-shot.gif`)
![Over-Under Split-Shot Banner — GIF](./split-shot.gif)

---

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
