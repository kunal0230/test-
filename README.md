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

## 1. Physically Based 3D Water Reflection — v3 Cinema Grade (`water-banner-v3.webp` — 1.6 MB)

Offline cinema-grade optical water render (`2×` supersampled `1920×520` → Lanczos downscale to `960×260`, 60 seamless frames @ 20 fps):
- **True 3D camera ray-plane intersection** (`CAM_HEIGHT = 2.75 m`, virtual telephoto lens)
- **18-octave directional wave field** spread across diagonals for organic overlapping swells + exact integer loop harmonics
- **Spatial wind "catspaw" modulation** (glassy calm pockets alongside rippled gusts)
- **Analytical normals + Nyquist pixel-footprint anti-aliasing** + **true 3D mirror ray** `R = D - 2(D·N)N` with bilinear HDR sky sampling
- **3-layer fractal Western Ghats ridges** with aerial perspective & dual valley mist ribbons
- **Perspective-projected fBm backlit clouds**, soft zenith stars & textured HDR moon with lunar mare detail
- **Distance-adapted dual-lobe GGX specular glitter** + **Schlick Fresnel** ($F_0 = 0.02$) + **subsurface emerald scatter**
- **HDR highlight bloom + restrained local anamorphic flare**, optical vignette, ACES Filmic tone mapping, teal/amber split-tone film grade & static monochrome grain
- **Post-bloom crisp `2×` Georgia typography** in calm left negative space

![Water Reflection Banner v3 — WebP](./water-banner-v3.webp)

### GIF fallback (`water-banner-v3.gif`)
![Water Reflection Banner v3 — GIF](./water-banner-v3.gif)

### Previous iteration — v2 (`water-banner-v2.webp` — 1.7 MB)
![Water Reflection Banner v2 — WebP](./water-banner-v2.webp)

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
