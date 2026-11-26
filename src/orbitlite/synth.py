"""Procedural renderer for spacecraft-like objects in single-channel imagery.

Everything is generated from numpy + PIL; there are no downloads. A scene is
rendered in linear radiance, then passed through a simple sensor model
(PSF, motion smear, shot/read noise, gamma, 8-bit quantisation, ...).

Two presets are provided:

* ``source`` -- the *simulation* domain. Broad domain randomisation over pose,
  lighting, background, optics and noise, but with plain, untextured surfaces.
* ``target`` -- a stand-in for "real" imagery from one specific sensor. It is
  deliberately rendered with effects the source domain never shows (textured
  MLI foil, solar-cell grids, specular glints, column fixed-pattern noise,
  vignetting, stray light, defocus ring PSF, JPEG compression, a different
  size / class mix). It is used as the held-out test domain so a sim-to-real
  style gap can be measured. It is still synthetic -- see the README caveats.

Coordinates: pixel ``i`` covers the continuous interval ``[i, i + 1)``. Boxes
are ``[x1, y1, x2, y2]`` in that continuous frame, so a box covering exactly
pixel columns 3..5 is ``x1=3, x2=6``.
"""

from __future__ import annotations

import io
import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np
from PIL import Image, ImageDraw

from . import CLASSES

SS = 4  # supersampling factor for anti-aliased object rasterisation
BOX_ALPHA_THRESHOLD = 0.3  # pixel coverage needed to count towards a box


# --------------------------------------------------------------------------- #
# Domain configuration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DomainConfig:
    """All randomisation knobs for one rendering domain. Ranges are (lo, hi)."""

    name: str = "source"
    image_size: int = 128
    # scene content
    n_objects_p: tuple[float, ...] = (0.03, 0.37, 0.32, 0.18, 0.10)  # P(0..4 objects attempted)
    class_p: tuple[float, float, float] = (0.45, 0.30, 0.25)
    size_range: tuple[float, float] = (8.0, 48.0)  # extent of sats / rocket bodies, px
    debris_size_range: tuple[float, float] = (6.0, 18.0)
    max_overlap_iou: float = 0.2
    min_visible_fraction: float = 0.4
    min_snr: float = 6.0  # mean predicted SNR over an object's visible pixels to label it
    pixel_snr: float = 3.0  # predicted SNR for a pixel to count towards the box
    # backgrounds
    background_p: tuple[float, float, float] = (0.5, 0.3, 0.2)  # space, limb, earth
    star_count: tuple[int, int] = (0, 250)
    sky_level: tuple[float, float] = (0.0, 0.03)
    earth_albedo: tuple[float, float] = (0.15, 0.6)
    earth_octaves: int = 4
    earth_base_cells: tuple[int, int] = (3, 6)
    # illumination
    phase_angle_deg: tuple[float, float] = (0.0, 140.0)
    ambient: tuple[float, float] = (0.03, 0.15)
    sun_irradiance: tuple[float, float] = (1.0, 2.2)  # object brightness vs. Earth albedo
    sat_bus_albedo: tuple[float, float] = (0.45, 0.95)
    panel_albedo: tuple[float, float] = (0.08, 0.35)
    rocket_albedo: tuple[float, float] = (0.4, 0.9)
    debris_albedo: tuple[float, float] = (0.2, 0.9)
    glint_p: float = 0.1
    mli_texture: bool = False
    panel_grid: bool = False
    # optics / sensor
    psf_sigma: tuple[float, float] = (0.4, 1.4)
    psf_ring_p: float = 0.0
    motion_blur_p: float = 0.2
    motion_len: tuple[float, float] = (1.0, 4.0)
    stray_light_p: float = 0.0
    vignetting: tuple[float, float] = (0.0, 0.0)
    exposure: tuple[float, float] = (0.6, 1.6)
    full_well: tuple[float, float] = (300.0, 4000.0)
    read_noise: tuple[float, float] = (0.002, 0.025)
    column_fpn: tuple[float, float] = (0.0, 0.0)
    hot_pixels: tuple[int, int] = (0, 15)
    black_level: tuple[float, float] = (0.0, 0.0)
    gamma: tuple[float, float] = (1.0, 2.2)
    jpeg_p: float = 0.0
    jpeg_quality: tuple[int, int] = (60, 90)

    def to_dict(self) -> dict:
        return asdict(self)


SOURCE = DomainConfig(name="source")

TARGET = replace(
    SOURCE,
    name="target",
    n_objects_p=(0.03, 0.27, 0.30, 0.24, 0.16),
    class_p=(0.35, 0.40, 0.25),
    size_range=(7.0, 40.0),
    debris_size_range=(6.0, 15.0),
    background_p=(0.35, 0.40, 0.25),
    star_count=(20, 250),
    earth_albedo=(0.25, 0.75),
    earth_octaves=6,
    earth_base_cells=(5, 10),
    phase_angle_deg=(10.0, 150.0),
    ambient=(0.02, 0.10),
    sun_irradiance=(0.9, 2.0),
    sat_bus_albedo=(0.35, 0.9),
    glint_p=0.35,
    mli_texture=True,
    panel_grid=True,
    psf_sigma=(0.7, 1.6),
    psf_ring_p=0.6,
    motion_blur_p=0.4,
    motion_len=(2.0, 6.0),
    stray_light_p=0.35,
    vignetting=(0.1, 0.35),
    exposure=(0.5, 1.3),
    full_well=(400.0, 2500.0),
    read_noise=(0.005, 0.015),
    column_fpn=(0.003, 0.012),
    hot_pixels=(5, 40),
    black_level=(0.002, 0.012),
    gamma=(2.0, 2.4),
    jpeg_p=0.7,
)

DOMAINS = {"source": SOURCE, "target": TARGET}


def get_domain(name: str, image_size: int | None = None) -> DomainConfig:
    cfg = DOMAINS[name]
    return replace(cfg, image_size=image_size) if image_size else cfg


# --------------------------------------------------------------------------- #
# Small numerical helpers
# --------------------------------------------------------------------------- #


def _u(rng: np.random.Generator, lo_hi: tuple[float, float]) -> float:
    return float(rng.uniform(lo_hi[0], lo_hi[1]))


def _logu(rng: np.random.Generator, lo_hi: tuple[float, float]) -> float:
    return float(math.exp(rng.uniform(math.log(lo_hi[0]), math.log(lo_hi[1]))))


def fractal_noise(rng: np.random.Generator, shape: tuple[int, int], base_cells: int, octaves: int) -> np.ndarray:
    """Value-noise fBm in roughly [0, 1], built from bicubically upsampled grids."""
    h, w = shape
    out = np.zeros(shape, np.float32)
    amp, total = 1.0, 0.0
    cells = base_cells
    for _ in range(octaves):
        grid = rng.random((cells + 1, cells + 1)).astype(np.float32)
        img = Image.fromarray(grid, mode="F").resize((w, h), Image.BICUBIC)
        out += amp * np.asarray(img, np.float32)
        total += amp
        amp *= 0.5
        cells *= 2
    out /= total
    return np.clip(out, 0.0, 1.0)


def fft_convolve(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """'same' 2-D convolution with reflect padding, via FFT."""
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="reflect")
    H, W = padded.shape
    fk = np.fft.rfft2(kernel, s=(H, W))
    out = np.fft.irfft2(np.fft.rfft2(padded) * fk, s=(H, W))
    # undo the kernel-centre shift, then crop away the padding
    out = np.roll(out, (-ph, -pw), axis=(0, 1))
    return out[ph : ph + img.shape[0], pw : pw + img.shape[1]].astype(np.float32)


def gaussian_kernel(sigma: float) -> np.ndarray:
    r = max(1, math.ceil(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float32)
    g = np.exp(-(x**2) / (2 * sigma**2))
    k = np.outer(g, g)
    return k / k.sum()


def ring_psf(sigma: float, ring_radius: float, ring_weight: float) -> np.ndarray:
    """Gaussian core plus a faint annulus -- a crude defocus / diffraction ring."""
    r = max(2, math.ceil(ring_radius + 3 * sigma))
    y, x = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float32)
    d = np.hypot(x, y)
    core = np.exp(-(d**2) / (2 * sigma**2))
    ring = np.exp(-((d - ring_radius) ** 2) / (2 * (0.6 * sigma) ** 2))
    k = core / core.sum() * (1 - ring_weight) + ring / ring.sum() * ring_weight
    return k / k.sum()


def motion_kernel(length: float, angle: float) -> np.ndarray:
    r = math.ceil(length / 2) + 1
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    for t in np.linspace(-length / 2, length / 2, max(3, int(length * 4))):
        x, y = r + t * math.cos(angle), r + t * math.sin(angle)
        x0, y0 = math.floor(x), math.floor(y)
        fx, fy = x - x0, y - y0
        for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= y0 + dy < k.shape[0] and 0 <= x0 + dx < k.shape[1]:
                k[y0 + dy, x0 + dx] += wgt
    return k / k.sum()


# --------------------------------------------------------------------------- #
# Object geometry
# --------------------------------------------------------------------------- #


@dataclass
class Part:
    """One rasterised piece of an object. ``poly`` is in object units (px)."""

    poly: list[tuple[float, float]]
    albedo: float
    shading: str = "flat"  # flat | cylinder | blob
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)  # object frame, for flat
    params: dict = field(default_factory=dict)
    texture: str | None = None  # mli | grid | None
    specular: float = 0.0


def _rect(cx: float, cy: float, w: float, h: float) -> list[tuple[float, float]]:
    return [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2), (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)]


def _ellipse(cx: float, cy: float, rx: float, ry: float, n: int = 24) -> list[tuple[float, float]]:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in t]


def _unit(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = math.sqrt(sum(c * c for c in v)) or 1.0
    return (v[0] / n, v[1] / n, v[2] / n)


def make_satellite(rng: np.random.Generator, s: float, cfg: DomainConfig) -> list[Part]:
    parts: list[Part] = []
    wings = rng.choice([0, 1, 2], p=[0.12, 0.13, 0.75])
    bus_w = s * (rng.uniform(0.18, 0.3) if wings else rng.uniform(0.45, 0.65))
    bus_h = bus_w * rng.uniform(0.8, 1.4)
    bus_alb = _u(rng, cfg.sat_bus_albedo)
    bus_tex = "mli" if cfg.mli_texture else None
    # side face to fake a 3-D box
    side = rng.choice([-1, 1])
    side_h = bus_h * rng.uniform(0.15, 0.35)
    parts.append(
        Part(
            _rect(0, side * (bus_h / 2 + side_h / 2), bus_w, side_h),
            bus_alb * 0.9,
            normal=_unit((0, side * 0.8, 0.6)),
            texture=bus_tex,
        )
    )
    tilt_bus = rng.normal(0, 0.25, 2)
    parts.append(
        Part(_rect(0, 0, bus_w, bus_h), bus_alb, normal=_unit((tilt_bus[0], tilt_bus[1], 1.0)), texture=bus_tex)
    )
    if wings:
        boom = s * rng.uniform(0.02, 0.08)
        span = (s - bus_w) / 2 - boom
        tilt = rng.uniform(-1.4, 1.4)
        fore = max(0.15, abs(math.cos(tilt)))
        pw = s * rng.uniform(0.15, 0.3) * fore
        p_alb = _u(rng, cfg.panel_albedo)
        normal = _unit((0.0, -math.sin(tilt), math.cos(tilt)))
        spec = 2.5 if rng.random() < cfg.glint_p else 0.0
        sides = [-1, 1] if wings == 2 else [int(rng.choice([-1, 1]))]
        for sd in sides:
            cx = sd * (bus_w / 2 + boom + span / 2)
            parts.append(
                Part(_rect(sd * (bus_w / 2 + boom / 2), 0, boom * 1.2, max(0.6, s * 0.015)), 0.5, normal=(0, 0, 1))
            )
            parts.append(
                Part(
                    _rect(cx, 0, span, pw),
                    p_alb,
                    normal=normal,
                    texture="grid" if cfg.panel_grid else None,
                    specular=spec,
                    params={"cells": int(rng.integers(3, 7))},
                )
            )
    # antennas
    if rng.random() < 0.5:
        sd = rng.choice([-1, 1])
        r = s * rng.uniform(0.06, 0.13)
        fore = rng.uniform(0.35, 1.0)
        mast = s * rng.uniform(0.03, 0.08)
        y0 = sd * (bus_h / 2 + mast)
        parts.append(Part(_rect(0, sd * (bus_h / 2 + mast / 2), max(0.5, s * 0.015), mast), 0.5))
        parts.append(
            Part(_ellipse(0, y0 + sd * r * fore, r, r * fore), _u(rng, (0.5, 0.95)), normal=_unit((0, sd * 0.5, 1.0)))
        )
    for _ in range(int(rng.integers(0, 3))):
        ang = rng.uniform(0, 2 * np.pi)
        ln = s * rng.uniform(0.1, 0.3)
        cx = (bus_w / 2) * math.copysign(1, math.cos(ang))
        cy = (bus_h / 2) * math.copysign(1, math.sin(ang))
        th = max(0.4, s * 0.01)
        ex, ey = cx + ln * math.cos(ang), cy + ln * math.sin(ang)
        nx, ny = -math.sin(ang) * th / 2, math.cos(ang) * th / 2
        parts.append(Part([(cx + nx, cy + ny), (ex + nx, ey + ny), (ex - nx, ey - ny), (cx - nx, cy - ny)], 0.6))
    return parts


def make_rocket_body(rng: np.random.Generator, s: float, cfg: DomainConfig) -> list[Part]:
    fore = rng.uniform(0.45, 1.0)  # axial foreshortening
    L = s * fore
    D = s * rng.uniform(0.2, 0.35)
    nozzle = L * rng.uniform(0.06, 0.12)
    nose = L * rng.uniform(0.0, 0.18)
    alb = _u(rng, cfg.rocket_albedo)
    x0, x1 = -L / 2 + nozzle, L / 2 - nose
    bands = [float(b) for b in rng.uniform(x0, x1, int(rng.integers(0, 3)))]
    cyl = {"radius": D / 2, "bands": bands, "band_w": L * 0.03}
    parts = [
        Part(
            [(x0, -D * 0.3), (x0, D * 0.3), (-L / 2, D * 0.42), (-L / 2, -D * 0.42)],
            alb * 0.45,
            shading="cylinder",
            params={"radius": D * 0.42, "bands": []},
        ),
        Part(
            _rect((x0 + x1) / 2, 0, x1 - x0, D),
            alb,
            shading="cylinder",
            params=cyl,
            texture="mli" if cfg.mli_texture and rng.random() < 0.3 else None,
        ),
    ]
    if nose > 0.5:
        parts.append(
            Part(
                [(x1, -D / 2), (x1 + nose, -D * 0.12), (x1 + nose, D * 0.12), (x1, D / 2)],
                alb,
                shading="cylinder",
                params={"radius": D / 2, "bands": []},
            )
        )
    return parts


def make_debris(rng: np.random.Generator, s: float, cfg: DomainConfig) -> list[Part]:
    alb = _u(rng, cfg.debris_albedo)
    if rng.random() < 0.3:  # flat shard (e.g. a panel fragment)
        w, h = s, s * rng.uniform(0.15, 0.5)
        pts = _rect(0, 0, w, h)
        pts = [(x + rng.normal(0, 0.08 * s), y + rng.normal(0, 0.05 * s)) for x, y in pts]
        n = _unit((rng.normal(0, 0.6), rng.normal(0, 0.6), 1.0))
        return [Part(pts, alb, normal=n, specular=2.0 if rng.random() < cfg.glint_p else 0.0)]
    n = int(rng.integers(5, 12))
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    aspect = rng.uniform(1.0, 2.5)
    rad = rng.uniform(0.55, 1.0, n) * s / 2
    pts = [(r * math.cos(a), r * math.sin(a) / aspect) for r, a in zip(rad, ang)]
    return [
        Part(
            pts,
            alb,
            shading="blob",
            params={"rx": s / 2, "ry": s / (2 * aspect)},
            texture="mli" if cfg.mli_texture and rng.random() < 0.3 else None,
        )
    ]


MAKERS = {0: make_satellite, 1: make_debris, 2: make_rocket_body}


# --------------------------------------------------------------------------- #
# Rasterisation + shading of a single object
# --------------------------------------------------------------------------- #


@dataclass
class RenderedObject:
    alpha: np.ndarray  # (h, w) coverage in [0, 1]
    premult: np.ndarray  # (h, w) alpha-premultiplied radiance
    frac: tuple[float, float]  # sub-pixel position of the object centre in the canvas


def render_object(
    rng: np.random.Generator,
    parts: list[Part],
    angle: float,
    sun: np.ndarray,
    ambient: float,
    frac: tuple[float, float],
) -> RenderedObject:
    """Rasterise parts onto a supersampled local canvas, shade, downsample."""
    radius = max(math.hypot(x, y) for p in parts for x, y in p.poly)
    half = math.ceil(radius) + 2
    size = 2 * half + 1
    cx, cy = half + frac[0], half + frac[1]  # object centre in canvas px
    ca, sa = math.cos(angle), math.sin(angle)
    S = size * SS

    # local (object-frame) coordinates of every supersampled pixel centre
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    px = (xx + 0.5) / SS - cx
    py = (yy + 0.5) / SS - cy
    u = px * ca + py * sa
    v = -px * sa + py * ca

    alpha_ss = np.zeros((S, S), np.float32)
    rad_ss = np.zeros((S, S), np.float32)
    view = np.array([0.0, 0.0, 1.0], np.float32)

    def to_img(n: np.ndarray) -> np.ndarray:
        """rotate object-frame normals (..., 3) into the image frame"""
        nx = n[..., 0] * ca - n[..., 1] * sa
        ny = n[..., 0] * sa + n[..., 1] * ca
        return np.stack([nx, ny, n[..., 2]], -1)

    for part in parts:
        canvas = Image.new("L", (S, S), 0)
        pts = [((cx + x * ca - y * sa) * SS - 0.5, (cy + x * sa + y * ca) * SS - 0.5) for x, y in part.poly]
        ImageDraw.Draw(canvas).polygon(pts, fill=255)
        m = np.asarray(canvas, np.float32) / 255.0
        if not m.any():
            continue
        alb = np.full((S, S), part.albedo, np.float32)
        if part.shading == "flat":
            n = to_img(np.array(part.normal, np.float32))
            ndl = max(0.0, float(n @ sun))
            shade = np.full((S, S), ambient + ndl, np.float32)
            if part.specular > 0:
                r = 2 * float(n @ sun) * n - sun
                shade += part.specular * max(0.0, float(r @ view)) ** 20
        elif part.shading == "cylinder":
            t = np.clip(v / part.params["radius"], -0.999, 0.999)
            n_obj = np.stack([np.zeros_like(t), t, np.sqrt(1 - t**2)], -1)
            ndl = np.clip(to_img(n_obj) @ sun, 0, None)
            shade = ambient + ndl
            for b in part.params.get("bands", []):
                alb = np.where(np.abs(u - b) < part.params.get("band_w", 1.0), alb * 0.5, alb)
        else:  # blob: ellipsoid-like normals give a natural terminator
            rx, ry = part.params["rx"], part.params["ry"]
            a, b = u / rx, v / ry
            q = np.clip(a * a + b * b, 0, 0.98)
            n_obj = np.stack([a, b, np.sqrt(1 - q)], -1)
            n_obj /= np.linalg.norm(n_obj, axis=-1, keepdims=True)
            ndl = np.clip(to_img(n_obj) @ sun, 0, None)
            shade = ambient + ndl
        if part.texture == "mli":
            tex = fractal_noise(rng, (S, S), max(4, S // 12), 3)
            alb = alb * (0.55 + 0.9 * tex)
        elif part.texture == "grid":
            cells = part.params.get("cells", 4)
            pitch = max(1.5, (max(p[0] for p in part.poly) - min(p[0] for p in part.poly)) / cells)
            line = (np.mod(u, pitch) < pitch * 0.12) | (np.mod(v, pitch * 0.7) < pitch * 0.08)
            alb = np.where(line, alb * 2.2, alb)
        rad = alb * shade
        rad_ss = rad_ss * (1 - m) + rad * m
        alpha_ss = np.maximum(alpha_ss, m)

    alpha = alpha_ss.reshape(size, SS, size, SS).mean((1, 3))
    premult = (alpha_ss * rad_ss).reshape(size, SS, size, SS).mean((1, 3))
    return RenderedObject(alpha, premult, frac)


# --------------------------------------------------------------------------- #
# Backgrounds
# --------------------------------------------------------------------------- #


def _stars(rng: np.random.Generator, n: int, size: int) -> np.ndarray:
    img = np.zeros((size, size), np.float32)
    if n == 0:
        return img
    xs = rng.uniform(0, size - 1, n)
    ys = rng.uniform(0, size - 1, n)
    flux = np.exp(rng.uniform(math.log(0.03), math.log(1.5), n)).astype(np.float32)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = (xs - x0).astype(np.float32), (ys - y0).astype(np.float32)
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(img, (np.clip(y0 + dy, 0, size - 1), np.clip(x0 + dx, 0, size - 1)), flux * w)
    return img


def render_background(rng: np.random.Generator, cfg: DomainConfig, sun: np.ndarray) -> tuple[np.ndarray, str]:
    size = cfg.image_size
    kind = str(rng.choice(["space", "limb", "earth"], p=cfg.background_p))
    sky = np.full((size, size), _u(rng, cfg.sky_level), np.float32)
    stars = _stars(rng, int(rng.integers(cfg.star_count[0], cfg.star_count[1] + 1)), size)
    if kind == "space":
        return sky + stars, kind

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    cells = int(rng.integers(cfg.earth_base_cells[0], cfg.earth_base_cells[1] + 1))
    tex = fractal_noise(rng, (size, size), cells, cfg.earth_octaves)
    clouds = np.clip((fractal_noise(rng, (size, size), cells + 2, cfg.earth_octaves) - 0.45) * 3, 0, 1)
    albedo = _u(rng, cfg.earth_albedo)
    surface = albedo * (0.5 + 0.6 * tex) * (1 - clouds) + 0.9 * clouds
    # day/night terminator: smooth ramp along the projected sun direction
    sd = sun[:2] / (np.linalg.norm(sun[:2]) + 1e-6)
    proj = ((xx - size / 2) * sd[0] + (yy - size / 2) * sd[1]) / size
    lit = 1 / (1 + np.exp(-(proj - rng.uniform(-0.6, 0.4)) / rng.uniform(0.05, 0.3)))
    earth = surface * (0.05 + 0.95 * lit)
    if kind == "earth":
        return earth.astype(np.float32), kind

    # limb: a huge disk whose edge crosses the frame, plus an atmospheric glow
    R = size * rng.uniform(1.5, 6.0)
    a = rng.uniform(0, 2 * np.pi)
    off = R + rng.uniform(-0.35, 0.35) * size
    ecx, ecy = size / 2 + off * math.cos(a), size / 2 + off * math.sin(a)
    d = np.hypot(xx - ecx, yy - ecy)
    disk = np.clip(R - d + 0.5, 0, 1)
    H = rng.uniform(1.0, 4.0)
    glow = rng.uniform(0.15, 0.5) * np.exp(-np.abs(d - R) / H) * (0.3 + 0.7 * lit)
    img = earth * disk + (sky + stars) * (1 - disk) + glow
    return img.astype(np.float32), kind


# --------------------------------------------------------------------------- #
# Sensor model
# --------------------------------------------------------------------------- #


@dataclass
class Sensor:
    """One draw of the optics / sensor parameters for a frame.

    Split from :func:`apply_sensor` so the renderer can predict, before noise is
    added, how detectable each object will be (see :func:`Sensor.snr`).
    """

    kernel: np.ndarray  # PSF (incl. motion smear)
    gain: np.ndarray  # (H, W) exposure x vignetting
    stray: np.ndarray  # (H, W) additive stray light (radiance units, pre-PSF)
    full_well: float
    read_noise: float
    column_fpn: float
    black_level: float
    gamma: float

    def linear(self, radiance: np.ndarray) -> np.ndarray:
        """Noise-free linear response (PSF, vignetting, exposure)."""
        return fft_convolve(radiance, self.kernel) * self.gain

    def snr(self, delta: np.ndarray, background: np.ndarray) -> np.ndarray:
        """Per-pixel SNR of an additive radiance change `delta` over `background`."""
        signal = np.abs(self.linear(delta))
        level = np.clip(self.linear(background + self.stray), 0, None)
        sigma = np.sqrt(level / self.full_well + self.read_noise**2 + self.column_fpn**2)
        return signal / sigma


def sample_sensor(rng: np.random.Generator, cfg: DomainConfig) -> Sensor:
    size = cfg.image_size
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    stray = np.zeros((size, size), np.float32)
    if rng.random() < cfg.stray_light_p:
        a = rng.uniform(0, 2 * np.pi)
        sx, sy = size / 2 + size * math.cos(a), size / 2 + size * math.sin(a)
        stray = (rng.uniform(0.05, 0.35) * np.exp(-np.hypot(xx - sx, yy - sy) / (size * rng.uniform(0.3, 0.8)))).astype(
            np.float32
        )
    sigma = _u(rng, cfg.psf_sigma)
    if rng.random() < cfg.psf_ring_p:
        k = ring_psf(sigma, rng.uniform(2.0, 3.5), rng.uniform(0.15, 0.35))
    else:
        k = gaussian_kernel(sigma)
    if rng.random() < cfg.motion_blur_p:
        k = fft_convolve(np.pad(k, 8), motion_kernel(_u(rng, cfg.motion_len), rng.uniform(0, np.pi)))
        k = np.clip(k, 0, None)
        k /= k.sum()
    gain = np.full((size, size), _u(rng, cfg.exposure), np.float32)
    v = _u(rng, cfg.vignetting)
    if v > 0:
        gain *= 1 - v * ((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (size**2 / 2)
    return Sensor(
        kernel=k.astype(np.float32),
        gain=gain,
        stray=stray,
        full_well=_logu(rng, cfg.full_well),
        read_noise=_u(rng, cfg.read_noise),
        column_fpn=_u(rng, cfg.column_fpn),
        black_level=_u(rng, cfg.black_level),
        gamma=_u(rng, cfg.gamma),
    )


def apply_sensor(rng: np.random.Generator, img: np.ndarray, cfg: DomainConfig, sensor: Sensor) -> np.ndarray:
    size = img.shape[0]
    img = np.clip(sensor.linear(img + sensor.stray), 0, None)
    fw = sensor.full_well
    img = rng.poisson(img * fw).astype(np.float32) / fw
    img += rng.normal(0, sensor.read_noise, img.shape).astype(np.float32)
    if sensor.column_fpn > 0:
        img += rng.normal(0, sensor.column_fpn, (1, size)).astype(np.float32)
    nh = int(rng.integers(cfg.hot_pixels[0], cfg.hot_pixels[1] + 1))
    if nh:
        img[rng.integers(0, size, nh), rng.integers(0, size, nh)] += rng.uniform(0.3, 1.0, nh)
    img = np.clip(img + sensor.black_level, 0, 1)
    img = img ** (1.0 / sensor.gamma)
    out = np.round(img * 255).astype(np.uint8)
    if rng.random() < cfg.jpeg_p:
        buf = io.BytesIO()
        q = int(rng.integers(cfg.jpeg_quality[0], cfg.jpeg_quality[1] + 1))
        Image.fromarray(out).save(buf, format="JPEG", quality=q)
        out = np.asarray(Image.open(io.BytesIO(buf.getvalue())), np.uint8).copy()
    return out


# --------------------------------------------------------------------------- #
# Scene assembly
# --------------------------------------------------------------------------- #


@dataclass
class Scene:
    image: np.ndarray  # (H, W) uint8
    boxes: np.ndarray  # (N, 4) float32, xyxy
    labels: np.ndarray  # (N,) int64
    masks: list[np.ndarray] | None = None  # visible coverage per object; defines the box
    alphas: list[np.ndarray] | None = None  # full geometric coverage per object
    radiance: np.ndarray | None = None  # pre-sensor linear image (debug/tests)
    background: np.ndarray | None = None  # pre-sensor background (debug/tests)
    meta: dict = field(default_factory=dict)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def box_from_alpha(alpha: np.ndarray, thr: float = BOX_ALPHA_THRESHOLD) -> np.ndarray | None:
    ys, xs = np.nonzero(alpha >= thr)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)


def render_scene(rng: np.random.Generator, cfg: DomainConfig, debug: bool = False) -> Scene:
    size = cfg.image_size
    phase = math.radians(_u(rng, cfg.phase_angle_deg))
    az = rng.uniform(0, 2 * np.pi)
    sun = np.array([math.sin(phase) * math.cos(az), math.sin(phase) * math.sin(az), math.cos(phase)], np.float32)
    ambient = _u(rng, cfg.ambient)
    irradiance = _u(rng, cfg.sun_irradiance)
    bg, bg_kind = render_background(rng, cfg, sun)
    sensor = sample_sensor(rng, cfg)
    img = bg.copy()

    n_obj = int(rng.choice(len(cfg.n_objects_p), p=cfg.n_objects_p))
    boxes: list[np.ndarray] = []
    labels: list[int] = []
    masks: list[np.ndarray] = []
    alphas: list[np.ndarray] = []
    for _ in range(n_obj):
        cls = int(rng.choice(len(CLASSES), p=cfg.class_p))
        s = _logu(rng, cfg.debris_size_range if cls == 1 else cfg.size_range)
        parts = MAKERS[cls](rng, s, cfg)
        obj = render_object(
            rng, parts, rng.uniform(0, 2 * np.pi), sun, ambient, (float(rng.random()), float(rng.random()))
        )
        h, w = obj.alpha.shape
        total = obj.alpha.sum()
        local_box = box_from_alpha(obj.alpha)
        if local_box is None or total <= 0:
            continue
        placed = False
        for _try in range(25):
            ox = int(rng.integers(-w // 2, size - w // 2))
            oy = int(rng.integers(-h // 2, size - h // 2))
            full = np.zeros((size, size), np.float32)
            x0, y0 = max(ox, 0), max(oy, 0)
            x1, y1 = min(ox + w, size), min(oy + h, size)
            if x1 <= x0 or y1 <= y0:
                continue
            full[y0:y1, x0:x1] = obj.alpha[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
            if full.sum() < cfg.min_visible_fraction * total:
                continue
            box = box_from_alpha(full)
            if box is None or box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue
            if any(_iou(box, b) > cfg.max_overlap_iou for b in boxes):
                continue
            placed = True
            break
        if not placed:
            continue
        pm = np.zeros((size, size), np.float32)
        pm[y0:y1, x0:x1] = obj.premult[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
        pm *= irradiance
        # Labelling rule: an annotator labels what is visible in the final frame.
        # Predict the per-pixel SNR of this object's contribution after optics and
        # noise; drop objects that would be invisible and fit the box to the
        # pixels that stand out (a dark solar array against black sky does not
        # extend the box).
        cov = full >= BOX_ALPHA_THRESHOLD
        snr = sensor.snr(pm - full * img, img)
        vis = cov & (snr >= cfg.pixel_snr)
        if vis.sum() < 3 or float(snr[vis].mean()) < cfg.min_snr:
            continue
        visible = full * vis
        vbox = box_from_alpha(visible)
        if vbox is None or vbox[2] - vbox[0] < 2 or vbox[3] - vbox[1] < 2:
            continue
        img = img * (1 - full) + pm
        boxes.append(vbox)
        labels.append(cls)
        masks.append(visible)
        alphas.append(full)

    radiance = img.copy() if debug else None
    out = apply_sensor(rng, img, cfg, sensor)
    return Scene(
        image=out,
        boxes=np.array(boxes, np.float32).reshape(-1, 4),
        labels=np.array(labels, np.int64),
        masks=masks if debug else None,
        alphas=alphas if debug else None,
        radiance=radiance,
        background=bg if debug else None,
        meta={"background": bg_kind},
    )


def scene_rng(seed: int, index: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, index]))


def render_index(cfg: DomainConfig, seed: int, index: int, debug: bool = False) -> Scene:
    """Deterministic: the same (cfg, seed, index) always yields the same scene."""
    return render_scene(scene_rng(seed, index), cfg, debug=debug)
