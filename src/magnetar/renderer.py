"""Dark deep-space observatory renderer for magnetar."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import GifImagePlugin, Image, ImageDraw, ImageFilter, ImageFont

from magnetar.physics import (
    Overrides,
    PulsarModel,
    binary_timing,
    build_model,
    dipole_field_line,
    open_field_line,
    pulse_profile,
    spin_history,
    validate_phase,
)
from magnetar.presets import PRESET_ORDER

BG = (3, 5, 12)
PANEL = (8, 11, 22)
BORDER = (34, 48, 80)
TEXT = (232, 240, 255)
MUTED = (128, 148, 184)
CYAN = (80, 225, 255)
VIOLET = (180, 130, 255)
AMBER = (255, 196, 90)

_FONT_PATHS = {
    "bold": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ],
    "regular": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ],
    "mono": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ],
    "monobold": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ],
}

_SUP = str.maketrans(
    "-+0123456789",
    "\u207b\u207a\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079",
)

ELEV = np.radians(14.0)


@lru_cache(maxsize=128)
def _font(kind: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_PATHS[kind]:
        if Path(path).exists():
            return ImageFont.truetype(path, max(6, size))
    return ImageFont.load_default()


def sci(value: float, digits: int = 2) -> str:
    """Format a number as m.mm x 10^e with unicode superscripts."""
    if value == 0:
        return "0"
    exp = int(np.floor(np.log10(abs(value))))
    mant = value / 10.0**exp
    if exp == 0:
        return f"{mant:.{digits}f}"
    return f"{mant:.{digits}f}\u00d710{str(exp).translate(_SUP)}"


def fmt_km(km: float) -> str:
    if km >= 1e5:
        return f"{sci(km, 1)} km"
    if km >= 1000:
        return f"{km:,.0f} km"
    return f"{km:.1f} km"


def fmt_age(yr: float) -> str:
    if yr >= 1e6:
        return f"{yr / 1e6:.1f} Myr"
    if yr >= 1e3:
        return f"{yr / 1e3:.1f} kyr"
    if yr < 1 / 365.25:
        return f"{yr * 365.25 * 86400:.1f} s"
    if yr < 1:
        return f"{yr * 365.25:.1f} d"
    return f"{yr:.0f} yr"


# ---------------------------------------------------------------- backdrop
@lru_cache(maxsize=16)
def _backdrop(width: int, height: int) -> Image.Image:
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:height, 0:width]
    cx, cy = width * 0.42, height * 0.45
    rad = np.sqrt(((xx - cx) / width) ** 2 + ((yy - cy) / height) ** 2)
    glow = np.clip(1.0 - rad * 1.6, 0.0, 1.0) ** 2
    img = np.zeros((height, width, 3), dtype=float)
    img[..., 0] = BG[0] + 10 * glow
    img[..., 1] = BG[1] + 14 * glow
    img[..., 2] = BG[2] + 30 * glow
    n_stars = width * height // 900
    sx = rng.integers(0, width, n_stars)
    sy = rng.integers(0, height, n_stars)
    br = rng.uniform(40, 200, n_stars)
    img[sy, sx] += br[:, None] * np.array([0.8, 0.85, 1.0])
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")


# ---------------------------------------------------------------- geometry
class View:
    """Log-radial display mapping of the magnetosphere into a panel box."""

    def __init__(self, model: PulsarModel, box: tuple[int, int, int, int]) -> None:
        x0, y0, x1, y1 = box
        self.model = model
        self.rs = model.spec.star_radius_km
        self.rlc = model.r_lc_km
        self.r_out = 1.6 * self.rlc
        self.cx = (x0 + x1) / 2.0
        self.cy = (y0 + y1) / 2.0 + (y1 - y0) * 0.02
        half_w = (x1 - x0) * 0.47
        half_h = (y1 - y0) * 0.46
        self.scale = min(half_w, half_h / (np.cos(ELEV) + np.sin(ELEV)))
        self.log_out = np.log(self.r_out / self.rs)
        self.star_px = max(7.0, (y1 - y0) * 0.04)
        if model.spec.binary:
            self.scale *= 0.88

    def rho(self, r: np.ndarray | float) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        t = np.log(np.maximum(r, self.rs * 0.2) / self.rs) / self.log_out
        return self.star_px + (self.scale - self.star_px) * np.clip(t, 0.0, None)

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map physical 3D points (km) to display pixels; returns x, y, depth."""
        pts = np.atleast_2d(pts)
        r = np.linalg.norm(pts, axis=1)
        rr = self.rho(r)
        f = np.where(r > 1e-9, rr / np.maximum(r, 1e-9), 0.0)
        X, Y, Z = pts[:, 0] * f, pts[:, 1] * f, pts[:, 2] * f
        sx = self.cx + X
        sy = self.cy - (Z * np.cos(ELEV) - Y * np.sin(ELEV))
        depth = Y * np.cos(ELEV) + Z * np.sin(ELEV)
        return sx, sy, depth

    @property
    def lc_px(self) -> float:
        return float(self.rho(self.rlc))


def _mag_basis(alpha: float, spin: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = np.array([np.sin(alpha) * np.cos(spin), np.sin(alpha) * np.sin(spin), np.cos(alpha)])
    zhat = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(zhat, m)
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.array([1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(m, e1)
    return m, e1, e2


def _embed(
    x2: np.ndarray,
    z2: np.ndarray,
    u: np.ndarray,
    m: np.ndarray,
    twist: float,
    r_ref: float,
) -> np.ndarray:
    """Embed a meridional (x, z) curve into 3D around magnetic axis u, with twist."""
    if twist:
        r = np.hypot(x2, z2)
        # Use cos(colatitude) so both hemispheres meet at the equator.
        ang = twist * np.pi * np.clip(r / r_ref, 0, 1.5) * z2 / np.maximum(r, 1e-12)
        c, s = np.cos(ang), np.sin(ang)
        w = np.cross(m, u)
        horiz = c[:, None] * u[None, :] + s[:, None] * w[None, :]
        return x2[:, None] * horiz + z2[:, None] * m[None, :]
    return x2[:, None] * u[None, :] + z2[:, None] * m[None, :]


def _glow_line(
    glow: ImageDraw.ImageDraw,
    core: ImageDraw.ImageDraw,
    xy: list[tuple[float, float]],
    rgb: tuple[int, int, int],
    width: int,
    alpha: int = 255,
    dashed: bool = False,
) -> None:
    if len(xy) < 2:
        return
    if dashed:
        for i in range(0, len(xy) - 1, 2):
            core.line([xy[i], xy[i + 1]], fill=(*rgb, alpha), width=width)
        return
    glow.line(xy, fill=(*rgb, int(alpha * 0.35)), width=width * 4, joint="curve")
    glow.line(xy, fill=(*rgb, int(alpha * 0.55)), width=width * 2, joint="curve")
    core.line(xy, fill=(*rgb, alpha), width=width, joint="curve")


def _blend(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(round((1 - t) * x + t * y)) for x, y in zip(a, b, strict=True))  # type: ignore[return-value]


def _draw_magnetosphere(
    base: Image.Image, view: View, spin_turns: float
) -> dict[str, tuple[float, float]]:
    model = view.model
    spec = model.spec
    w, h = base.size
    glow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    core_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer, "RGBA")
    cd = ImageDraw.Draw(core_layer, "RGBA")
    alpha = np.radians(model.alpha_deg)
    spin = 2.0 * np.pi * spin_turns
    m, e1, e2 = _mag_basis(alpha, spin)
    rs, rlc = view.rs, view.rlc
    lw = max(1, int(h / 480))

    # ---- light cylinder (dashed vertical walls + top/bottom ellipses)
    R = view.lc_px
    th = np.linspace(0, 2 * np.pi, 240)
    ring_rgb = (150, 170, 215)
    zc_h = R * 0.95
    for zc in (-1.0, 1.0):
        xs = view.cx + R * np.cos(th)
        ys = view.cy - (zc * zc_h * np.cos(ELEV) - R * np.sin(th) * np.sin(ELEV))
        _glow_line(gd, cd, list(zip(xs, ys, strict=True)), ring_rgb, lw, 160, dashed=True)
    for sgn in (-1.0, 1.0):
        y_top = view.cy - zc_h * np.cos(ELEV)
        y_bot = view.cy + zc_h * np.cos(ELEV)
        ys = np.linspace(y_top, y_bot, 90)
        _glow_line(gd, cd, [(view.cx + sgn * R, y) for y in ys], ring_rgb, lw, 180, dashed=True)

    # ---- closed dipole field lines in several meridional planes
    big = rlc / rs > 10
    ratios = (
        np.array([0.22, 0.36, 0.52, 0.68, 0.84, 1.0])
        if big
        else np.array([0.3, 0.48, 0.66, 0.84, 1.0])
    )
    lines: list[tuple[float, list[tuple[float, float]], tuple[int, int, int], int]] = []
    n_planes = 3
    for k in range(n_planes):
        psi = np.pi * k / n_planes + 0.3
        u = np.cos(psi) * e1 + np.sin(psi) * e2
        for q in ratios:
            rmax = rs * (rlc / rs) ** q if big else rs + (rlc - rs) * q
            if rmax <= rs * 1.08:
                continue
            x2, z2 = dipole_field_line(rmax, rs * 0.98, n=240)
            for sgn in (1.0, -1.0):
                pts = _embed(sgn * x2, z2, u, m, spec.twist, rlc)
                sx, sy, dep = view.project(pts)
                col = spec.field_rgb if k != 1 else _blend(spec.field_rgb, VIOLET, 0.5)
                a = 235 if dep.mean() >= 0 else 150
                lines.append((float(dep.mean()), list(zip(sx, sy, strict=True)), col, a))
    lines.sort(key=lambda t: t[0])
    for _, xy, col, a in lines:
        _glow_line(gd, cd, xy, col, lw, a)

    # ---- open polar-cap field lines, swept back beyond the light cylinder
    theta_pc = np.radians(model.polar_cap_deg)
    open_lines = []
    for pole in (1.0, -1.0):
        for k in range(8):
            psi = 2 * np.pi * k / 8
            u = np.cos(psi) * e1 + np.sin(psi) * e2
            tf = theta_pc * (0.35 + 0.6 * (k % 3) / 2.0)
            x2, z2 = open_field_line(tf, rs, rlc, view.r_out, n=140)
            pts = _embed(x2, pole * z2, u, m, spec.twist * 1.4, rlc)
            sx, sy, dep = view.project(pts)
            open_lines.append((float(dep.mean()), list(zip(sx, sy, strict=True))))
    open_lines.sort(key=lambda t: t[0])
    open_rgb = _blend(spec.field_rgb, (255, 255, 255), 0.45)
    for _, xy in open_lines:
        _glow_line(gd, cd, xy, open_rgb, lw, 170)

    # ---- relativistic polar beams along +/- magnetic axis
    beam_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bd = ImageDraw.Draw(beam_layer, "RGBA")
    _, inten = pulse_profile(
        model.alpha_deg, model.zeta_deg, spec.beam_width_deg, np.array([spin_turns % 1.0])
    )
    _, prof = model.profile()
    bright = 0.6 + 0.4 * float(inten[0] / max(prof.max(), 1e-9))
    for sgn in (1.0, -1.0):
        dvec = sgn * m
        L = view.r_out * 0.97
        sx, sy, _ = view.project(np.array([dvec * rs, dvec * L]))
        ax, ay = float(sx[0]), float(sy[0])
        tx, ty = float(sx[1]), float(sy[1])
        vx, vy = tx - ax, ty - ay
        norm = max(float(np.hypot(vx, vy)), 1e-6)
        nx, ny = -vy / norm, vx / norm
        half = max(5.0, 0.075 * norm)
        col = spec.beam_rgb
        for mult, al in ((2.4, 35), (1.5, 75), (0.8, 140), (0.3, 235)):
            bd.polygon(
                [
                    (ax, ay),
                    (tx + nx * half * mult, ty + ny * half * mult),
                    (tx - nx * half * mult, ty - ny * half * mult),
                ],
                fill=(*col, int(al * bright)),
            )
        bd.line([(ax, ay), (tx, ty)], fill=(255, 255, 255, int(235 * bright)), width=lw + 1)

    glow_blur = glow_layer.filter(ImageFilter.GaussianBlur(radius=max(2.0, h / 170)))
    comp = Image.alpha_composite(base.convert("RGBA"), glow_blur)
    comp = Image.alpha_composite(comp, core_layer)

    beam_blur = beam_layer.filter(ImageFilter.GaussianBlur(radius=max(1.5, h / 300)))
    comp = Image.alpha_composite(comp, beam_blur)

    # ---- spin axis (dashed)
    sd = ImageDraw.Draw(comp, "RGBA")
    top = view.cy - view.scale * np.cos(ELEV) * 1.0
    bot = view.cy + view.scale * np.cos(ELEV) * 1.0
    for y_a, y_b in (
        (top, view.cy - view.star_px * 1.6),
        (view.cy + view.star_px * 1.6, bot),
    ):
        yy = np.linspace(y_a, y_b, 31)
        for i in range(0, len(yy) - 1, 2):
            sd.line([(view.cx, yy[i]), (view.cx, yy[i + 1])], fill=(220, 230, 255, 140), width=lw)

    # ---- magnetar flare
    if spec.flare:
        fl = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        fd = ImageDraw.Draw(fl, "RGBA")
        pulse = 0.75 + 0.25 * np.sin(2 * np.pi * spin_turns * 1.5)
        rr = view.star_px * 3.0
        for mult, al in ((2.6, 30), (1.7, 60), (1.0, 110)):
            fd.ellipse(
                (
                    view.cx - rr * mult,
                    view.cy - rr * mult,
                    view.cx + rr * mult,
                    view.cy + rr * mult,
                ),
                fill=(255, 110, 220, int(al * pulse)),
            )
        fl = fl.filter(ImageFilter.GaussianBlur(radius=max(3.0, h / 90)))
        comp = Image.alpha_composite(comp, fl)

    # ---- neutron star core
    star = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    st = ImageDraw.Draw(star, "RGBA")
    r0 = view.star_px
    for mult, al, col in (
        (3.4, 40, (90, 170, 255)),
        (2.2, 80, (130, 200, 255)),
        (1.4, 150, (190, 225, 255)),
    ):
        st.ellipse(
            (view.cx - r0 * mult, view.cy - r0 * mult, view.cx + r0 * mult, view.cy + r0 * mult),
            fill=(*col, al),
        )
    star = star.filter(ImageFilter.GaussianBlur(radius=max(2.0, h / 200)))
    st = ImageDraw.Draw(star, "RGBA")
    st.ellipse((view.cx - r0, view.cy - r0, view.cx + r0, view.cy + r0), fill=(215, 235, 255, 255))
    st.ellipse(
        (view.cx - r0 * 0.6, view.cy - r0 * 0.65, view.cx + r0 * 0.45, view.cy + r0 * 0.4),
        fill=(255, 255, 255, 255),
    )
    comp = Image.alpha_composite(comp, star)

    anchors: dict[str, tuple[float, float]] = {
        "lc_top_right": (view.cx + R, view.cy - zc_h * np.cos(ELEV) - R * np.sin(ELEV)),
        "spin_top": (view.cx, top),
    }

    # ---- binary companion on its orbit
    if spec.binary:
        a_orb = view.lc_px * 1.3
        ang = 2 * np.pi * ((spin_turns * 0.5) % 1.0)
        flat = np.sin(ELEV) * 1.6
        px = view.cx + a_orb * np.cos(ang)
        py = view.cy - a_orb * np.sin(ang) * flat
        od = ImageDraw.Draw(comp, "RGBA")
        ot = np.linspace(0, 2 * np.pi, 160)
        od.line(
            [(view.cx + a_orb * np.cos(t), view.cy - a_orb * np.sin(t) * flat) for t in ot],
            fill=(255, 200, 120, 100),
            width=lw,
        )
        rc = r0 * 0.8
        od.ellipse(
            (px - rc * 2.2, py - rc * 2.2, px + rc * 2.2, py + rc * 2.2), fill=(255, 170, 90, 80)
        )
        od.ellipse((px - rc, py - rc, px + rc, py + rc), fill=(255, 225, 180, 255))
        anchors["companion"] = (px, py - rc * 1.2)

    base.paste(comp.convert("RGB"), (0, 0))
    return anchors


# ---------------------------------------------------------------- charts
def _axes(
    d: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    fs: int,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, radius=6, fill=(*PANEL, 235), outline=(*BORDER, 255), width=1)
    d.text((x0 + 8, y0 + 4), title, font=_font("bold", fs), fill=TEXT)
    return (x0 + 10, y0 + fs + 12, x1 - 10, y1 - fs - 10)


def _polyline(
    d: ImageDraw.ImageDraw,
    xs: np.ndarray,
    ys: np.ndarray,
    plot: tuple[int, int, int, int],
    xr: tuple[float, float],
    yr: tuple[float, float],
    rgb: tuple[int, int, int],
    width: int,
    fill_under: bool = False,
) -> None:
    px0, py0, px1, py1 = plot
    X = px0 + (xs - xr[0]) / (xr[1] - xr[0]) * (px1 - px0)
    Y = py1 - (ys - yr[0]) / (yr[1] - yr[0] + 1e-30) * (py1 - py0)
    pts = list(zip(X.tolist(), Y.tolist(), strict=True))
    if fill_under and len(pts) > 1:
        d.polygon([(pts[0][0], py1), *pts, (pts[-1][0], py1)], fill=(*rgb, 45))
    d.line(pts, fill=(*rgb, 70), width=width * 3, joint="curve")
    d.line(pts, fill=(*rgb, 255), width=width, joint="curve")


def _draw_profile_chart(
    img: Image.Image,
    box: tuple[int, int, int, int],
    model: PulsarModel,
    spin_turns: float,
    fs: int,
) -> None:
    d = ImageDraw.Draw(img, "RGBA")
    plot = _axes(d, box, "Lighthouse pulse profile", fs)
    px0, py0, px1, py1 = plot
    phases = np.linspace(0.0, 2.0, 721)
    _, prof = model.profile(spin_phase=0.0)
    prof = np.concatenate([prof[:-1], prof])
    for gx in (0.5, 1.0, 1.5):
        x = px0 + gx / 2.0 * (px1 - px0)
        d.line([(x, py0), (x, py1)], fill=(*BORDER, 200), width=1)
    d.line([(px0, py1), (px1, py1)], fill=(*BORDER, 255), width=1)
    rgb = model.spec.accent_rgb
    _polyline(d, phases, prof, plot, (0.0, 2.0), (0.0, 1.15), rgb, max(1, fs // 7), True)
    cur = spin_turns % 1.0
    for off in (0.0, 1.0):
        x = px0 + (cur + off) / 2.0 * (px1 - px0)
        d.line([(x, py0), (x, py1)], fill=(255, 255, 255, 170), width=1)
    fm = _font("mono", int(fs * 0.8))
    for lab, fr in (("0", 0.0), ("0.5", 0.25), ("1.0", 0.5), ("1.5", 0.75), ("2.0", 1.0)):
        x = px0 + fr * (px1 - px0)
        tw = d.textlength(lab, font=fm)
        d.text((x - tw / 2, py1 + 2), lab, font=fm, fill=MUTED)


def _draw_spin_chart(
    img: Image.Image,
    box: tuple[int, int, int, int],
    model: PulsarModel,
    phase: float,
    fs: int,
) -> None:
    d = ImageDraw.Draw(img, "RGBA")
    spec = model.spec
    if spec.binary:
        title = "Orbital timing: Shapiro delay & eclipse"
    elif model.glitch_amp > 0:
        title = "Spin-down with starquake glitch"
    else:
        title = "Secular spin-down  (\u03bd - \u03bd\u2080) / \u03bd\u2080"
    plot = _axes(d, box, title, fs)
    px0, py0, px1, py1 = plot
    fm = _font("mono", int(fs * 0.8))
    lw = max(1, fs // 7)
    if spec.binary:
        orb, shapiro, flux = binary_timing()
        smax = shapiro.max() * 1.15
        _polyline(d, orb, shapiro, plot, (0, 1), (0, smax), AMBER, lw, True)
        _polyline(d, orb, flux * smax * 0.8, plot, (0, 1), (0, smax), CYAN, lw)
        xo = px0 + 0.25 * (px1 - px0)
        d.line([(xo, py0), (xo, py1)], fill=(255, 120, 160, 150), width=1)
        d.text((xo + 4, py1 - fs * 1.3), "eclipse", font=fm, fill=(255, 140, 170))
        d.text((px0 + 4, py0 + 2), "Shapiro delay", font=fm, fill=AMBER)
        d.text((px0 + 4, py0 + fs * 1.1 + 3), "pulsed flux", font=fm, fill=CYAN)
        x = px0 + phase * (px1 - px0)
        d.line([(x, py0), (x, py1)], fill=(255, 255, 255, 170), width=1)
        xl = f"orbital phase {phase:.3f}"
    else:
        days, secular, resid = spin_history(
            model.period_s, model.pdot, model.glitch_amp, spec.glitch_recovery_days
        )
        lo = min(secular.min(), resid.min())
        hi = max(secular.max(), resid.max())
        pad = 0.15 * (hi - lo + 1e-30)
        yr = (lo - pad, hi + pad)
        if model.glitch_amp > 0:
            _polyline(d, days, secular, plot, (0, days[-1]), yr, MUTED, lw)
            _polyline(d, days, resid, plot, (0, days[-1]), yr, AMBER, lw)
            gi = int(np.argmax(days >= days[-1] * 0.4))
            gx = px0 + days[gi] / days[-1] * (px1 - px0)
            gy = py1 - (resid[min(gi + 2, len(resid) - 1)] - yr[0]) / (yr[1] - yr[0]) * (py1 - py0)
            d.text(
                (gx + 6, max(py0, gy - fs * 1.5)),
                f"glitch \u0394\u03bd/\u03bd = {sci(model.glitch_amp, 1)}",
                font=fm,
                fill=AMBER,
            )
        else:
            _polyline(d, days, secular, plot, (0, days[-1]), yr, CYAN, lw, True)
        x = px0 + phase * (px1 - px0)
        d.line([(x, py0), (x, py1)], fill=(255, 255, 255, 170), width=1)
        xl = f"day {phase * days[-1]:.1f} / {days[-1]:.0f}"
    tw = d.textlength(xl, font=fm)
    d.text((px1 - tw, py1 + 2), xl, font=fm, fill=MUTED)


# ---------------------------------------------------------------- panel
def hud_values(model: PulsarModel) -> list[tuple[str, str]]:
    p_ms = model.period_s * 1000.0
    period = f"{p_ms:.4g} ms" if p_ms < 1000 else f"{model.period_s:.3f} s"
    return [
        ("Period", period),
        ("Bₛ", f"{sci(model.b_surface_g, 1)} G"),
        ("Ė", f"{sci(model.edot_erg_s, 1)} erg/s"),
        ("R_LC", fmt_km(model.r_lc_km)),
        ("Inclination \u03b1", f"{model.alpha_deg:.0f}\u00b0"),
        ("Age \u03c4_c", fmt_age(model.age_yr)),
    ]


def render_panel(
    preset_id: str,
    phase: float = 0.0,
    width: int = 960,
    height: int = 540,
    overrides: Overrides | None = None,
) -> Image.Image:
    """Render one neutron-star panel (magnetosphere + HUD + bottom strips)."""
    phase = validate_phase(phase)
    model = build_model(preset_id, overrides)
    spec = model.spec
    img = _backdrop(width, height).copy()
    d = ImageDraw.Draw(img, "RGBA")
    fs = max(9, int(height * 0.026))
    head_h = int(height * 0.085)
    hud_h = int(height * 0.085)
    strip_h = int(height * 0.27)

    # header
    tf = _font("bold", int(fs * 1.45))
    d.text((int(width * 0.018), int(head_h * 0.18)), spec.title, font=tf, fill=TEXT)
    tw = d.textlength(spec.title, font=tf)
    sub_x = int(width * 0.018) + tw + int(width * 0.02)
    badge_font = _font("monobold", int(fs * 0.9))
    badge = spec.badge if model.period_s == spec.period_s else "CUSTOM PERIOD"
    subtitle = spec.subtitle
    if model.period_s != spec.period_s or model.alpha_deg != spec.alpha_deg or model.glitch_amp != spec.glitch_amp or model.zeta_deg != spec.zeta_deg:
        subtitle = f"Spin {model.frequency_hz:.4g} Hz  |  observer {model.zeta_deg:g}°"
    bw = d.textlength(badge, font=badge_font)
    avail = width - int(width * 0.018) - bw - 16 - sub_x - int(width * 0.015)
    sub_size = int(fs * 0.95)
    while sub_size > 7 and d.textlength(subtitle, font=_font("regular", sub_size)) > avail:
        sub_size -= 1
    d.text(
        (sub_x, int(head_h * 0.36) + (int(fs * 0.95) - sub_size) // 2),
        subtitle,
        font=_font("regular", sub_size),
        fill=MUTED,
    )
    bx1 = width - int(width * 0.018)
    bx0 = bx1 - bw - 16
    d.rounded_rectangle(
        (bx0, head_h * 0.2, bx1, head_h * 0.78),
        radius=5,
        outline=(*spec.accent_rgb, 255),
        width=1,
    )
    d.text((bx0 + 8, head_h * 0.29), badge, font=badge_font, fill=spec.accent_rgb)
    d.line([(0, head_h), (width, head_h)], fill=(*BORDER, 255), width=1)

    # HUD row
    hud_top = head_h + int(height * 0.012)
    vals = hud_values(model)
    gap = int(width * 0.01)
    cw = (width - gap * (len(vals) + 1)) / len(vals)
    for i, (k, v) in enumerate(vals):
        x0 = gap + i * (cw + gap)
        d.rounded_rectangle(
            (x0, hud_top, x0 + cw, hud_top + hud_h),
            radius=5,
            fill=(*PANEL, 220),
            outline=(*BORDER, 255),
        )
        d.text(
            (x0 + 8, hud_top + hud_h * 0.1), k, font=_font("regular", int(fs * 0.85)), fill=MUTED
        )
        v_size = int(fs * 1.05)
        while v_size > 6 and d.textlength(v, font=_font("monobold", v_size)) > cw - 14:
            v_size -= 1
        d.text(
            (x0 + 8, hud_top + hud_h * 0.45 + (int(fs * 1.05) - v_size) * 0.6),
            v,
            font=_font("monobold", v_size),
            fill=spec.accent_rgb,
        )

    # magnetosphere view
    view_top = hud_top + hud_h + int(height * 0.01)
    view_bot = height - strip_h - int(height * 0.015)
    box = (int(width * 0.02), view_top, int(width * 0.98), view_bot)
    view = View(model, box)
    spin_turns = phase * 2.0
    anchors = _draw_magnetosphere(img, view, spin_turns)
    d = ImageDraw.Draw(img, "RGBA")
    lf = _font("mono", int(fs * 0.85))
    lx, ly = anchors["lc_top_right"]
    lab = "light cylinder R_LC"
    lw_ = d.textlength(lab, font=lf)
    d.text((min(lx - lw_ / 2, width - lw_ - 6), ly - fs * 1.5), lab, font=lf, fill=(170, 190, 230))
    sx, sy = anchors["spin_top"]
    d.text((sx + 5, sy - 2), "\u03a9", font=_font("bold", int(fs * 1.1)), fill=(220, 230, 255))
    if "companion" in anchors:
        cx, cy = anchors["companion"]
        lab = "pulsar B"
        # place the label on the side of the companion facing away from the star
        lw2 = d.textlength(lab, font=lf)
        if cx >= view.cx:
            d.text((cx + view.star_px * 1.1, cy - fs * 1.9), lab, font=lf, fill=(255, 210, 150))
        else:
            d.text(
                (cx - view.star_px * 1.1 - lw2, cy - fs * 1.9), lab, font=lf, fill=(255, 210, 150)
            )

    # bottom strips
    st_top = height - strip_h
    mid = width // 2
    pad = int(width * 0.012)
    _draw_profile_chart(img, (pad, st_top, mid - pad // 2, height - pad), model, spin_turns, fs)
    _draw_spin_chart(img, (mid + pad // 2, st_top, width - pad, height - pad), model, phase, fs)
    return img


def render_frame(
    preset_id: str,
    phase: float = 0.0,
    width: int = 960,
    height: int = 540,
    overrides: Overrides | None = None,
) -> Image.Image:
    """Render a single frame, supersampled 2x for crisp lines."""
    big = render_panel(preset_id, phase, width * 2, height * 2, overrides)
    return big.resize((width, height), Image.LANCZOS)


SHEET_PHASE = {
    "crab-pulsar": 0.0,
    "millisecond-recycled": 0.0,
    "sgr-magnetar-flare": 0.1,
    "vela-glitch": 0.0,
    "orthogonal-rotator": 0.0,
    "binary-double-pulsar": 0.3,
}


def render_proof_sheet(width: int = 1920, height: int = 1140) -> Image.Image:
    """Render the 3x2 comparison sheet covering all six neutron stars."""
    sheet = _backdrop(width, height).copy()
    d = ImageDraw.Draw(sheet, "RGBA")
    head = int(height * 0.058)
    d.text((24, int(head * 0.2)), "MAGNETAR", font=_font("bold", int(head * 0.48)), fill=TEXT)
    sub = (
        "Pulsar & Magnetar Relativistic Dipole Magnetosphere  |  Light Cylinder  |  "
        "Lighthouse Pulses  |  Spin-down & Starquake Glitches  |  6 Neutron Stars"
    )
    d.text(
        (int(width * 0.15), int(head * 0.36)), sub, font=_font("mono", int(head * 0.25)), fill=MUTED
    )
    d.line((16, head, width - 16, head), fill=BORDER, width=1)
    cols, rows = 3, 2
    gap = 14
    tw = (width - gap * (cols + 1)) // cols
    th = (height - head - gap * (rows + 1)) // rows
    for i, pid in enumerate(PRESET_ORDER):
        r, c = divmod(i, cols)
        x = gap + c * (tw + gap)
        y = head + gap + r * (th + gap)
        panel = render_panel(pid, phase=SHEET_PHASE.get(pid, 0.0), width=tw * 2, height=th * 2)
        panel = panel.resize((tw, th), Image.LANCZOS)
        sheet.paste(panel, (x, y))
        d.rectangle((x, y, x + tw - 1, y + th - 1), outline=(50, 70, 110), width=1)
    return sheet


DEMO_ORDER = (
    "crab-pulsar",
    "orthogonal-rotator",
    "vela-glitch",
    "millisecond-recycled",
    "sgr-magnetar-flare",
    "binary-double-pulsar",
)


def render_demo_gif(
    out: str | Path,
    width: int = 480,
    height: int = 270,
    fps: int = 10,
    seconds: float = 6.0,
) -> Path:
    """Animated showcase: rotating magnetospheres sweeping lighthouse beams."""
    if not 1 <= fps <= 100 or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("GIF duration must be positive and finite, fps must be in 1..100")
    if min(width, height) <= 0 or max(width, height) > 65535:
        raise ValueError("GIF dimensions must be in 1..65535")
    if not np.isfinite(seconds * 100):
        raise ValueError("GIF duration is too large")
    count = round(seconds * fps)
    if count < 1:
        raise ValueError("duration is too short for a single frame at this rate")
    ticks = round(seconds * 100)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Quantize cumulative boundaries, so the entire loop has one rounding
    # error and each preset starts precisely at phase zero.
    with TemporaryDirectory(dir=out.parent) as stage:
        target = Path(stage) / out.name
        with target.open("wb") as stream:
            cuts = min(count, len(DEMO_ORDER))
            for k, pid in enumerate(DEMO_ORDER[:cuts]):
                first = k * count // cuts
                end = (k + 1) * count // cuts
                for i in range(first, end):
                    phase = (i - first) / (end - first)
                    frame = render_frame(pid, phase, width, height)
                    indexed = frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=128)
                    if i == 0:
                        header, _ = GifImagePlugin.getheader(indexed, info={"loop": 0})
                        stream.writelines(header)
                    start = (i * ticks + count // 2) // count
                    stop = ((i + 1) * ticks + count // 2) // count
                    stream.writelines(GifImagePlugin.getdata(
                        indexed, duration=(stop - start) * 10, include_color_table=i > 0,
                    ))
            stream.write(b";")  # GIF trailer
        target.replace(out)
    return out
