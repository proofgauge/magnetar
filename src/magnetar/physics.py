"""Relativistic pulsar / magnetar magnetosphere physics core (pure NumPy)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from magnetar.presets import PresetSpec, get_preset

C_KM_S = 299792.458
I_NS_CGS = 1.0e45  # neutron-star moment of inertia, g cm^2
B_COEFF = 3.2e19  # G, surface dipole field B_s = 3.2e19 sqrt(P Pdot)
SECONDS_PER_YEAR = 365.25 * 86400.0


@dataclass(frozen=True)
class Overrides:
    """Optional studio / CLI overrides of preset parameters."""

    period_ms: float | None = None
    alpha_deg: float | None = None
    zeta_deg: float | None = None
    glitch_amp: float | None = None


def light_cylinder_km(period_s: float) -> float:
    """Light-cylinder radius R_LC = c P / (2 pi) in km."""
    return C_KM_S * period_s / (2.0 * np.pi)


def surface_field_gauss(period_s: float, pdot: float) -> float:
    """Dipole spin-down surface magnetic field B_s = 3.2e19 sqrt(P Pdot) gauss."""
    return B_COEFF * float(np.sqrt(period_s * pdot))


def spin_down_luminosity(period_s: float, pdot: float, inertia: float = I_NS_CGS) -> float:
    """Rotational energy loss rate E_dot = 4 pi^2 I Pdot / P^3 in erg/s."""
    return 4.0 * np.pi**2 * inertia * pdot / period_s**3


def characteristic_age_yr(period_s: float, pdot: float) -> float:
    """Characteristic age tau_c = P / (2 Pdot) in years."""
    return period_s / (2.0 * pdot) / SECONDS_PER_YEAR


def polar_cap_angle_deg(star_radius_km: float, r_lc_km: float) -> float:
    """Polar-cap half-opening angle theta_pc = asin(sqrt(R / R_LC))."""
    return float(np.degrees(np.arcsin(np.sqrt(min(1.0, star_radius_km / r_lc_km)))))


def dipole_field_line(r_max: float, r_star: float, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Closed dipole loop r = r_max sin^2(theta) in the magnetic meridional plane.

    Returns (x, z) with z along the magnetic axis, from footpoint to footpoint.
    """
    theta_foot = np.arcsin(np.sqrt(min(1.0, r_star / r_max)))
    theta = np.linspace(theta_foot, np.pi - theta_foot, n)
    r = r_max * np.sin(theta) ** 2
    return r * np.sin(theta), r * np.cos(theta)


def open_field_line(
    theta_foot: float, r_star: float, r_lc: float, r_end: float, n: int = 120
) -> tuple[np.ndarray, np.ndarray]:
    """Open polar-cap line in the magnetic meridional plane.

    Follows the dipole from the polar cap to the light cylinder, then bends
    backward (swept by rotation) in the wind zone beyond R_LC.
    """
    r_max = r_star / max(np.sin(theta_foot) ** 2, 1e-12)
    r_in = np.geomspace(r_star, r_lc, n // 2)
    s = np.sqrt(np.clip(r_in / r_max, 0.0, 1.0))
    theta = np.arcsin(s)
    xs = list(r_in * np.sin(theta))
    zs = list(r_in * np.cos(theta))
    x0, z0 = xs[-1], zs[-1]
    slope = np.arctan2(x0, z0)
    t = np.linspace(0.0, 1.0, n // 2)[1:]
    ext = (r_end - r_lc) * t
    ang = slope + 1.2 * t**0.8
    xs += list(x0 + ext * np.sin(ang))
    zs += list(z0 + ext * np.cos(ang))
    return np.array(xs), np.array(zs)


def pulse_profile(
    alpha_deg: float,
    zeta_deg: float,
    beam_width_deg: float,
    phases: np.ndarray | None = None,
    spin_phase: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Lighthouse pulse profile from the rotating-vector geometry.

    The angle between the line of sight and each magnetic pole is
    cos(psi) = cos(a) cos(z) + sin(a) sin(z) cos(phi); each pole emits a
    Gaussian beam of the given width. ``spin_phase`` (turns) rotates the star.
    """
    if phases is None:
        phases = np.linspace(0.0, 1.0, 361)
    phi = 2.0 * np.pi * (phases - spin_phase)
    a = np.radians(alpha_deg)
    z = np.radians(zeta_deg)
    w = np.radians(max(beam_width_deg, 0.5))
    base = np.cos(a) * np.cos(z)
    amp = np.sin(a) * np.sin(z) * np.cos(phi)
    psi_n = np.arccos(np.clip(base + amp, -1.0, 1.0))
    psi_s = np.arccos(np.clip(-(base + amp), -1.0, 1.0))
    inten = np.exp(-0.5 * (psi_n / w) ** 2) + 0.85 * np.exp(-0.5 * (psi_s / w) ** 2)
    return phases, inten


def spin_history(
    period_s: float,
    pdot: float,
    glitch_amp: float,
    recovery_days: float,
    n: int = 400,
    span_days: float = 120.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fractional spin-frequency history with an optional starquake glitch.

    Returns (days, secular residual, residual including glitch), both as
    (nu - nu_0) / nu_0. A glitch is a sudden spin-up: 65% permanent step plus
    35% exponential recovery.
    """
    days = np.linspace(0.0, span_days, n)
    nu0 = 1.0 / period_s
    nudot = -pdot / period_s**2
    secular = nudot * days * 86400.0 / nu0
    glitch_day = span_days * 0.4
    jump = np.zeros_like(days)
    if glitch_amp > 0.0:
        after = days >= glitch_day
        dt = days - glitch_day
        jump[after] = glitch_amp * (0.65 + 0.35 * np.exp(-dt[after] / recovery_days))
    return days, secular, secular + jump


def binary_timing(
    n: int = 361, eclipse_half_width: float = 0.035
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Double-pulsar orbital phase, Shapiro-delay residual (us) and eclipse flux."""
    orb = np.linspace(0.0, 1.0, n)
    psi = 2.0 * np.pi * orb
    # superior conjunction of A (behind companion) at orbital phase 0.25
    conj = np.cos(psi - np.pi / 2.0)
    shapiro = -38.0 * np.log(np.clip(1.0 - 0.93 * conj, 1e-3, None))
    shapiro -= shapiro.min()
    d = np.abs(((orb - 0.25 + 0.5) % 1.0) - 0.5)
    flux = 1.0 - 0.92 * np.exp(-0.5 * (d / eclipse_half_width) ** 2)
    return orb, shapiro, flux


def count_peaks(prof: np.ndarray, rel: float = 0.2) -> int:
    """Count pulse peaks above ``rel`` of the maximum on a periodic profile."""
    p = np.asarray(prof[:-1], dtype=float)
    n = len(p)
    count = 0
    for i in range(n):
        if p[i] > p[i - 1] and p[i] >= p[(i + 1) % n] and p[i] > rel * p.max():
            count += 1
    return count


@dataclass
class PulsarModel:
    """Derived quantities for one simulated neutron star."""

    spec: PresetSpec
    period_s: float
    pdot: float
    alpha_deg: float
    zeta_deg: float
    glitch_amp: float
    r_lc_km: float
    b_surface_g: float
    edot_erg_s: float
    age_yr: float
    polar_cap_deg: float

    @property
    def frequency_hz(self) -> float:
        return 1.0 / self.period_s

    def profile(self, spin_phase: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        return pulse_profile(
            self.alpha_deg,
            self.zeta_deg,
            self.spec.beam_width_deg,
            spin_phase=spin_phase,
        )


def build_model(preset_id: str, overrides: Overrides | None = None) -> PulsarModel:
    """Build the derived physical model for a preset with optional overrides."""
    spec = get_preset(preset_id)
    ov = overrides or Overrides()
    period_s = spec.period_s if ov.period_ms is None else max(ov.period_ms, 0.5) / 1000.0
    pdot = spec.pdot
    if ov.period_ms is not None:
        # keep B_s fixed when the period slider moves: Pdot scales as 1 / P
        b = surface_field_gauss(spec.period_s, spec.pdot)
        pdot = (b / B_COEFF) ** 2 / period_s
    alpha = spec.alpha_deg if ov.alpha_deg is None else float(np.clip(ov.alpha_deg, 0.0, 90.0))
    zeta = spec.zeta_deg if ov.zeta_deg is None else float(np.clip(ov.zeta_deg, 0.0, 180.0))
    glitch = spec.glitch_amp if ov.glitch_amp is None else max(0.0, ov.glitch_amp)
    r_lc = light_cylinder_km(period_s)
    return PulsarModel(
        spec=spec,
        period_s=period_s,
        pdot=pdot,
        alpha_deg=alpha,
        zeta_deg=zeta,
        glitch_amp=glitch,
        r_lc_km=r_lc,
        b_surface_g=surface_field_gauss(period_s, pdot),
        edot_erg_s=spin_down_luminosity(period_s, pdot),
        age_yr=characteristic_age_yr(period_s, pdot),
        polar_cap_deg=polar_cap_angle_deg(spec.star_radius_km, r_lc),
    )


def telemetry(preset_id: str, overrides: Overrides | None = None) -> dict[str, object]:
    """Return JSON-serialisable telemetry for a preset."""
    m = build_model(preset_id, overrides)
    _, prof = m.profile()
    return {
        "preset": preset_id,
        "title": m.spec.title,
        "period_ms": round(m.period_s * 1000.0, 6),
        "frequency_hz": round(m.frequency_hz, 4),
        "pdot": float(f"{m.pdot:.4e}"),
        "b_surface_gauss": float(f"{m.b_surface_g:.4e}"),
        "spin_down_luminosity_erg_s": float(f"{m.edot_erg_s:.4e}"),
        "light_cylinder_km": round(m.r_lc_km, 3),
        "light_cylinder_star_radii": round(m.r_lc_km / m.spec.star_radius_km, 2),
        "characteristic_age_yr": float(f"{m.age_yr:.4e}"),
        "inclination_alpha_deg": m.alpha_deg,
        "viewing_angle_zeta_deg": m.zeta_deg,
        "polar_cap_half_angle_deg": round(m.polar_cap_deg, 3),
        "pulse_peaks": count_peaks(prof),
        "glitch_delta_nu_over_nu": m.glitch_amp,
        "binary": m.spec.binary,
    }
