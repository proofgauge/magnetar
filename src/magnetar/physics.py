"""Relativistic pulsar / magnetar magnetosphere physics core (pure NumPy)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from magnetar.presets import PresetSpec, get_preset

C_KM_S = 299792.458
I_NS_CGS = 1.0e45  # neutron-star moment of inertia, g cm^2
B_COEFF = 3.2e19  # G, surface dipole field B_s = 3.2e19 sqrt(P Pdot)
SECONDS_PER_YEAR = 365.25 * 86400.0
HISTORY_DAYS = 120.0
GLITCH_FRACTION = 0.4


@dataclass(frozen=True)
class Overrides:
    """Optional studio / CLI overrides of preset parameters."""

    period_ms: float | None = None
    alpha_deg: float | None = None
    zeta_deg: float | None = None
    glitch_amp: float | None = None


    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value is not None and not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.period_ms is not None and self.period_ms < 0.5:
            raise ValueError("period_ms must be at least 0.5 ms")
        if self.alpha_deg is not None and not 0 <= self.alpha_deg <= 90:
            raise ValueError("alpha_deg must be between 0 and 90")
        if self.zeta_deg is not None and not 0 <= self.zeta_deg <= 180:
            raise ValueError("zeta_deg must be between 0 and 180")
        if self.glitch_amp is not None and not 0 <= self.glitch_amp <= 1:
            raise ValueError("glitch_amp must be a fraction between 0 and 1")


def validate_phase(phase: float) -> float:
    if not 0 <= phase <= 1:
        raise ValueError("phase must be between 0 and 1")
    return float(phase)


def light_cylinder_km(period_s: float) -> float:
    """Light-cylinder radius R_LC = c P / (2 pi) in km."""
    return C_KM_S * period_s / (2.0 * np.pi)


def surface_field_gauss(period_s: float, pdot: float) -> float:
    """Dipole spin-down surface magnetic field B_s = 3.2e19 sqrt(P Pdot) gauss."""
    return B_COEFF * float(np.sqrt(period_s * pdot))


def spin_down_luminosity(period_s: float, pdot: float, inertia: float = I_NS_CGS) -> float:
    """Rotational energy loss rate E_dot = 4 pi^2 I Pdot / P^3 in erg/s."""
    return 4.0 * np.pi**2 * inertia * pdot / period_s / period_s / period_s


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

    Follow the dipole to spherical radius R_LC. The subsequent bend to
    r_end is a schematic wind zone, parameterized by increasing radius.
    """
    if n < 3 or not 0 < r_star < r_lc < r_end:
        raise ValueError("need n >= 3 and 0 < r_star < r_lc < r_end")
    if not 0.0 <= theta_foot <= np.arcsin(np.sqrt(r_star / r_lc)):
        raise ValueError("footpoint must lie inside the polar cap")
    r_in = np.geomspace(r_star, r_lc, (n + 1) // 2)
    theta = np.arcsin(np.clip(np.sqrt(r_in / r_star) * np.sin(theta_foot), 0, 1))
    t = np.linspace(0.0, 1.0, n - len(r_in) + 1)[1:]
    r = np.concatenate((r_in, r_lc + (r_end - r_lc) * t))
    angle = np.concatenate((theta, theta[-1] + 0.4 * t**1.5))
    return r * np.sin(angle), r * np.cos(angle)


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
    # sin(pi) in floating point creates spurious pulses for a polar observer.
    sin_z = 0.0 if zeta_deg in (0.0, 180.0) else np.sin(z)
    amp = np.sin(a) * sin_z * np.cos(phi)
    psi_n = np.arccos(np.clip(base + amp, -1.0, 1.0))
    psi_s = np.arccos(np.clip(-(base + amp), -1.0, 1.0))
    inten = np.exp(-0.5 * (psi_n / w) ** 2) + 0.85 * np.exp(-0.5 * (psi_s / w) ** 2)
    return phases, inten


def _spin_terms(
    period_s: float, pdot: float, glitch_amp: float, recovery_days: float,
    days: np.ndarray, glitch_day: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Secular fractional shift and glitch fraction of the local frequency."""
    if not np.isfinite([period_s, pdot, glitch_amp, recovery_days]).all():
        raise ValueError("spin parameters must be finite")
    if period_s <= 0 or pdot < 0 or glitch_amp < 0 or recovery_days <= 0:
        raise ValueError("need positive period and recovery, nonnegative pdot and glitch")
    # Fixed dipole strength gives P(t)^2 = P0^2 + 2 P0 Pdot0 t.
    # Retain tiny fractional shifts of recycled pulsars.
    x = 2 * pdot * days * 86400.0 / period_s
    secular = np.expm1(-0.5 * np.log1p(x))
    dt = np.maximum(0.0, days - glitch_day)
    jump = np.where(days >= glitch_day,
                    glitch_amp * (0.65 + 0.35 * np.exp(-dt / recovery_days)), 0.0)
    return secular, jump


def spin_history(
    period_s: float,
    pdot: float,
    glitch_amp: float,
    recovery_days: float,
    n: int = 400,
    span_days: float = HISTORY_DAYS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fractional spin-frequency history with an optional starquake glitch.

    Returns (days, secular residual, residual including glitch), both as
    (nu - nu_0) / nu_0. A glitch is a sudden spin-up: 65% permanent step plus
    35% exponential recovery, expressed relative to the local secular
    frequency. With n >= 3 the glitch time is sampled exactly.
    """
    if n < 2 or not np.isfinite(span_days) or span_days <= 0:
        raise ValueError("need n >= 2 and a positive finite duration")
    days = np.linspace(0.0, span_days, n)
    glitch_day = span_days * GLITCH_FRACTION
    if n >= 3:
        days[round((n - 1) * GLITCH_FRACTION)] = glitch_day
    secular, jump = _spin_terms(period_s, pdot, glitch_amp, recovery_days, days, glitch_day)
    return days, secular, secular + (1 + secular) * jump


def _binary_at(orb: np.ndarray, eclipse_half_width: float = 0.035) -> tuple[np.ndarray, np.ndarray]:
    # Fix the zero at inferior conjunction even on grids that miss phase 0.75.
    conj = np.sin(2.0 * np.pi * (orb % 1.0))
    shapiro = -38.0 * np.log((1.0 - 0.93 * conj) / (1.0 + 0.93))
    d = ((orb - 0.25 + 0.5) % 1.0) - 0.5
    flux = 1.0 - 0.92 * np.exp(-0.5 * (d / eclipse_half_width) ** 2)
    return shapiro, flux


def binary_timing(
    n: int = 361, eclipse_half_width: float = 0.035
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Double-pulsar orbital phase, Shapiro-delay residual (us) and eclipse flux."""
    if n < 2 or not np.isfinite(eclipse_half_width) or eclipse_half_width <= 0:
        raise ValueError("need n >= 2 and a positive finite eclipse width")
    orb = np.linspace(0.0, 1.0, n)
    shapiro, flux = _binary_at(orb, eclipse_half_width)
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
    # Re-entering the preset in milliseconds must keep the original clock.
    # For example, 22.7 / 1000 alone gives a different float from 0.0227.
    period_s = spec.period_s
    if ov.period_ms is not None and ov.period_ms != spec.period_ms:
        period_s = ov.period_ms / 1000.0
    # Preserve P Pdot when adjusting period at fixed dipole strength.
    pdot = spec.pdot * (spec.period_s / period_s)
    if pdot == 0 or not np.isfinite(period_s / pdot):
        raise ValueError("period is too large to represent the spin history")
    alpha = spec.alpha_deg if ov.alpha_deg is None else ov.alpha_deg
    zeta = spec.zeta_deg if ov.zeta_deg is None else ov.zeta_deg
    glitch = spec.glitch_amp if ov.glitch_amp is None else ov.glitch_amp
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


def telemetry(
    preset_id: str, overrides: Overrides | None = None, *, phase: float = 0.0,
) -> dict[str, object]:
    """Sample the independent display clocks at one normalized animation phase."""
    phase = validate_phase(phase)
    m = build_model(preset_id, overrides)
    _, prof = m.profile()
    spin = (2 * phase) % 1.0
    _, intensity = pulse_profile(m.alpha_deg, m.zeta_deg, m.spec.beam_width_deg, np.array([spin]))
    day = HISTORY_DAYS * phase
    secular, jump = _spin_terms(
        m.period_s, m.pdot, m.glitch_amp, m.spec.glitch_recovery_days,
        np.asarray(day), GLITCH_FRACTION * HISTORY_DAYS,
    )
    info: dict[str, object] = {
        "phase": phase,
        "spin_phase_turns": spin,
        "pulse_intensity": float(intensity[0]),
        "history": {
            "day": day,
            "secular_delta_nu_over_nu0": float(secular),
            "glitch_fraction": float(jump),
            "frequency_hz": float(m.frequency_hz * (1 + secular) * (1 + jump)),
        },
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
    if m.spec.binary:
        delay, flux = _binary_at(np.asarray(phase))
        info["orbit"] = {
            "phase": phase,
            "elapsed_hours": phase * m.spec.orbital_hours,
            "shapiro_delay_us": float(delay),
            "relative_flux": float(flux),
        }
    return info
