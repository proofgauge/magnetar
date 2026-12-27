"""Declarative table of the six neutron-star presets."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PresetSpec:
    """Physical parameters and visual style of one neutron star."""

    preset_id: str
    title: str
    subtitle: str
    badge: str
    period_s: float
    pdot: float
    alpha_deg: float
    zeta_deg: float
    beam_width_deg: float
    star_radius_km: float = 12.0
    glitch_amp: float = 0.0
    glitch_recovery_days: float = 20.0
    twist: float = 0.0
    flare: bool = False
    binary: bool = False
    companion_period_s: float = 2.77
    orbital_hours: float = 2.45
    field_rgb: tuple[int, int, int] = (80, 220, 255)
    beam_rgb: tuple[int, int, int] = (150, 235, 255)
    accent_rgb: tuple[int, int, int] = (90, 230, 255)

    @property
    def period_ms(self) -> float:
        """Preset period at the precision used by the Studio control."""
        return round(self.period_s * 1000.0, 4)


PRESETS: dict[str, PresetSpec] = {
    "crab-pulsar": PresetSpec(
        preset_id="crab-pulsar",
        title="Crab Pulsar",
        subtitle="Young 33 ms pulsar | twin main pulse + interpulse",
        badge="YOUNG PULSAR",
        period_s=0.0333924,
        pdot=4.21e-13,
        alpha_deg=80.0,
        zeta_deg=100.0,
        beam_width_deg=18.0,
        field_rgb=(80, 220, 255),
        beam_rgb=(160, 240, 255),
        accent_rgb=(110, 230, 255),
    ),
    "millisecond-recycled": PresetSpec(
        preset_id="millisecond-recycled",
        title="Millisecond Recycled Pulsar",
        subtitle="tiny light cylinder | sharp pulse",
        badge="MSP 1.56 ms",
        period_s=0.0015578,
        pdot=1.05e-19,
        alpha_deg=35.0,
        zeta_deg=48.0,
        beam_width_deg=7.0,
        field_rgb=(120, 255, 210),
        beam_rgb=(190, 255, 230),
        accent_rgb=(130, 255, 200),
    ),
    "sgr-magnetar-flare": PresetSpec(
        preset_id="sgr-magnetar-flare",
        title="SGR Magnetar Giant Flare",
        subtitle="twisted field | giant flare",
        badge="MAGNETAR 1e15 G",
        period_s=7.547,
        pdot=4.9e-10,
        alpha_deg=40.0,
        zeta_deg=55.0,
        beam_width_deg=22.0,
        twist=0.55,
        flare=True,
        field_rgb=(190, 120, 255),
        beam_rgb=(255, 170, 240),
        accent_rgb=(220, 140, 255),
    ),
    "vela-glitch": PresetSpec(
        preset_id="vela-glitch",
        title="Vela Glitch",
        subtitle="vortex unpinning glitch | dn/n ~ 2e-6",
        badge="STARQUAKE GLITCH",
        period_s=0.089328,
        pdot=1.25e-13,
        alpha_deg=64.0,
        zeta_deg=58.0,
        beam_width_deg=13.0,
        glitch_amp=2.0e-6,
        glitch_recovery_days=18.0,
        field_rgb=(90, 200, 255),
        beam_rgb=(170, 230, 255),
        accent_rgb=(255, 190, 90),
    ),
    "orthogonal-rotator": PresetSpec(
        preset_id="orthogonal-rotator",
        title="Orthogonal Rotator",
        subtitle="alpha = 88 deg | symmetric double lighthouse beams",
        badge="ORTHOGONAL",
        period_s=0.7145,
        pdot=4.0e-15,
        alpha_deg=88.0,
        zeta_deg=90.0,
        beam_width_deg=12.0,
        field_rgb=(110, 180, 255),
        beam_rgb=(200, 220, 255),
        accent_rgb=(150, 190, 255),
    ),
    "binary-double-pulsar": PresetSpec(
        preset_id="binary-double-pulsar",
        title="Double Pulsar Binary",
        subtitle="DNS binary | eclipse & Shapiro delay",
        badge="DOUBLE PULSAR",
        period_s=0.0227,
        pdot=1.76e-18,
        alpha_deg=70.0,
        zeta_deg=88.6,
        beam_width_deg=12.0,
        binary=True,
        companion_period_s=2.7735,
        orbital_hours=2.454,
        field_rgb=(255, 190, 110),
        beam_rgb=(255, 225, 170),
        accent_rgb=(255, 200, 120),
    ),
}

PRESET_ORDER: tuple[str, ...] = tuple(PRESETS.keys())


def get_preset(preset_id: str) -> PresetSpec:
    """Look up a preset by id, raising a helpful error for unknown ids."""
    try:
        return PRESETS[preset_id]
    except KeyError as exc:
        raise KeyError(
            f"unknown preset {preset_id!r}; choose from {', '.join(PRESET_ORDER)}"
        ) from exc


def list_presets() -> list[PresetSpec]:
    """Return all presets in canonical display order."""
    return [PRESETS[p] for p in PRESET_ORDER]
