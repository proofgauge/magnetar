"""magnetar: pulsar & magnetar relativistic magnetosphere and glitch simulator."""

from magnetar.physics import (
    Overrides,
    PulsarModel,
    build_model,
    light_cylinder_km,
    spin_down_luminosity,
    surface_field_gauss,
    telemetry,
)
from magnetar.presets import PRESET_ORDER, PRESETS, PresetSpec, get_preset, list_presets

__version__ = "1.0.0"

__all__ = [
    "PRESETS",
    "PRESET_ORDER",
    "Overrides",
    "PresetSpec",
    "PulsarModel",
    "__version__",
    "build_model",
    "get_preset",
    "light_cylinder_km",
    "list_presets",
    "spin_down_luminosity",
    "surface_field_gauss",
    "telemetry",
]
