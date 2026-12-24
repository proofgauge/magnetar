# magnetar

**Pulsar & magnetar relativistic dipole magnetosphere, light-cylinder, lighthouse pulse-profile, spin-down and starquake glitch simulator.**
Pure Python + NumPy, CPU-only, MIT licensed.

![magnetar demo](docs/demo.gif)

## What it simulates

- **Relativistic dipole magnetosphere**: closed corotating dipole loops `r = r_max sin^2(theta)` drawn in several meridional planes around the inclined magnetic axis, plus open polar-cap field lines that cross the **light cylinder** `R_LC = c P / (2 pi)` and are swept back into the wind zone. Magnetar presets add an azimuthal magnetospheric twist and a giant-flare glow.
- **Derived observables**: surface dipole field `B_s = 3.2e19 sqrt(P Pdot)` G, spin-down luminosity `E_dot = 4 pi^2 I Pdot / P^3`, characteristic age `tau_c = P / (2 Pdot)`, and the polar-cap half-angle.
- **Lighthouse pulse profiles** from the rotating-vector geometry (inclination `alpha`, viewing angle `zeta`): twin main pulse + interpulse, razor-sharp millisecond pulses and symmetric orthogonal double pulses.
- **Spin evolution**: secular spin-down, starquake / vortex-unpinning **glitches** (`delta nu / nu`) with exponential recovery, and for the double pulsar the orbital Shapiro-delay residual and eclipse flux.

> Radii in the magnetosphere view use a logarithmic radial scale so the 12 km star, the dipole loops and the light cylinder (up to ~30,000 stellar radii for magnetars) are all visible at once.

## Presets

| Preset | What it shows |
| --- | --- |
| `crab-pulsar` | Young 33 ms pulsar (B_s ~ 3.8e12 G) with twin main pulse + interpulse |
| `millisecond-recycled` | 1.56 ms recycled pulsar, tiny light cylinder (74 km), razor-sharp radio pulse |
| `sgr-magnetar-flare` | ~1.9e15 G soft gamma repeater with twisted magnetosphere and giant flare |
| `vela-glitch` | 89 ms Vela pulsar with a sudden spin-up glitch (delta nu / nu ~ 2e-6) and recovery |
| `orthogonal-rotator` | alpha = 88 deg, symmetric double beams sweeping across the sky |
| `binary-double-pulsar` | Relativistic double neutron star: companion orbit, eclipse and Shapiro-delay timing |

![proof sheet](docs/proof-sheet.png)

## Install

```bash
pip install git+https://github.com/proofgauge/magnetar
```

## CLI

```bash
magnetar list                                          # list presets
magnetar render --preset crab-pulsar --out crab.png
magnetar render --preset vela-glitch --glitch 5e-6 --phase 0.3 --json vela.json
magnetar analyze --preset millisecond-recycled         # JSON telemetry
magnetar sheet --out docs/proof-sheet.png               # 3x2 comparison sheet
magnetar demo --out docs/demo.gif                       # 480x270 animated showcase
magnetar studio --port 8765                             # local dark-mode web UI
```

Overrides for `render` / `analyze`: `--period` (ms), `--alpha` (deg), `--zeta` (deg), `--glitch` (delta nu / nu), `--phase`.

## Studio

`magnetar studio` serves a dark deep-space console on `http://127.0.0.1:8765` with a preset selector, sliders for **Spin Period P (ms)**, **Inclination alpha (deg)**, **Viewing Angle zeta (deg)**, **Glitch Amplitude** and **Phase** (with playback), live telemetry cards, and one-click **PNG** and **JSON** export.

## Python API

```python
from magnetar import build_model, telemetry

m = build_model("crab-pulsar")
print(m.r_lc_km, m.b_surface_g, m.age_yr)
print(telemetry("vela-glitch"))
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## License

MIT
