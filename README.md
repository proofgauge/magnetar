# magnetar

**Pulsar & magnetar relativistic dipole magnetosphere, light-cylinder, lighthouse pulse-profile, spin-down and starquake glitch simulator.**
Pure Python + NumPy, CPU-only, MIT licensed.

![magnetar demo](docs/demo.gif)

## What it simulates

- **Schematic dipole magnetosphere**: closed corotating dipole loops `r = r_max sin^2(theta)` drawn in several meridional planes around the inclined magnetic axis, plus open polar-cap field lines that bend at the **light-cylinder radius** `R_LC = c P / (2 pi)` and are swept back into the wind zone. Magnetar presets add an azimuthal magnetospheric twist and a giant-flare glow.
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
python -m pip install .  # from this checkout, Python 3.11+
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

### Check the animation clock

```bash
magnetar demo --width 480 --height 270 --seconds 1 --fps 24 --out build/loop.gif
python -m pytest tests/test_gif_clock.py
```

The one-second example encodes 24 frames with a mix of 40 and 50 ms
delays. The GIF clock ticks in 10 ms units. Rounding cumulative timestamps
keeps each loop within half a tick of the requested duration. Use 1–100 fps.
Some viewers extend very short delays. For short previews with fewer than
six frames, only the first presets are included. Every preset starts at
phase zero and samples its own normalized timeline.

Frames are written one at a time with their own palettes. A failed render
leaves an existing GIF intact. Keep room for the new loop alongside it.

## Reproduce a timing experiment

Try a synthetic 1 ms initial period with the magnetic field of the SGR preset.

```bash
magnetar analyze --preset sgr-magnetar-flare --period 1 --phase 1
magnetar render --preset sgr-magnetar-flare --period 1 --phase 1 --out build/fast.png --json build/fast.json
```

The two JSON outputs agree. The top-level `frequency_hz` is the initial 1,000 Hz. The nested `history.frequency_hz` at day 120 is about 3.61118 Hz. This deliberately extreme example tests the limits of a linear approximation. The illustration uses a fixed dipole, with constant `K = P₀ Ṗ₀` even when overriding the initial period. Check the result independently by integrating `d(P²)/dt = 2K`.

```python
import json
import math
from pathlib import Path

record = json.loads(Path("build/fast.json").read_text())
expected = 1 / math.sqrt(0.001**2 + 2 * (7.547 * 4.9e-10) * 120 * 86400)
assert math.isclose(record["history"]["frequency_hz"], expected, rel_tol=1e-12)
```

The normalized `--phase` runs from 0 through 1. The animation compares independent clocks side by side. Two spin turns, one binary orbit and a 120-day history each span the display. They do not represent a shared elapsed time. The top-level HUD shows initial conditions. The timing cursor and JSON show the current sample.

- At `--preset vela-glitch --phase 0.4`, the day 48 jump is measured relative to the local secular frequency. A permanent 65% step remains as the other 35% recovers exponentially over an 18-day time constant. The history uses the exact event epoch when it has at least three points. Read its returned day coordinates.
- At `--preset binary-double-pulsar --phase 0.25`, eclipse flux reaches 0.08 and the delay reaches `38 ln(1.93 / 0.07)` microseconds above the phase 0.75 reference. These are illustrative coefficients.
- The dipole projection, wind bend at spherical radius R_LC, flare and binary separation are schematic. This model excludes plasma dynamics and relativistic ray tracing. The checked-in images show the initial version.

The supported inputs are finite, with period at least 0.5 ms, inclination 0–90°, viewing angle 0–180° and fractional glitch 0–1. The CLI takes a fraction, such as `--glitch 3e-6`. The Studio slider and its HTTP query use millionths, such as `glitch=3`.

## Studio

`magnetar studio` serves a dark deep-space console on `http://127.0.0.1:8765` with a preset selector, sliders for **Spin Period P (ms)**, **Inclination alpha (deg)**, **Viewing Angle zeta (deg)**, **Glitch Amplitude** and **Phase** (with playback), live telemetry cards, and one-click **PNG** and **JSON** export.

### Export a matched image and report

Pause playback and choose **Double Pulsar Binary**. Leave the period at
22.7000 ms and set Phase to 0.250. Wait for the preview and the telemetry
cards to update together. Both export links then refer to that selection.
While a new frame loads, the last completed image and cards stay visible
and exports are disabled. If either request fails, playback stops. Move
a control or press **Reset** to retry.

Reproduce the same frame and check the eclipse in the command line.

```sh
magnetar render --preset binary-double-pulsar --phase 0.25 --period 22.7 \
  --out build/eclipse.png --json build/eclipse.json
python -c "import json; print(json.load(open('build/eclipse.json'))['orbit']['relative_flux'])"
```

The flux is approximately 0.08. Entering the preset period keeps the
**DOUBLE PULSAR** badge. To repeat a Vela experiment with the Studio
glitch control at 5.0, use `magnetar analyze --preset vela-glitch --phase 0.4 --glitch 5e-6`.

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

### Small screens

The Studio adapts its controls and preview to narrow windows. Resizing the page leaves the export dimensions unchanged.

To check the layout locally, start `magnetar studio` on the loopback address.
With Node.js, Playwright and Chromium installed, run the command below in a
second terminal. Set `STUDIO_URL` to the local URL printed by Studio.
The test checks the actual page at eight widths from 320 to 1280 pixels.
It also delays an older request, compares the selected image and report
with the export links, and checks failure and recovery. Set `STUDIO_BROWSER`
to `webkit` or `firefox` to run with another installed Playwright browser.
Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
```

## Saving images and reports

For `render`, use `.png` for `--out` and `.json` for `--json`. Use `.gif`
for `demo`. These commands also accept uppercase extensions and filenames
without an extension. Swapping a `.png` path and a `.json` path stops
the command before it draws or replaces either file.
The GIF writer also rejects links and checks for changes to an existing
destination before replacing it.

Use separate filenames for the image and its optional JSON report. The CLI checks
both destinations before drawing. It rejects directories, links and overlapping
paths. It creates missing parent directories and writes temporary files beside
each destination. An interrupted image write leaves the previous file intact.

With both outputs enabled, the CLI publishes the report last. If that replacement
fails, it tries to restore the previous image or remove the new one. A failed
restore leaves the backup at the path shown in the error. Allow space for the
new files and a copy of the existing image. The two replacements are separate
filesystem operations. Avoid concurrent writers. A power loss can interrupt the pair.

Run the focused checks with `python -m pytest -q tests/test_render_delivery.py tests/test_editor_exports.py`.
