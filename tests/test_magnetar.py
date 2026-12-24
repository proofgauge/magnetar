"""Test suite for magnetar physics, presets, renderer, CLI and studio."""

from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pytest
from PIL import Image

import magnetar
from magnetar.cli import main as cli_main
from magnetar.physics import (
    Overrides,
    binary_timing,
    build_model,
    count_peaks,
    dipole_field_line,
    light_cylinder_km,
    pulse_profile,
    spin_history,
    surface_field_gauss,
    telemetry,
)
from magnetar.presets import PRESET_ORDER, get_preset, list_presets
from magnetar.renderer import render_demo_gif, render_frame, render_proof_sheet
from magnetar.studio import build_studio_html, make_handler, parse_params

EXPECTED = (
    "crab-pulsar",
    "millisecond-recycled",
    "sgr-magnetar-flare",
    "vela-glitch",
    "orthogonal-rotator",
    "binary-double-pulsar",
)


def test_version_and_presets() -> None:
    assert magnetar.__version__ == "1.0.0"
    assert PRESET_ORDER == EXPECTED
    assert len(list_presets()) == 6
    assert get_preset("vela-glitch").glitch_amp == pytest.approx(2e-6)
    with pytest.raises(KeyError):
        get_preset("nope")


@pytest.mark.parametrize("period", [0.001, 0.0334, 0.5, 7.5])
def test_light_cylinder_scales_linearly_with_period(period: float) -> None:
    assert light_cylinder_km(2 * period) == pytest.approx(2 * light_cylinder_km(period))
    assert light_cylinder_km(period) == pytest.approx(299792.458 * period / (2 * np.pi))


def test_surface_field_formula_accuracy() -> None:
    # Crab pulsar: P = 33.4 ms, Pdot = 4.21e-13 -> B_s ~ 3.8e12 G
    b = surface_field_gauss(0.0333924, 4.21e-13)
    assert b == pytest.approx(3.2e19 * np.sqrt(0.0333924 * 4.21e-13))
    assert 3.6e12 < b < 4.0e12


def test_magnetar_field_exceeds_1e14() -> None:
    m = build_model("sgr-magnetar-flare")
    assert m.b_surface_g > 1e14
    assert m.b_surface_g > 1e15


def test_millisecond_pulsar_small_light_cylinder() -> None:
    m = build_model("millisecond-recycled")
    assert m.r_lc_km < 100.0
    assert m.period_s < 0.002


def test_derived_quantities_consistent() -> None:
    m = build_model("crab-pulsar")
    assert m.edot_erg_s == pytest.approx(4 * np.pi**2 * 1e45 * m.pdot / m.period_s**3)
    assert 1000 < m.age_yr < 1500
    assert 0 < m.polar_cap_deg < 90


def test_dipole_field_line_shape() -> None:
    x, z = dipole_field_line(100.0, 10.0)
    r = np.hypot(x, z)
    theta = np.arctan2(x, z)
    assert np.allclose(r, 100.0 * np.sin(theta) ** 2, rtol=1e-6)
    assert r.max() == pytest.approx(100.0, rel=1e-3)
    assert r[0] == pytest.approx(10.0, rel=1e-6)


def test_glitch_increases_spin_frequency() -> None:
    days, secular, resid = spin_history(0.089328, 1.25e-13, 2e-6, 18.0)
    gi = int(np.argmax(days >= days[-1] * 0.4))
    assert resid[gi + 1] > resid[gi - 1]
    assert resid[gi + 1] - secular[gi + 1] == pytest.approx(2e-6, rel=0.05)
    # secular spin-down is monotonically decreasing
    assert np.all(np.diff(secular) <= 0)
    # exponential recovery: jump decays toward the permanent step
    assert resid[-1] - secular[-1] < resid[gi + 1] - secular[gi + 1]
    _, _, none = spin_history(0.089328, 1.25e-13, 0.0, 18.0)
    assert np.allclose(none, secular)


def test_pulse_profiles_peaks() -> None:
    _, crab = pulse_profile(80.0, 100.0, 18.0)
    assert count_peaks(crab) == 2
    _, orth = pulse_profile(88.0, 90.0, 12.0)
    assert count_peaks(orth) == 2
    _, msp = pulse_profile(35.0, 48.0, 7.0)
    assert count_peaks(msp) == 1
    # sharp MSP pulse: duty cycle well below 20%
    assert np.mean(msp > 0.5 * msp.max()) < 0.2


def test_binary_timing_shapiro_and_eclipse() -> None:
    orb, shapiro, flux = binary_timing()
    assert orb[int(np.argmax(shapiro))] == pytest.approx(0.25, abs=0.01)
    assert flux[int(np.argmin(flux))] < 0.2
    assert orb[int(np.argmin(flux))] == pytest.approx(0.25, abs=0.01)


def test_overrides() -> None:
    base = build_model("crab-pulsar")
    moved = build_model(
        "crab-pulsar", Overrides(period_ms=2 * 33.3924, alpha_deg=30.0, zeta_deg=70.0)
    )
    assert moved.r_lc_km == pytest.approx(2 * base.r_lc_km, rel=1e-3)
    assert moved.b_surface_g == pytest.approx(base.b_surface_g)
    assert moved.alpha_deg == 30.0 and moved.zeta_deg == 70.0
    g = build_model("crab-pulsar", Overrides(glitch_amp=5e-6))
    assert g.glitch_amp == 5e-6


@pytest.mark.parametrize("preset", EXPECTED)
def test_telemetry_json(preset: str) -> None:
    t = telemetry(preset)
    json.dumps(t)
    assert t["preset"] == preset
    assert t["light_cylinder_km"] > 0


@pytest.mark.parametrize("preset", EXPECTED)
def test_render_frame(preset: str, tmp_path: Path) -> None:
    img = render_frame(preset, phase=0.2, width=480, height=270)
    assert img.size == (480, 270)
    arr = np.asarray(img)
    assert arr.std() > 10
    out = tmp_path / f"{preset}.png"
    img.save(out)
    assert out.stat().st_size > 5000


def test_proof_sheet(tmp_path: Path) -> None:
    sheet = render_proof_sheet(960, 570)
    assert sheet.size == (960, 570)
    sheet.save(tmp_path / "sheet.png")


def test_demo_gif(tmp_path: Path) -> None:
    out = render_demo_gif(tmp_path / "demo.gif", width=160, height=90, fps=5, seconds=1.2)
    with Image.open(out) as im:
        assert im.size == (160, 90)
        assert getattr(im, "n_frames", 1) == 6


def test_cli_list_analyze_render_sheet(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list"]) == 0
    assert "crab-pulsar" in capsys.readouterr().out
    assert cli_main(["analyze", "--preset", "vela-glitch"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["glitch_delta_nu_over_nu"] == pytest.approx(2e-6)
    png = tmp_path / "r.png"
    js = tmp_path / "r.json"
    assert (
        cli_main(
            [
                "render",
                "--preset",
                "orthogonal-rotator",
                "--out",
                str(png),
                "--width",
                "320",
                "--height",
                "180",
                "--alpha",
                "60",
                "--json",
                str(js),
            ]
        )
        == 0
    )
    assert png.exists() and json.loads(js.read_text())["inclination_alpha_deg"] == 60.0
    sheet = tmp_path / "s.png"
    assert cli_main(["sheet", "--out", str(sheet), "--width", "640", "--height", "380"]) == 0
    assert sheet.exists()
    gif = tmp_path / "d.gif"
    assert (
        cli_main(
            [
                "demo",
                "--out",
                str(gif),
                "--width",
                "160",
                "--height",
                "90",
                "--fps",
                "5",
                "--seconds",
                "1.2",
            ]
        )
        == 0
    )
    assert gif.exists()


def test_studio_html_and_params() -> None:
    html = build_studio_html()
    for needle in (
        "MAGNETAR STUDIO",
        "Spin Period P (ms)",
        "Inclination",
        "Viewing Angle",
        "Glitch Amplitude",
        "Phase",
        "Export PNG",
        "Export JSON",
    ):
        assert needle in html
    for pid in EXPECTED:
        assert pid in html
    preset, phase, ov = parse_params(
        {"preset": ["vela-glitch"], "phase": ["0.5"], "glitch": ["3"], "period": ["90"]}
    )
    assert preset == "vela-glitch" and phase == 0.5
    assert ov.glitch_amp == pytest.approx(3e-6)
    assert ov.period_ms == 90.0
    assert parse_params({"preset": ["bogus"]})[0] == "crab-pulsar"


def test_studio_server_endpoints() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urlopen(base + "/") as r:
            assert b"MAGNETAR STUDIO" in r.read()
        with urlopen(base + "/api/analyze?preset=millisecond-recycled") as r:
            data = json.loads(r.read())
            assert data["light_cylinder_km"] < 100
        with urlopen(base + "/api/render?preset=crab-pulsar&phase=0.3&alpha=45") as r:
            assert r.headers["Content-Type"] == "image/png"
            assert r.read()[:8] == b"\x89PNG\r\n\x1a\n"
        with urlopen(base + "/api/telemetry?preset=sgr-magnetar-flare") as r:
            assert "attachment" in r.headers["Content-Disposition"]
            assert json.loads(r.read())["b_surface_gauss"] > 1e14
    finally:
        server.shutdown()
        server.server_close()
