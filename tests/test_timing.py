"""Numerical checks using analytic clocks and endpoints independent of the plots."""

import json
import math
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest

from magnetar import PRESET_ORDER, Overrides, build_model, telemetry
from magnetar.cli import main
from magnetar.physics import binary_timing, open_field_line, spin_history
from magnetar.renderer import _embed
from magnetar.studio import make_handler


@pytest.mark.parametrize("preset", PRESET_ORDER)
@pytest.mark.parametrize("period", [None, 1.0, 12000.0])
def test_fixed_dipole_spin_law(preset, period):
    m = build_model(preset, Overrides(period_ms=period))
    days, secular, values = spin_history(m.period_s, m.pdot, 0, 18)
    assert (1 + values > 0).all()
    assert np.all(np.diff(values) < 0)
    np.testing.assert_array_equal(values, secular)
    # Integrate d(P^2)/dt = 2 K with K set by the original preset.
    expected = m.period_s**2 + 2 * m.spec.period_s * m.spec.pdot * days * 86400
    np.testing.assert_allclose((m.period_s / (1 + values))**2, expected, rtol=1e-11)


def test_synthetic_fast_magnetar_remains_positive():
    info = telemetry("sgr-magnetar-flare", Overrides(period_ms=1), phase=1)
    expected = 1 / math.sqrt(.001**2 + 2 * 7.547 * 4.9e-10 * 120 * 86400)
    assert info["history"]["frequency_hz"] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("n", [3, 7, 400, 401])
def test_local_glitch_at_exact_epoch(n):
    days, secular, total = spin_history(.089328, 1.25e-13, 2e-6, 18, n=n)
    assert (days == 48).sum() == 1 and (np.diff(days) > 0).all()
    jump = (total - secular) / (1 + secular)
    for day, fraction in zip(days, jump, strict=True):
        expected = 0 if day < 48 else 2e-6 * (.65 + .35 * math.exp(-(day - 48) / 18))
        assert fraction == pytest.approx(expected, abs=1e-18)


@pytest.mark.parametrize("n", [3, 4, 5, 361])
def test_shapiro_zero_is_independent_of_resolution(n):
    phases, delay, _ = binary_timing(n)
    assert delay[0] == pytest.approx(38 * math.log(1.93))
    assert phases[-1] == 1 and delay[0] == delay[-1]


def test_binary_conjunction_at_quarter_of_orbit():
    info = telemetry("binary-double-pulsar", phase=.25)
    assert info["orbit"]["relative_flux"] == pytest.approx(.08)
    assert info["orbit"]["shapiro_delay_us"] == pytest.approx(38 * math.log(1.93 / .07))
    assert info["spin_phase_turns"] == .5


@pytest.mark.parametrize("zeta", [0, 180])
def test_polar_observer_has_no_fake_peaks(zeta):
    assert telemetry("millisecond-recycled", Overrides(zeta_deg=zeta))["pulse_peaks"] == 0


@pytest.mark.parametrize("n", [3, 19, 120])
def test_open_line_reaches_requested_radius(n):
    x, z = open_field_line(.01, 12, 1000, 1600, n=n)
    r = np.hypot(x, z)
    assert len(x) == n and np.all(np.diff(r) > 0)
    assert r[0] == pytest.approx(12) and r[-1] == pytest.approx(1600)
    assert r[(n - 1) // 2] == pytest.approx(1000)


def test_twist_meets_at_equator():
    pts = _embed(np.ones(2), np.array([-1e-8, 1e-8]), np.array([1., 0., 0.]),
                 np.array([0., 0., 1.]), .55, 1)
    assert np.linalg.norm(pts[1] - pts[0]) < 1e-7


def test_matching_json_across_cli_and_studio(tmp_path, capsys):
    params = ["--preset", "vela-glitch", "--phase", ".4", "--glitch", "3e-6"]
    assert main(["analyze", *params]) == 0
    expected = json.loads(capsys.readouterr().out)
    assert expected["history"]["glitch_fraction"] == pytest.approx(3e-6)
    out = tmp_path / "vela.json"
    assert main(["render", *params, "--out", str(tmp_path / "v.png"), "--json", str(out)]) == 0
    assert json.loads(out.read_text()) == expected
    with ThreadingHTTPServer(("127.0.0.1", 0), make_handler()) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{server.server_port}/api/"
        try:
            with urlopen(base + "telemetry?preset=vela-glitch&glitch=3&phase=.4") as r:
                assert json.load(r) == expected
            for bad in ("phase=nan", "glitch=invalid", "period=inf"):
                with pytest.raises(HTTPError) as exc:
                    urlopen(base + "analyze?" + bad)
                with exc.value as response:
                    assert response.code == 400
        finally:
            server.shutdown()
            t.join()


@pytest.mark.parametrize("args", [["--phase", "nan"], ["--period", "-1"], ["--alpha", "inf"], []])
def test_invalid_requests_leave_output_untouched(tmp_path, args):
    dst = tmp_path / "existing.png"
    dst.write_bytes(b"original")
    with pytest.raises(SystemExit) as exc:
        main(["render", "--out", str(dst), *(args or ["--json", str(dst)])])
    assert exc.value.code == 2
    assert dst.read_bytes() == b"original"
