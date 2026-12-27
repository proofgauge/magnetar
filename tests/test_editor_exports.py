"""Check the selected Studio snapshot against the CLI and the delivered files."""

import json

import pytest
from PIL import Image

from magnetar import PRESET_ORDER, cli, renderer, telemetry
from magnetar.studio import _defaults, parse_params


def _selection(name):
    controls = {k: [str(v)] for k, v in _defaults(name).items()}
    return parse_params({**controls, "preset": [name], "phase": ["0.25"]})


@pytest.mark.parametrize("name", PRESET_ORDER)
def test_studio_defaults_keep_the_preset_clock(name):
    preset, phase, controls = _selection(name)
    assert telemetry(preset, controls, phase=phase) == telemetry(name, phase=.25)


def test_binary_export_keeps_original_badge_and_json(tmp_path):
    name, phase, controls = _selection("binary-double-pulsar")
    image, report = tmp_path / "binary.PNG", tmp_path / "binary.JSON"
    assert cli.main([
        "render", "--preset", name, "--phase", str(phase), "--width", "320", "--height", "180",
        "--out", str(image), "--json", str(report),
    ]) == 0
    assert json.loads(report.read_text()) == telemetry(name, controls, phase=phase)
    selected = renderer.render_frame(name, phase, 320, 180, controls)
    with Image.open(image) as frame:
        assert frame.format == "PNG"
        assert frame.tobytes() == selected.tobytes()


def test_every_glitch_setting_matches_cli_fraction():
    for i in range(201):
        displayed = f"{i / 10:.1f}"
        _, _, controls = parse_params({"glitch": [displayed]})
        assert controls.glitch_amp == float(displayed + "e-6")


@pytest.mark.parametrize(("mode", "dest", "report"), [
    ("render", "values.json", "chart.png"),
    ("render", "chart.png", "other.png"),
    ("render", "chart.gif", None),
    ("demo", "chart.png", None),
])
def test_fixed_formats_reject_mixed_destinations(mode, dest, report, tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("started drawing before validating the filenames")

    monkeypatch.setattr(cli, "render_frame", unexpected)
    monkeypatch.setattr(renderer, "render_frame", unexpected)
    out = tmp_path / dest
    out.write_bytes(b"preserve")
    args = [mode, "--out", str(out)]
    if report:
        args.extend(["--json", str(tmp_path / report)])
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2
    assert out.read_bytes() == b"preserve" and list(tmp_path.iterdir()) == [out]


def test_demo_preserves_newer_work(tmp_path, monkeypatch):
    path = tmp_path / "preview.GIF"
    path.write_bytes(b"original")

    def frame(*args):
        path.write_bytes(b"updated meanwhile")
        return Image.new("RGB", (16, 9), "teal")

    monkeypatch.setattr(renderer, "render_frame", frame)
    with pytest.raises(OSError, match="changed"):
        renderer.render_demo_gif(path, 16, 9, fps=1, seconds=1)
    assert path.read_bytes() == b"updated meanwhile"
    assert list(tmp_path.iterdir()) == [path]
