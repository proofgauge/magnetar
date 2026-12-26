import pytest
from PIL import Image, ImageSequence

from magnetar import renderer
from magnetar.cli import main


@pytest.mark.parametrize("fps,seconds", [(24, 1), (30, 1.1), (17, 0.99), (60, 1), (1, 1)])
def test_gif_playback_clock_and_local_palettes(tmp_path, monkeypatch, fps, seconds):
    calls = []

    def frame(pid, phase, width, height):
        calls.append((pid, phase))
        return Image.new("RGB", (width, height), (len(calls), 10, 20))

    monkeypatch.setattr(renderer, "render_frame", frame)
    out = renderer.render_demo_gif(tmp_path / "play.gif", 16, 16, fps, seconds)
    count = round(seconds * fps)
    with Image.open(out) as clip:
        assert clip.n_frames == count
        assert clip.info["loop"] == 0
        elapsed = 0
        for i, current in enumerate(ImageSequence.Iterator(clip), 1):
            assert current.convert("RGB").getpixel((0, 0)) == (i, 10, 20)
            elapsed += current.info["duration"]
            assert abs(elapsed - i * 1000 * seconds / count) <= 5.00001
        assert elapsed == round(seconds * 100) * 10
    assert [pid for pid, phase in calls if phase == 0] == list(renderer.DEMO_ORDER[:count])
    assert all(0 <= phase < 1 for _, phase in calls)


@pytest.mark.parametrize("args", [
    ["--fps", "0"], ["--fps", "101"], ["--seconds", "nan"],
    ["--seconds", "0.00001"], ["--width", "0"], ["--height", "-1"],
])
def test_invalid_demo_leaves_existing_file(tmp_path, args):
    out = tmp_path / "prior.gif"
    out.write_bytes(b"prior")
    with pytest.raises(SystemExit) as err:
        main(["demo", "--out", str(out), *args])
    assert err.value.code == 2
    assert out.read_bytes() == b"prior"


def test_interrupted_demo_leaves_existing_file(tmp_path, monkeypatch):
    out = tmp_path / "prior.gif"
    out.write_bytes(b"prior")

    def frame(pid, phase, width, height):
        if phase > 0:
            raise RuntimeError("render interrupted")
        return Image.new("RGB", (width, height))

    monkeypatch.setattr(renderer, "render_frame", frame)
    with pytest.raises(RuntimeError, match="interrupted"):
        renderer.render_demo_gif(out, fps=24, seconds=1)
    assert out.read_bytes() == b"prior"
    assert list(tmp_path.iterdir()) == [out]
