"""Command-line interface for magnetar."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from magnetar._delivery import require_suffix, staged
from magnetar.physics import Overrides, telemetry
from magnetar.presets import PRESET_ORDER, list_presets
from magnetar.renderer import render_demo_gif, render_frame, render_proof_sheet
from magnetar.studio import serve_studio


def _add_override_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default="crab-pulsar", choices=PRESET_ORDER, help="Preset ID")
    p.add_argument("--phase", type=float, default=0.0, help="Animation phase in [0, 1]")
    p.add_argument("--period", type=float, default=None, help="Spin period override in ms")
    p.add_argument("--alpha", type=float, default=None, help="Magnetic inclination alpha (deg)")
    p.add_argument("--zeta", type=float, default=None, help="Viewing angle zeta (deg)")
    p.add_argument(
        "--glitch", type=float, default=None, help="Glitch amplitude delta-nu/nu (e.g. 2e-6)"
    )


def _overrides_from_args(args: argparse.Namespace) -> Overrides:
    return Overrides(
        period_ms=args.period,
        alpha_deg=args.alpha,
        zeta_deg=args.zeta,
        glitch_amp=args.glitch,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="magnetar",
        description="Pulsar & magnetar relativistic magnetosphere, pulse-profile and glitch simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all available presets")

    p_an = sub.add_parser("analyze", help="Print pulsar telemetry as JSON")
    _add_override_args(p_an)

    p_ren = sub.add_parser("render", help="Render a single preset frame to PNG")
    _add_override_args(p_ren)
    p_ren.add_argument("--out", default="magnetar.png", help="Output PNG path")
    p_ren.add_argument("--width", type=int, default=960, help="Image width in pixels")
    p_ren.add_argument("--height", type=int, default=540, help="Image height in pixels")
    p_ren.add_argument("--json", default=None, help="Optional path to write telemetry JSON")

    p_sh = sub.add_parser("sheet", help="Render the 3x2 6-preset proof sheet")
    p_sh.add_argument("--out", default="docs/proof-sheet.png", help="Output PNG path")
    p_sh.add_argument("--width", type=int, default=1920, help="Sheet width")
    p_sh.add_argument("--height", type=int, default=1140, help="Sheet height")

    p_dm = sub.add_parser("demo", help="Render animated showcase GIF")
    p_dm.add_argument("--out", default="docs/demo.gif", help="Output GIF path")
    p_dm.add_argument("--width", type=int, default=480, help="GIF width")
    p_dm.add_argument("--height", type=int, default=270, help="GIF height")
    p_dm.add_argument("--fps", type=int, default=10, help="Frames per second")
    p_dm.add_argument("--seconds", type=float, default=6.0, help="GIF duration in seconds")

    p_st = sub.add_parser("studio", help="Launch dark-mode local interactive web studio")
    p_st.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_st.add_argument("--port", type=int, default=8765, help="Bind port")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args, parser)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.command == "list":
        for spec in list_presets():
            print(f"{spec.preset_id:22s}  {spec.title:28s}  {spec.subtitle}")
        return 0

    if args.command in ("analyze", "render"):
        try:
            ov = _overrides_from_args(args)
            data = telemetry(args.preset, ov, phase=args.phase)
            payload = json.dumps(data, indent=2, allow_nan=False)
        except ValueError as exc:
            parser.error(str(exc))
        if args.command == "analyze":
            print(payload)
            return 0
        if args.width <= 0 or args.height <= 0:
            parser.error("frame dimensions must be positive")
        out = Path(args.out)
        report = Path(args.json) if args.json is not None else None
        require_suffix(out, ".png")
        if report is not None:
            require_suffix(report, ".json")
        with staged(out, report) as files:
            img = render_frame(
                args.preset, phase=args.phase, width=args.width, height=args.height, overrides=ov
            )
            img.save(files[out], format="PNG")
            if report is not None:
                files[report].write_text(payload + "\n", encoding="utf-8")
        print(f"wrote {out}")
        if report is not None:
            print(f"wrote {report}")
        return 0

    if args.command == "sheet":
        out = Path(args.out)
        with staged(out) as files:
            render_proof_sheet(args.width, args.height).save(files[out])
        print(f"wrote {out}")
        return 0

    if args.command == "demo":
        try:
            out = render_demo_gif(
                args.out, width=args.width, height=args.height, fps=args.fps, seconds=args.seconds
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"wrote {out}")
        return 0

    if args.command == "studio":
        serve_studio(args.host, args.port)
        return 0

    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
