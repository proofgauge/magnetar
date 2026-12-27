"""Zero-dependency dark-mode local interactive web studio for magnetar."""

from __future__ import annotations

import io
import json
from decimal import Decimal
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from magnetar.physics import Overrides, telemetry, validate_phase
from magnetar.presets import PRESET_ORDER, get_preset, list_presets
from magnetar.renderer import render_frame

SLIDERS = (
    ("period", "Spin Period P (ms)", 0.5, 12000.0, 0.0001),
    ("alpha", "Inclination \u03b1 (deg)", 0.0, 90.0, 1.0),
    ("zeta", "Viewing Angle \u03b6 (deg)", 0.0, 180.0, 0.1),
    ("glitch", "Glitch Amplitude \u0394\u03bd/\u03bd (\u00d710\u207b\u2076)", 0.0, 20.0, 0.1),
)


def _defaults(preset_id: str) -> dict[str, float]:
    spec = get_preset(preset_id)
    return {
        "period": spec.period_ms,
        "alpha": spec.alpha_deg,
        "zeta": spec.zeta_deg,
        "glitch": spec.glitch_amp * 1e6,
    }


def build_studio_html() -> str:
    """Return the self-contained dark-mode studio HTML page."""
    options_html = "\n".join(
        f'<option value="{spec.preset_id}">{spec.title} ({spec.preset_id})</option>'
        for spec in list_presets()
    )
    defaults = {pid: _defaults(pid) for pid in PRESET_ORDER}
    sliders_html = "\n".join(
        f'<label for="{sid}">{label} <strong id="v_{sid}"></strong></label>\n'
        f'<input id="{sid}" type="range" min="{lo}" max="{hi}" step="{st}" />'
        for sid, label, lo, hi, st in SLIDERS
    )
    return (
        """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>magnetar studio</title>
<style>
:root { color-scheme: dark; }
  :root { --bg:#03050c; --panel:#080b16; --border:#223050; --text:#e8f0ff; --muted:#8094b8; --accent:#50e1ff; --vio:#b482ff; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: var(--bg); color: var(--text); }
  header { padding: 14px 22px; border-bottom: 1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }
  header h1 { margin:0; font-size:16px; letter-spacing:0.1em; }
  header span { color: var(--accent); font-size:12px; }
  main { display:grid; grid-template-columns: 300px 1fr; gap:16px; padding:16px 22px; max-width:1460px; margin:0 auto; }
  .panel { background: var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; }
  label { display:flex; justify-content:space-between; font-size:12px; color: var(--muted); margin-top:14px; }
  label strong { color: var(--accent); }
  select, input[type=range] { width:100%; margin-top:6px; }
  select { background:#060914; color: var(--text); border:1px solid var(--border); border-radius:6px; padding:7px; }
  input[type=range] { accent-color: var(--vio); }
  .row { display:flex; gap:8px; }
  button, a.btn { margin-top:14px; flex:1; text-align:center; padding:9px; background:#0e1830; color: var(--accent); border:1px solid var(--accent); border-radius:6px; cursor:pointer; font-family:inherit; font-weight:bold; text-decoration:none; font-size:12px; }
  button:hover, a.btn:hover { background:#16264a; }
  a.btn[aria-disabled=true] { opacity:0.55; cursor:default; }
  .preview img { width:100%; border-radius:8px; border:1px solid var(--border); display:block; background:#000; }
  .metrics { display:grid; grid-template-columns: repeat(6, 1fr); gap:10px; margin-top:12px; }
  .card { background:#060914; border:1px solid var(--border); border-radius:6px; padding:10px; }
  .card .k { font-size:10px; color: var(--muted); }
  .card .v { font-size:15px; font-weight:bold; margin-top:4px; }
  #status { font-size:11px; color: var(--muted); margin-top:10px; }

@media (max-width: 1100px) {
  header { flex-wrap: wrap; gap: 8px; padding: 14px; }
  main { grid-template-columns: minmax(0, 1fr); padding: 12px; gap: 12px; }
  main > *, label, input, select { min-width: 0; }
  .metrics { grid-template-columns: repeat(auto-fit, minmax(min(138px, 100%), 1fr)); }
  .card { overflow-wrap: anywhere; }
  .row { flex-wrap: wrap; }
}
</style>
</head>
<body>
<header>
  <h1>MAGNETAR STUDIO</h1>
  <span>Relativistic Dipole Magnetosphere &middot; Light Cylinder &middot; Lighthouse Pulses &middot; Glitches</span>
</header>
<main>
  <section class="panel">
    <label for="preset">Preset</label>
    <select id="preset">"""
        + options_html
        + """</select>
    """
        + sliders_html
        + """
    <label for="phase">Phase <strong id="v_phase"></strong></label>
    <input id="phase" type="range" min="0" max="1" step="0.001" value="0" />
    <div class="row">
      <button id="playBtn">Play</button>
      <button id="resetBtn">Reset</button>
    </div>
    <div class="row">
      <a class="btn" id="pngBtn" aria-disabled="true" download="magnetar.png">Export PNG</a>
      <a class="btn" id="jsonBtn" aria-disabled="true" download="magnetar.json">Export JSON</a>
    </div>
    <div id="status">ready</div>
  </section>
  <section>
    <div class="preview"><img id="view" alt="magnetar render" /></div>
    <div class="metrics" id="metrics"></div>
  </section>
</main>
<script>
const DEFAULTS = """
        + json.dumps(defaults)
        + """;
const ids = ["period", "alpha", "zeta", "glitch"];
let timer = null, playing = null, seq = 0;
function query() {
  const q = new URLSearchParams();
  q.set("preset", document.getElementById("preset").value);
  q.set("phase", document.getElementById("phase").value);
  for (const id of ids) q.set(id, document.getElementById(id).value);
  return q.toString();
}
function labels() {
  for (const id of ids) {
    const v = Number(document.getElementById(id).value);
    document.getElementById("v_" + id).textContent = id === "period" ? v.toFixed(4) : v.toFixed(1);
  }
  document.getElementById("v_phase").textContent = Number(document.getElementById("phase").value).toFixed(3);
}
function sci(x) { return Number(x).toExponential(2).replace("e+", "e"); }
function exportLinks(qs) {
  for (const [id, url] of [
    ["pngBtn", "/api/render?" + qs + "&download=1"],
    ["jsonBtn", "/api/telemetry?" + qs]
  ]) {
    const link = document.getElementById(id);
    if (qs) link.href = url;
    else link.removeAttribute("href");
    link.setAttribute("aria-disabled", String(!qs));
  }
}
function refresh(delay = 0) {
  labels();
  const my = ++seq;
  clearTimeout(timer);
  exportLinks("");
  document.getElementById("status").textContent = "Updating preview...";
  const qs = query();
  if (delay) timer = setTimeout(() => loadFrame(qs, my), delay);
  else loadFrame(qs, my);
}
async function loadFrame(qs, my) {
  try {
    const frame = new Promise((resolve, reject) => {
      const next = new Image();
      next.onload = () => resolve(next);
      next.onerror = reject;
      next.src = "/api/render?" + qs;
    });
    const report = fetch("/api/analyze?" + qs).then(r => {
      if (!r.ok) throw new Error("Telemetry unavailable");
      return r.json();
    });
    const [image, m] = await Promise.all([frame, report]);
    if (my !== seq) return;
    const cards = [
      ["PERIOD", String(m.period_ms) + " ms"],
      ["B SURFACE", sci(m.b_surface_gauss) + " G"],
      ["E DOT", sci(m.spin_down_luminosity_erg_s) + " erg/s"],
      ["R LC", m.light_cylinder_km.toFixed(1) + " km"],
      ["AGE", sci(m.characteristic_age_yr) + " yr"],
      ["PULSE PEAKS", String(m.pulse_peaks)]
    ];
    const status = m.title + " | spin " + m.frequency_hz.toFixed(3) + " Hz | R_LC = " + m.light_cylinder_star_radii + " R*";
    // Swap the already loaded image, cards and export targets together.
    image.id = "view";
    image.alt = m.title + " at phase " + m.phase;
    document.getElementById("view").replaceWith(image);
    document.getElementById("metrics").innerHTML = cards.map(c => '<div class="card"><div class="k">' + c[0] + '</div><div class="v">' + c[1] + '</div></div>').join("");
    document.getElementById("status").textContent = status;
    exportLinks(qs);
    if (playing) timer = setTimeout(advance, 100);
  } catch {
    if (my !== seq) return;
    pause();
    document.getElementById("status").textContent = "Preview update failed. Change a setting or reset to retry.";
  }
}
function pause() {
  playing = false;
  clearTimeout(timer);
  document.getElementById("playBtn").textContent = "Play";
}
function applyPresetDefaults() {
  pause();
  document.getElementById("phase").value = 0;
  const d = DEFAULTS[document.getElementById("preset").value];
  for (const id of ids) document.getElementById(id).value = d[id];
  refresh();
}
function advance() {
  const p = document.getElementById("phase");
  p.value = ((Number(p.value) + 0.025) % 1.0).toFixed(3);
  refresh();
}
document.getElementById("preset").addEventListener("change", applyPresetDefaults);
document.getElementById("resetBtn").addEventListener("click", applyPresetDefaults);
for (const id of [...ids, "phase"]) document.getElementById(id).addEventListener("input", () => {
  pause();
  refresh(150);
});
document.getElementById("playBtn").addEventListener("click", function() {
  if (playing) { pause(); return; }
  this.textContent = "Pause";
  playing = true;
  advance();
});
applyPresetDefaults();
</script>
</body>
</html>
"""
    )


def _num(qs: dict[str, list[str]], key: str) -> float | None:
    if qs.get(key):
        return float(qs[key][0])
    return None


def parse_params(qs: dict[str, list[str]]) -> tuple[str, float, Overrides]:
    """Parse studio query parameters into preset, phase and overrides."""
    preset = qs.get("preset", ["crab-pulsar"])[0]
    if preset not in PRESET_ORDER:
        preset = "crab-pulsar"
    phase = _num(qs, "phase")
    phase = 0.0 if phase is None else phase
    glitch = _num(qs, "glitch")
    ov = Overrides(
        period_ms=_num(qs, "period"),
        alpha_deg=_num(qs, "alpha"),
        zeta_deg=_num(qs, "zeta"),
        # Translate the decimal slider value to the same float as CLI e-6
        # notation, avoiding an extra binary rounding for values such as 5.
        glitch_amp=None if glitch is None else float(Decimal(str(glitch)).scaleb(-6)),
    )
    return preset, validate_phase(phase), ov


def make_handler() -> type[BaseHTTPRequestHandler]:
    html_bytes = build_studio_html().encode("utf-8")

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send(self, body: bytes, ctype: str, filename: str | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path in ("/", "/index.html"):
                self._send(html_bytes, "text/html; charset=utf-8")
                return

            if parsed.path in ("/api/analyze", "/api/telemetry", "/api/render"):
                try:
                    preset, phase, ov = parse_params(qs)
                    data = telemetry(preset, ov, phase=phase)
                except ValueError as exc:
                    self.send_error(HTTPStatus.BAD_REQUEST, str(exc))
                    return
                if parsed.path == "/api/render":
                    img = render_frame(preset, phase=phase, width=960, height=540, overrides=ov)
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    name = f"magnetar-{preset}.png" if "download" in qs else None
                    self._send(buf.getvalue(), "image/png", name)
                else:
                    body = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")
                    name = f"magnetar-{preset}.json" if parsed.path == "/api/telemetry" else None
                    self._send(body, "application/json", name)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return StudioHandler


def serve_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the local dark-mode magnetar studio HTTP server."""
    server = ThreadingHTTPServer((host, port), make_handler())
    print(f"magnetar studio listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
