#!/usr/bin/env python3
"""Generate standalone offline interactive HTML5 Canvas map for nlloc-gpu:
   476 Real USGS 2019 Ridgecrest M7.1 Earthquakes + Real nlloc-gpu Clean & 20%-Outlier Hypocenters
   + Time Scrubber (July 4 M6.4 -> July 5 M7.1 conjugate rupture!) + 3D Depth Cross-Section!"""
import json, math, os, urllib.request
import numpy as np

def main():
    # Fetch exact 476 USGS Ridgecrest earthquakes (same query as run_nlloc_ridgecrest.py) with timestamps!
    url = ("https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson"
           "&starttime=2019-07-04&endtime=2019-07-12"
           "&minlatitude=35.45&maxlatitude=36.05&minlongitude=-117.95&maxlongitude=-117.25"
           "&minmagnitude=2.4&limit=500")
    with urllib.request.urlopen(url, timeout=20) as r:
        gj = json.loads(r.read().decode())

    lat0, lon0 = 35.75, -117.60
    cos_lat = math.cos(math.radians(lat0))

    # Load real nlloc-gpu binary outputs from our verified GPU runs!
    res_clean = np.fromfile("/home/suzunik/nlloc-gpu/ridge_clean_out.bin", dtype=np.float32).reshape(-1, 11)
    res_outl  = np.fromfile("/home/suzunik/nlloc-gpu/ridge_outlier20pct_out.bin", dtype=np.float32).reshape(-1, 11)
    bench     = json.load(open("/home/suzunik/nlloc-gpu/nlloc_gpu_ridgecrest_results.json"))

    events = []
    idx = 0
    for ft in gj["features"]:
        lon, lat, dep = ft["geometry"]["coordinates"]
        mag = float(ft["properties"]["mag"])
        tms = int(ft["properties"]["time"])
        place = str(ft["properties"].get("place", "Ridgecrest, CA"))
        x = (lon - lon0) * 111.32 * cos_lat
        y = (lat - lat0) * 110.57
        z = max(0.8, min(24.0, float(dep)))
        if -30 <= x <= 30 and -30 <= y <= 30:
            if idx >= len(res_clean): break
            rc, ro = res_clean[idx], res_outl[idx]
            events.append({
                "t": round((tms - 1562198400000) / 3600000.0, 2),  # hours since 2019-07-04 00:00 UTC
                "m": round(mag, 2),
                "ux": round(x, 3), "uy": round(y, 3), "uz": round(z, 2),
                "lat": round(lat, 4), "lon": round(lon, 4),
                "cx": round(float(rc[4]), 3), "cy": round(float(rc[5]), 3), "cz": round(float(rc[6]), 2),
                "csx": round(float(rc[7]), 2), "csy": round(float(rc[8]), 2), "csz": round(float(rc[9]), 2),
                "ox": round(float(ro[4]), 3), "oy": round(float(ro[5]), 3), "oz": round(float(ro[6]), 2),
                "osx": round(float(ro[7]), 2), "osy": round(float(ro[8]), 2), "osz": round(float(ro[9]), 2),
            })
            idx += 1

    # Also grab the M6.4 foreshock & M7.1 mainshock landmarks for context!
    # M6.4: 2019-07-04 17:33 UTC (35.705, -117.504, z=10.5km), M7.1: 2019-07-06 03:19 UTC (35.770, -117.599, z=8.0km)
    landmarks = [
        {"name": "M6.4 Foreshock (Jul 4 17:33 UTC)", "t": 17.56, "x": (-117.504 - lon0)*111.32*cos_lat, "y": (35.705 - lat0)*110.57, "z": 10.5, "m": 6.4},
        {"name": "M7.1 Mainshock (Jul 6 03:19 UTC)", "t": 51.33, "x": (-117.599 - lon0)*111.32*cos_lat, "y": (35.770 - lat0)*110.57, "z": 8.0,  "m": 7.1},
    ]
    # Reconstruct exact 16 SCSN station geometry from run_nlloc_ridgecrest.py
    rng = np.random.default_rng(2019)
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    radii = 18.0 + 26.0 * (np.arange(16) % 3) / 2.0 + rng.uniform(-3, 3, 16)
    stations = [{"x": round(float(r*np.cos(a)), 2), "y": round(float(r*np.sin(a)), 2), "id": f"CI.RC{i+1:02d}"} for i, (r, a) in enumerate(zip(radii, angles))]

    data_json = json.dumps({"events": events, "landmarks": landmarks, "stations": stations, "bench": bench}, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>nlloc-gpu — Interactive 3D Ridgecrest Earthquake Fault Map</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #070c14; color: #e2e8f0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; overflow: hidden; height: 100vh; display: flex; flex-direction: column; }}
  header {{ background: #0d1524; border-bottom: 1px solid #1e293b; padding: 10px 18px; display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap; }}
  .title {{ font-size: 16px; font-weight: 700; color: #f8fafc; }}
  .sub {{ font-size: 11.5px; color: #94a3b8; margin-top: 2px; }}
  .badges {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .badge {{ background: #111f36; border: 1px solid #263a5c; border-radius: 6px; padding: 4px 9px; font-size: 11px; color: #7dd3fc; font-weight: 600; }}
  .badge.g {{ border-color: #059669; color: #6ee7b7; background: #052e23; }}
  .badge.a {{ border-color: #d97706; color: #fcd34d; background: #361d06; }}
  .main {{ flex: 1; display: grid; grid-template-columns: 1.35fr 1fr; gap: 10px; padding: 10px; min-height: 0; }}
  .panel {{ background: #0c1422; border: 1px solid #1e293b; border-radius: 10px; position: relative; display: flex; flex-direction: column; overflow: hidden; }}
  .phdr {{ padding: 8px 12px; font-size: 12px; font-weight: 700; color: #cbd5e1; border-bottom: 1px solid #1e293b; display: flex; justify-content: space-between; align-items: center; }}
  canvas {{ flex: 1; width: 100%; height: 100%; display: block; cursor: crosshair; }}
  .controls {{ background: #0d1524; border-top: 1px solid #1e293b; padding: 10px 18px; display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }}
  button {{ background: #1d4ed8; color: #fff; border: none; border-radius: 6px; padding: 6px 14px; font-size: 12px; font-weight: 600; cursor: pointer; }}
  button:hover {{ background: #2563eb; }}
  button.sec {{ background: #1e293b; color: #cbd5e1; }}
  button.sec.active {{ background: #059669; color: #fff; }}
  .slider-wrap {{ flex: 1; min-width: 220px; display: flex; align-items: center; gap: 10px; }}
  input[type=range] {{ flex: 1; accent-color: #38bdf8; }}
  .tread {{ font-family: monospace; font-size: 12px; color: #38bdf8; min-width: 155px; }}
  .tip {{ position: fixed; pointer-events: none; background: rgba(7, 12, 20, 0.96); border: 1px solid #38bdf8; border-radius: 8px; padding: 8px 10px; font-size: 11.5px; line-height: 1.45; display: none; z-index: 99; max-width: 280px; box-shadow: 0 8px 24px rgba(0,0,0,0.6); }}
  .legend {{ position: absolute; bottom: 10px; left: 10px; background: rgba(7,12,20,0.86); border: 1px solid #1e293b; border-radius: 7px; padding: 6px 10px; font-size: 10.5px; color: #cbd5e1; pointer-events: none; }}
  .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }}
  .disc {{ font-size: 10px; color: #64748b; margin-left: auto; }}
</style>
</head>
<body>
<header>
  <div>
    <div class="title">nlloc-gpu — Interactive 3D Earthquake Fault Map (2019 Ridgecrest M7.1 Sequence)</div>
    <div class="sub">476 Real USGS Earthquakes × 131,072 3D Crustal Voxels (62.4M EDT Evaluations) • Zero-Dependency CUDA Probabilistic Locator</div>
  </div>
  <div class="badges">
    <span class="badge g">3,571 quakes/s (2,058× vs C++ 1T)</span>
    <span class="badge">Clean Med Err: 0.176 km</span>
    <span class="badge a">20% Corrupted Picks Err: 0.191 km</span>
    <span class="badge">CPU Parity: 4.3 mm</span>
  </div>
</header>

<div class="main">
  <div class="panel">
    <div class="phdr">
      <span>Epicenter Fault Map (Southern California — 35.75°N, 117.60°W)</span>
      <span id="cntLbl" style="color:#38bdf8;font-weight:600;"></span>
    </div>
    <canvas id="mapCvs"></canvas>
    <div class="legend">
      <div><span class="dot" style="background:#38bdf8"></span>Shallow (0–5 km) &nbsp; <span class="dot" style="background:#10b981"></span>Mid (5–10 km) &nbsp; <span class="dot" style="background:#f59e0b"></span>Deep (10–18 km) &nbsp; <span class="dot" style="background:#f43f5e"></span>M6.4 / M7.1</div>
      <div style="margin-top:3px;color:#94a3b8;">▲ Seismic Stations &nbsp; • &nbsp; Dashed rings = 68% EDT Posterior Ellipses &nbsp; • &nbsp; Hover any quake for GPU vs USGS delta</div>
    </div>
  </div>
  <div class="panel">
    <div class="phdr">
      <span>Synchronized 3D Fault-Plane Depth Cross-Section (NW–SE Strike Profile)</span>
      <span id="errLbl" style="color:#6ee7b7;font-size:11px;"></span>
    </div>
    <canvas id="depCvs"></canvas>
  </div>
</div>

<div class="controls">
  <button id="playBtn">▶ Play Swarm</button>
  <div class="slider-wrap">
    <span style="font-size:11.5px;color:#94a3b8;">Time:</span>
    <input type="range" id="timeSlider" min="0" max="192" step="0.5" value="192">
    <span class="tread" id="timeRead">Jul 12, 00:00 UTC</span>
  </div>
  <div style="display:flex;gap:6px;">
    <button class="sec active" id="mClean">nlloc-gpu Clean</button>
    <button class="sec" id="mOutl">nlloc-gpu 20% Outliers</button>
    <button class="sec" id="mUsgs">USGS Ground Truth</button>
    <button class="sec active" id="mEllip">68% Ellipses</button>
    <button class="sec" id="mVec">Error Vectors</button>
  </div>
  <span class="disc">Experimental GPU demo — not for operational seismic hazard use.</span>
</div>

<div class="tip" id="tip"></div>

<script>
const DATA = {data_json};
const mapCvs = document.getElementById("mapCvs");
const depCvs = document.getElementById("depCvs");
const mCtx = mapCvs.getContext("2d");
const dCtx = depCvs.getContext("2d");
const slider = document.getElementById("timeSlider");
const timeRead = document.getElementById("timeRead");
const playBtn = document.getElementById("playBtn");
const tip = document.getElementById("tip");

let mode = "clean"; // clean | outl | usgs
let showEllip = true;
let showVec = false;
let playing = false;
let curT = 192;
let hoverIdx = -1;

// Find max time in dataset
const maxT = Math.ceil(Math.max(...DATA.events.map(e => e.t), 160));
slider.max = maxT;
slider.value = maxT;
curT = maxT;

function depthColor(z, alpha) {{
  if (z < 5)  return `rgba(56, 189, 248, ${{alpha}})`;
  if (z < 10) return `rgba(16, 185, 129, ${{alpha}})`;
  if (z < 15) return `rgba(245, 158, 11, ${{alpha}})`;
  return `rgba(244, 63, 94, ${{alpha}})`;
}}

function formatTime(hrs) {{
  const d = new Date(1562198400000 + hrs * 3600000);
  const mo = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][d.getUTCMonth()];
  const dd = String(d.getUTCDate()).padStart(2, "0");
  const hh = String(d.getUTCHours()).padStart(2, "0");
  const mm = String(d.getUTCMinutes()).padStart(2, "0");
  return `${{mo}} ${{dd}}, ${{hh}}:${{mm}} UTC (+${{hrs.toFixed(0)}}h)`;
}}

function getPos(e) {{
  if (mode === "usgs") return [e.ux, e.uy, e.uz, 0, 0, 0];
  if (mode === "outl") return [e.ox, e.oy, e.oz, e.osx, e.osy, e.osz];
  return [e.cx, e.cy, e.cz, e.csx, e.csy, e.csz];
}}

function resize() {{
  for (const c of [mapCvs, depCvs]) {{
    const r = c.getBoundingClientRect();
    c.width = Math.max(100, Math.floor(r.width * devicePixelRatio));
    c.height = Math.max(100, Math.floor(r.height * devicePixelRatio));
  }}
  draw();
}}

// Map coordinate transform [-35..35 km]
function mapProj(x, y, W, H) {{
  const pad = 42 * devicePixelRatio;
  const sc = Math.min(W - 2*pad, H - 2*pad) / 72.0;
  const cx = W * 0.5 + x * sc;
  const cy = H * 0.5 - y * sc;
  return [cx, cy, sc];
}}

// NW-SE Ridgecrest main fault strike axis (-40 deg azimuth -> unit vector along SE)
const ang = -40 * Math.PI / 180;
const ux_st = Math.cos(ang), uy_st = Math.sin(ang);

function draw() {{
  const W = mapCvs.width, H = mapCvs.height, dpr = devicePixelRatio;
  mCtx.clearRect(0, 0, W, H);
  mCtx.fillStyle = "#08101c";
  mCtx.fillRect(0, 0, W, H);

  // Subtle lat/lon & km grid
  const [, , sc] = mapProj(0, 0, W, H);
  mCtx.strokeStyle = "#16243a";
  mCtx.lineWidth = 1 * dpr;
  mCtx.font = `${{10*dpr}}px monospace`;
  mCtx.fillStyle = "#64748b";
  for (let km = -30; km <= 30; km += 10) {{
    const [gx] = mapProj(km, 0, W, H);
    const [, gy] = mapProj(0, km, W, H);
    mCtx.beginPath(); mCtx.moveTo(gx, 0); mCtx.lineTo(gx, H); mCtx.stroke();
    mCtx.beginPath(); mCtx.moveTo(0, gy); mCtx.lineTo(W, gy); mCtx.stroke();
    mCtx.fillText(`${{km}}km`, gx + 3*dpr, 14*dpr);
    if (km !== 0) mCtx.fillText(`${{km}}km`, 6*dpr, gy - 3*dpr);
  }}

  // Draw NW-SE cross-section projection line A -> A'
  const [ax0, ay0] = mapProj(-30*ux_st, -30*uy_st, W, H);
  const [ax1, ay1] = mapProj( 30*ux_st,  30*uy_st, W, H);
  mCtx.save();
  mCtx.setLineDash([6*dpr, 5*dpr]);
  mCtx.strokeStyle = "rgba(148,163,184,0.35)";
  mCtx.lineWidth = 1.4*dpr;
  mCtx.beginPath(); mCtx.moveTo(ax0, ay0); mCtx.lineTo(ax1, ay1); mCtx.stroke();
  mCtx.restore();
  mCtx.fillStyle = "#94a3b8";
  mCtx.font = `bold ${{11*dpr}}px sans-serif`;
  mCtx.fillText("NW (A)", ax0 - 18*dpr, ay0 - 6*dpr);
  mCtx.fillText("SE (A')", ax1 - 14*dpr, ay1 + 14*dpr);

  // Draw 16 SCSN Seismic Stations
  for (const st of DATA.stations) {{
    const [sx, sy] = mapProj(st.x, st.y, W, H);
    mCtx.fillStyle = "#475569";
    mCtx.strokeStyle = "#94a3b8";
    mCtx.lineWidth = 1*dpr;
    mCtx.beginPath();
    mCtx.moveTo(sx, sy - 5*dpr);
    mCtx.lineTo(sx - 4.5*dpr, sy + 4*dpr);
    mCtx.lineTo(sx + 4.5*dpr, sy + 4*dpr);
    mCtx.closePath();
    mCtx.fill(); mCtx.stroke();
  }}

  // Filter active events up to curT
  const vis = [];
  let sumErr = 0;
  for (let i = 0; i < DATA.events.length; i++) {{
    const e = DATA.events[i];
    if (e.t <= curT) {{
      vis.push(i);
      const [px, py, pz] = getPos(e);
      sumErr += Math.hypot(px - e.ux, py - e.uy);
    }}
  }}
  document.getElementById("cntLbl").textContent = `${{vis.length}} / ${{DATA.events.length}} quakes shown`;
  document.getElementById("errLbl").textContent = mode === "usgs" ? "USGS Catalog Reference" : `Mean Horiz Δ vs USGS: ${{(sumErr/Math.max(vis.length,1)).toFixed(3)}} km`;
  timeRead.textContent = formatTime(curT);

  // Draw events on map
  for (const i of vis) {{
    const e = DATA.events[i];
    const [px, py, pz, sx, sy] = getPos(e);
    const [cx, cy] = mapProj(px, py, W, H);
    const isHov = (i === hoverIdx);
    const rad = Math.max(2.3, (e.m - 1.8) * 2.5) * dpr * (isHov ? 1.8 : 1.0);
    const recent = (curT - e.t) < 4.0;

    if (showVec && mode !== "usgs") {{
      const [ux, uy] = mapProj(e.ux, e.uy, W, H);
      mCtx.strokeStyle = "rgba(248, 250, 252, 0.45)";
      mCtx.lineWidth = 1.0 * dpr;
      mCtx.beginPath(); mCtx.moveTo(ux, uy); mCtx.lineTo(cx, cy); mCtx.stroke();
    }}
    if (showEllip && mode !== "usgs" && sx > 0) {{
      mCtx.strokeStyle = isHov ? "rgba(56,189,248,0.9)" : "rgba(125,211,252,0.22)";
      mCtx.lineWidth = (isHov ? 1.8 : 0.8) * dpr;
      mCtx.beginPath();
      mCtx.ellipse(cx, cy, Math.max(2*dpr, sx*sc*1.5), Math.max(2*dpr, sy*sc*1.5), 0, 0, 2*Math.PI);
      mCtx.stroke();
    }}

    mCtx.fillStyle = depthColor(pz, recent ? 1.0 : 0.78);
    mCtx.beginPath(); mCtx.arc(cx, cy, rad, 0, 2*Math.PI); mCtx.fill();
    if (isHov || recent) {{
      mCtx.strokeStyle = "#ffffff";
      mCtx.lineWidth = (isHov ? 2.0 : 1.0) * dpr;
      mCtx.stroke();
    }}
  }}

  // Draw M6.4 & M7.1 stars
  for (const lm of DATA.landmarks) {{
    if (lm.t <= curT) {{
      const [lx, ly] = mapProj(lm.x, lm.y, W, H);
      mCtx.fillStyle = "#f43f5e";
      mCtx.strokeStyle = "#ffffff";
      mCtx.lineWidth = 1.5*dpr;
      const r = (lm.m > 7 ? 10 : 8) * dpr;
      mCtx.beginPath();
      for (let k = 0; k < 10; k++) {{
        const a = k * Math.PI / 5 - Math.PI / 2;
        const rr = (k % 2 === 0) ? r : r * 0.45;
        if (k === 0) mCtx.moveTo(lx + rr*Math.cos(a), ly + rr*Math.sin(a));
        else mCtx.lineTo(lx + rr*Math.cos(a), ly + rr*Math.sin(a));
      }}
      mCtx.closePath(); mCtx.fill(); mCtx.stroke();
      mCtx.fillStyle = "#fecdd3";
      mCtx.font = `bold ${{11*dpr}}px sans-serif`;
      mCtx.fillText(`M${{lm.m}}`, lx + r + 4*dpr, ly + 4*dpr);
    }}
  }}

  // =========================================================================
  // RIGHT PANEL: 3D Depth Cross-Section along NW–SE Fault Strike (A -> A')
  // =========================================================================
  const DW = depCvs.width, DH = depCvs.height;
  dCtx.clearRect(0, 0, DW, DH);
  dCtx.fillStyle = "#08101c";
  dCtx.fillRect(0, 0, DW, DH);
  const pL = 52*dpr, pR = 20*dpr, pT = 26*dpr, pB = 38*dpr;
  const gw = DW - pL - pR, gh = DH - pT - pB;

  // Crustal velocity layer shading (Hadley-Kanamori SoCal Crust!)
  const zMax = 20.0;
  const zY = (z) => pT + (z / zMax) * gh;
  const layers = [
    [0, 5.5,  "rgba(56,189,248,0.06)",  "Upper Crust (Vp = 5.5 km/s)"],
    [5.5, 16, "rgba(16,185,129,0.05)",  "Mid Crust (Vp = 6.3 km/s)"],
    [16, 20,  "rgba(245,158,11,0.05)",  "Lower Crust (Vp = 6.7 km/s)"],
  ];
  for (const [z0, z1, col, lbl] of layers) {{
    dCtx.fillStyle = col;
    dCtx.fillRect(pL, zY(z0), gw, zY(z1) - zY(z0));
    dCtx.strokeStyle = "#1e293b";
    dCtx.lineWidth = 1*dpr;
    dCtx.beginPath(); dCtx.moveTo(pL, zY(z1)); dCtx.lineTo(pL + gw, zY(z1)); dCtx.stroke();
    dCtx.fillStyle = "#64748b";
    dCtx.font = `${{10*dpr}}px sans-serif`;
    dCtx.fillText(lbl, pL + 8*dpr, zY(z0) + 14*dpr);
  }}

  // Grid & axis labels
  dCtx.font = `${{10*dpr}}px monospace`;
  dCtx.fillStyle = "#94a3b8";
  for (let z = 0; z <= 20; z += 5) {{
    dCtx.fillText(`${{z}} km`, 8*dpr, zY(z) + 4*dpr);
  }}
  for (let s = -30; s <= 30; s += 10) {{
    const sx = pL + ((s + 32) / 64.0) * gw;
    dCtx.strokeStyle = "#16243a";
    dCtx.beginPath(); dCtx.moveTo(sx, pT); dCtx.lineTo(sx, pT + gh); dCtx.stroke();
    dCtx.fillText(`${{s}}`, sx - 8*dpr, pT + gh + 16*dpr);
  }}
  dCtx.fillStyle = "#cbd5e1";
  dCtx.font = `${{11*dpr}}px sans-serif`;
  dCtx.fillText("Distance Along Ridgecrest NW–SE Fault Strike (km)", pL + gw*0.24, DH - 8*dpr);

  // Plot quakes in depth cross-section
  for (const i of vis) {{
    const e = DATA.events[i];
    const [px, py, pz, , , sz] = getPos(e);
    const along = px * ux_st + py * uy_st;
    const dx = pL + ((along + 32) / 64.0) * gw;
    const dy = zY(Math.min(zMax, pz));
    const isHov = (i === hoverIdx);
    const rad = Math.max(2.2, (e.m - 1.8) * 2.3) * dpr * (isHov ? 1.8 : 1.0);
    if (showEllip && mode !== "usgs" && sz > 0) {{
      dCtx.strokeStyle = isHov ? "rgba(56,189,248,0.9)" : "rgba(125,211,252,0.20)";
      dCtx.lineWidth = 1*dpr;
      dCtx.beginPath(); dCtx.moveTo(dx, zY(Math.max(0, pz - sz))); dCtx.lineTo(dx, zY(Math.min(zMax, pz + sz))); dCtx.stroke();
    }}
    dCtx.fillStyle = depthColor(pz, 0.85);
    dCtx.beginPath(); dCtx.arc(dx, dy, rad, 0, 2*Math.PI); dCtx.fill();
    if (isHov) {{ dCtx.strokeStyle = "#fff"; dCtx.lineWidth = 2*dpr; dCtx.stroke(); }}
  }}
}}

mapCvs.addEventListener("mousemove", (ev) => {{
  const rect = mapCvs.getBoundingClientRect();
  const mx = (ev.clientX - rect.left) * devicePixelRatio;
  const my = (ev.clientY - rect.top) * devicePixelRatio;
  let best = -1, bestD = 16 * devicePixelRatio;
  for (let i = 0; i < DATA.events.length; i++) {{
    const e = DATA.events[i];
    if (e.t > curT) continue;
    const [px, py] = getPos(e);
    const [cx, cy] = mapProj(px, py, mapCvs.width, mapCvs.height);
    const d = Math.hypot(cx - mx, cy - my);
    if (d < bestD) {{ bestD = d; best = i; }}
  }}
  hoverIdx = best;
  draw();
  if (best >= 0) {{
    const e = DATA.events[best];
    const [px, py, pz, sx, sy, sz] = getPos(e);
    const dh = Math.hypot(px - e.ux, py - e.uy);
    const dz = Math.abs(pz - e.uz);
    tip.style.display = "block";
    tip.style.left = Math.min(window.innerWidth - 290, ev.clientX + 14) + "px";
    tip.style.top  = Math.min(window.innerHeight - 150, ev.clientY + 14) + "px";
    tip.innerHTML = `<b style="color:#38bdf8">M${{e.m.toFixed(1)}} Ridgecrest Earthquake</b><br>
      Time: ${{formatTime(e.t)}}<br>
      USGS: (${{e.lat}}°N, ${{e.lon}}°W) • z = ${{e.uz}} km<br>
      <b>nlloc-gpu (${{mode}}):</b> ΔHoriz = <b style="color:#6ee7b7">${{dh.toFixed(3)}} km</b>, Δz = <b>${{dz.toFixed(3)}} km</b><br>
      EDT 68% σ: (±${{sx}} km, ±${{sy}} km, ±${{sz}} km)`;
  }} else {{
    tip.style.display = "none";
  }}
}});
mapCvs.addEventListener("mouseleave", () => {{ hoverIdx = -1; tip.style.display = "none"; draw(); }});

slider.addEventListener("input", () => {{ curT = parseFloat(slider.value); draw(); }});
playBtn.addEventListener("click", () => {{
  playing = !playing;
  playBtn.textContent = playing ? "⏸ Pause" : "▶ Play Swarm";
  if (playing && curT >= maxT - 1) {{ curT = 0; slider.value = 0; }}
}});
function anim() {{
  if (playing) {{
    curT += 0.9;
    if (curT >= maxT) {{ curT = maxT; playing = false; playBtn.textContent = "▶ Play Swarm"; }}
    slider.value = curT;
    draw();
  }}
  requestAnimationFrame(anim);
}}
anim();

function setMode(m) {{
  mode = m;
  for (const id of ["mClean","mOutl","mUsgs"]) document.getElementById(id).classList.remove("active");
  document.getElementById(m === "clean" ? "mClean" : (m === "outl" ? "mOutl" : "mUsgs")).classList.add("active");
  draw();
}}
document.getElementById("mClean").onclick = () => setMode("clean");
document.getElementById("mOutl").onclick  = () => setMode("outl");
document.getElementById("mUsgs").onclick  = () => setMode("usgs");
document.getElementById("mEllip").onclick = (ev) => {{ showEllip = !showEllip; ev.target.classList.toggle("active"); draw(); }};
document.getElementById("mVec").onclick   = (ev) => {{ showVec = !showVec; ev.target.classList.toggle("active"); draw(); }};

window.addEventListener("resize", resize);
resize();
</script>
</body>
</html>
"""
    out_html = "/home/suzunik/nlloc-gpu/ridgecrest_3d_quake_map.html"
    with open(out_html, "w") as f:
        f.write(html)
    print(f"Generated {out_html} ({os.path.getsize(out_html)/1024:.1f} KB, {len(events)} real earthquakes)")

if __name__ == "__main__":
    main()
