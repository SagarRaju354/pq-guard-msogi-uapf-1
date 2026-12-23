/* PQ Guard — Enhanced Power Quality Control (MSOGI-FLL + Notch Filter)
 * Pure offline vanilla JS frontend: high-DPI Canvas oscilloscopes, SVG PME
 * dashboards, live Bode analyzer, FFT studio, and automatic alert engine.
 */

(() => {
  "use strict";

  const state = {
    meta: null,
    sim: null,
    bode: null,
    compare: null,
    sensitivity: null,
    alertFilter: "ALL",
    hoverTimeMs: null,
    playing: false,
    rafId: null,
    lastFrameTs: 0,
    zoomMs: 220,
    offsetMs: 80,
    activeTab: "overview",
    compEnabled: true,
    lastBeepKey: "",
    req: {
      scenario: "harmonics",
      filter_type: "MSOGI",
      compensation_enabled: true,
      m: 1.414,
      k: 0.707,
      omega_n: 314.159,
      irradiance_wm2: 1000,
      h3_pct: 22,
      h5_pct: 26,
      h7_pct: 18,
      h11_pct: 12,
      sag_depth_pct: 40,
      swell_height_pct: 40,
      dc_offset_a: 0,
      unbalanced_load: false,
      load_pf_lag_deg: 26,
      include_switching_ripple: true,
    },
  };

  const $ = (id) => document.getElementById(id);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  function setLoading(on) {
    $("loading-bar").classList.toggle("hidden", !on);
  }

  // ------------------------------------------------------------------
  // Canvas Setup & High-DPI Plot Helpers
  // ------------------------------------------------------------------
  function prepCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const w = Math.max(200, Math.floor(rect.width));
    const h = Math.max(120, Math.floor(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function niceBounds(arrays, padFrac = 0.12, symmetric = false) {
    let mn = Infinity;
    let mx = -Infinity;
    for (const arr of arrays) {
      for (let i = 0; i < arr.length; i++) {
        const v = arr[i];
        if (Number.isFinite(v)) {
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
      }
    }
    if (!Number.isFinite(mn) || !Number.isFinite(mx)) return [-1, 1];
    if (symmetric) {
      const m = Math.max(Math.abs(mn), Math.abs(mx), 1e-3);
      return [-m * (1 + padFrac), m * (1 + padFrac)];
    }
    const span = Math.max(mx - mn, 1e-3);
    return [mn - span * padFrac, mx + span * padFrac];
  }

  function drawScope(canvasId, xArr, seriesList, opts = {}) {
    const canvas = $(canvasId);
    if (!canvas || !xArr || xArr.length < 2) return;
    const { ctx, w, h } = prepCanvas(canvas);
    const pad = { l: 50, r: 14, t: 18, b: 26 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const xMin = opts.xMin ?? xArr[0];
    const xMax = opts.xMax ?? xArr[xArr.length - 1];
    const spanX = Math.max(xMax - xMin, 1e-6);

    // slice indices inside view
    let i0 = 0;
    while (i0 < xArr.length - 1 && xArr[i0] < xMin) i0++;
    let i1 = i0;
    while (i1 < xArr.length - 1 && xArr[i1] < xMax) i1++;
    if (i0 > 0) i0--;
    if (i1 < xArr.length - 1) i1++;

    const visibleArrays = seriesList
      .filter((s) => s.visible !== false && s.data)
      .map((s) => s.data.slice(i0, i1 + 1));
    let [yMin, yMax] = opts.yRange ?? niceBounds(visibleArrays, 0.14, opts.symmetric ?? false);
    if (yMax <= yMin) yMax = yMin + 1;

    const tx = (x) => pad.l + ((x - xMin) / spanX) * pw;
    const ty = (y) => pad.t + ph - ((y - yMin) / (yMax - yMin)) * ph;

    // Fault window shading
    const shadings = opts.shadeWindows || [];
    for (const sw of shadings) {
      if (sw && sw[1] > sw[0]) {
        const sx0 = Math.max(pad.l, tx(sw[0]));
        const sx1 = Math.min(pad.l + pw, tx(sw[1]));
        if (sx1 > sx0) {
          ctx.fillStyle = sw[2] || "rgba(220,38,38,0.08)";
          ctx.fillRect(sx0, pad.t, sx1 - sx0, ph);
          if (sw[3]) {
            ctx.fillStyle = css("--text-3");
            ctx.font = "600 9.5px Segoe UI, sans-serif";
            ctx.fillText(sw[3], sx0 + 4, pad.t + 11);
          }
        }
      }
    }

    // Gridlines
    ctx.strokeStyle = css("--grid-line");
    ctx.lineWidth = 1;
    ctx.beginPath();
    const yTicks = 4;
    for (let i = 0; i <= yTicks; i++) {
      const yy = pad.t + (ph * i) / yTicks;
      ctx.moveTo(pad.l, yy);
      ctx.lineTo(pad.l + pw, yy);
    }
    const xTicks = 5;
    for (let i = 0; i <= xTicks; i++) {
      const xx = pad.l + (pw * i) / xTicks;
      ctx.moveTo(xx, pad.t);
      ctx.lineTo(xx, pad.t + ph);
    }
    ctx.stroke();

    // Optional reference lines
    if (opts.hLines) {
      for (const hl of opts.hLines) {
        if (hl.y >= yMin && hl.y <= yMax) {
          ctx.save();
          ctx.strokeStyle = hl.color;
          ctx.lineWidth = 1.2;
          ctx.setLineDash([5, 4]);
          ctx.beginPath();
          ctx.moveTo(pad.l, ty(hl.y));
          ctx.lineTo(pad.l + pw, ty(hl.y));
          ctx.stroke();
          ctx.restore();
          if (hl.label) {
            ctx.fillStyle = hl.color;
            ctx.font = "700 9.5px Segoe UI, sans-serif";
            ctx.fillText(hl.label, pad.l + 4, Math.max(pad.t + 10, ty(hl.y) - 3));
          }
        }
      }
    }

    // Zero baseline
    if (yMin < 0 && yMax > 0) {
      ctx.strokeStyle = css("--border-strong");
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.l, ty(0));
      ctx.lineTo(pad.l + pw, ty(0));
      ctx.stroke();
    }

    // Clip & plot traces
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, pw, ph);
    ctx.clip();
    for (const s of seriesList) {
      if (s.visible === false || !s.data) continue;
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 1.6;
      if (s.dash) ctx.setLineDash(s.dash);
      if (s.alpha != null) ctx.globalAlpha = s.alpha;
      ctx.beginPath();
      let started = false;
      for (let i = i0; i <= i1; i++) {
        const px = tx(xArr[i]);
        const py = ty(s.data[i]);
        if (!started) { ctx.moveTo(px, py); started = true; }
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }
    ctx.restore();

    // Axes labels
    ctx.fillStyle = css("--text-3");
    ctx.font = "10px Cascadia Mono, Consolas, monospace";
    ctx.textAlign = "right";
    for (let i = 0; i <= yTicks; i++) {
      const val = yMax - ((yMax - yMin) * i) / yTicks;
      const fmt = opts.yFmt ? opts.yFmt(val) : (Math.abs(val) >= 100 ? val.toFixed(0) : val.toFixed(Math.abs(val) >= 10 ? 1 : 2));
      ctx.fillText(fmt, pad.l - 6, pad.t + (ph * i) / yTicks + 3);
    }
    ctx.textAlign = "center";
    for (let i = 0; i <= xTicks; i++) {
      const val = xMin + (spanX * i) / xTicks;
      ctx.fillText(`${val.toFixed(0)}`, pad.l + (pw * i) / xTicks, h - 8);
    }
    if (opts.yUnit) {
      ctx.textAlign = "left";
      ctx.font = "600 9.5px Segoe UI, sans-serif";
      ctx.fillText(opts.yUnit, 6, 11);
    }
    ctx.textAlign = "right";
    ctx.font = "600 9.5px Segoe UI, sans-serif";
    ctx.fillText(opts.xLabel || "ms", w - 6, h - 8);

    // Compact legend top-right
    let lx = pad.l + pw;
    ctx.font = "600 10px Segoe UI, sans-serif";
    for (let i = seriesList.length - 1; i >= 0; i--) {
      const s = seriesList[i];
      if (s.visible === false || !s.label) continue;
      const tw = ctx.measureText(s.label).width;
      lx -= tw + 18;
      if (lx < pad.l) break;
      ctx.fillStyle = s.color;
      ctx.fillRect(lx, 5, 10, 3);
      ctx.fillStyle = css("--text-2");
      ctx.textAlign = "left";
      ctx.fillText(s.label, lx + 13, 10);
    }

    // Hover cursor
    if (opts.syncHover && state.hoverTimeMs != null && state.hoverTimeMs >= xMin && state.hoverTimeMs <= xMax) {
      const hx = tx(state.hoverTimeMs);
      ctx.save();
      ctx.strokeStyle = css("--primary");
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, pad.t);
      ctx.lineTo(hx, pad.t + ph);
      ctx.stroke();
      ctx.restore();
    }

    // Attach metadata for hover hit-testing
    canvas._scopeMeta = { pad, pw, xMin, xMax };
  }

  function drawGroupedBars(canvasId, labels, s1, s2, opts = {}) {
    const canvas = $(canvasId);
    if (!canvas) return;
    const { ctx, w, h } = prepCanvas(canvas);
    const pad = { l: 42, r: 12, t: 20, b: 28 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const maxV = Math.max(opts.minMax || 6, ...s1.data, ...s2.data, (opts.limitY || 0) * 1.2) * 1.12;
    const ty = (y) => pad.t + ph - (y / maxV) * ph;

    ctx.strokeStyle = css("--grid-line");
    ctx.beginPath();
    for (let i = 0; i <= 4; i++) {
      const yy = pad.t + (ph * i) / 4;
      ctx.moveTo(pad.l, yy);
      ctx.lineTo(pad.l + pw, yy);
    }
    ctx.stroke();

    const n = labels.length;
    const slot = pw / Math.max(1, n);
    const bw = Math.max(2, Math.min(14, (slot - 4) / 2));

    for (let i = 0; i < n; i++) {
      const cx = pad.l + i * slot + slot / 2;
      const h1 = (s1.data[i] / maxV) * ph;
      const h2 = (s2.data[i] / maxV) * ph;
      ctx.fillStyle = s1.color;
      ctx.fillRect(cx - bw - 1, pad.t + ph - h1, bw, h1);
      ctx.fillStyle = s2.color;
      ctx.fillRect(cx + 1, pad.t + ph - h2, bw, h2);

      if (n <= 14 || i % 2 === 0) {
        ctx.fillStyle = css("--text-3");
        ctx.font = "9.5px Cascadia Mono, Consolas, monospace";
        ctx.textAlign = "center";
        ctx.fillText(String(labels[i]), cx, h - 10);
      }
    }

    if (opts.limitY != null && opts.limitY <= maxV) {
      ctx.save();
      ctx.strokeStyle = css("--crit");
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(pad.l, ty(opts.limitY));
      ctx.lineTo(pad.l + pw, ty(opts.limitY));
      ctx.stroke();
      ctx.fillStyle = css("--crit");
      ctx.font = "700 9.5px Segoe UI, sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(opts.limitLabel || `Limit ${opts.limitY}%`, pad.l + pw - 2, ty(opts.limitY) - 4);
      ctx.restore();
    }

    ctx.fillStyle = css("--text-3");
    ctx.font = "10px Cascadia Mono, Consolas, monospace";
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      ctx.fillText((maxV * (1 - i / 4)).toFixed(1), pad.l - 5, pad.t + (ph * i) / 4 + 3);
    }

    // Legend
    ctx.textAlign = "left";
    ctx.font = "600 10px Segoe UI, sans-serif";
    ctx.fillStyle = s1.color; ctx.fillRect(pad.l, 5, 9, 9);
    ctx.fillStyle = css("--text-2"); ctx.fillText(s1.label, pad.l + 13, 13);
    const off2 = pad.l + 24 + ctx.measureText(s1.label).width;
    ctx.fillStyle = s2.color; ctx.fillRect(off2, 5, 9, 9);
    ctx.fillStyle = css("--text-2"); ctx.fillText(s2.label, off2 + 13, 13);
  }

  function drawBodePanel(canvasId, wArr, seriesObj, omegaN) {
    const canvas = $(canvasId);
    if (!canvas || !wArr) return;
    const { ctx, w, h } = prepCanvas(canvas);
    const pad = { l: 48, r: 12, t: 18, b: 22 };
    const halfGap = 18;
    const magH = (h - pad.t - pad.b - halfGap) * 0.56;
    const phTop = pad.t + magH + halfGap;
    const phH = h - phTop - pad.b;
    const pw = w - pad.l - pad.r;

    const lMin = Math.log10(wArr[0]);
    const lMax = Math.log10(wArr[wArr.length - 1]);
    const tx = (wv) => pad.l + ((Math.log10(wv) - lMin) / (lMax - lMin)) * pw;

    const magMin = -105, magMax = 12;
    const tyM = (d) => pad.t + magH - ((Math.max(magMin, Math.min(magMax, d)) - magMin) / (magMax - magMin)) * magH;

    let pMin = Infinity, pMax = -Infinity;
    for (const k of Object.keys(seriesObj)) {
      for (const v of seriesObj[k].phase_deg) {
        if (v < pMin) pMin = v;
        if (v > pMax) pMax = v;
      }
    }
    pMin = Math.floor(pMin / 90) * 90;
    pMax = Math.ceil(pMax / 90) * 90;
    if (pMax <= pMin) { pMin = -180; pMax = 180; }
    const tyP = (p) => phTop + phH - ((p - pMin) / (pMax - pMin)) * phH;

    // Grids
    ctx.strokeStyle = css("--grid-line");
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let dec = Math.ceil(lMin); dec <= Math.floor(lMax); dec++) {
      const x = tx(10 ** dec);
      ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + magH);
      ctx.moveTo(x, phTop); ctx.lineTo(x, phTop + phH);
    }
    for (let db = -90; db <= 0; db += 30) {
      const y = tyM(db);
      ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y);
    }
    for (let p = pMin; p <= pMax; p += 90) {
      const y = tyP(p);
      ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y);
    }
    ctx.stroke();

    // Resonance line omega_n
    if (omegaN >= wArr[0] && omegaN <= wArr[wArr.length - 1]) {
      const rx = tx(omegaN);
      ctx.save();
      ctx.strokeStyle = css("--crit");
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(rx, pad.t); ctx.lineTo(rx, phTop + phH);
      ctx.stroke();
      ctx.fillStyle = css("--crit");
      ctx.font = "700 9px Cascadia Mono, monospace";
      ctx.textAlign = "left";
      ctx.fillText(`ωn=${omegaN.toFixed(0)}`, rx + 3, pad.t + 10);
      ctx.restore();
    }

    const styles = {
      SOGI: { color: "#10b981", dash: [2, 3], width: 1.8 },
      ESOGI: { color: "#f59e0b", dash: [6, 4], width: 1.7 },
      MSOGI: { color: "#2563eb", dash: null, width: 2.3 },
    };

    for (const key of ["SOGI", "ESOGI", "MSOGI"]) {
      const item = seriesObj[key];
      if (!item) continue;
      const st = styles[key];
      ctx.save();
      ctx.strokeStyle = st.color; ctx.lineWidth = st.width;
      if (st.dash) ctx.setLineDash(st.dash);
      ctx.beginPath();
      for (let i = 0; i < wArr.length; i++) {
        const px = tx(wArr[i]), py = tyM(item.mag_db[i]);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.beginPath();
      for (let i = 0; i < wArr.length; i++) {
        const px = tx(wArr[i]), py = tyP(item.phase_deg[i]);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Labels
    ctx.fillStyle = css("--text-3");
    ctx.font = "9.5px Cascadia Mono, Consolas, monospace";
    ctx.textAlign = "right";
    for (let db = -90; db <= 0; db += 30) {
      ctx.fillText(`${db} dB`, pad.l - 5, tyM(db) + 3);
    }
    for (let p = pMin; p <= pMax; p += Math.max(90, (pMax - pMin) / 4)) {
      ctx.fillText(`${p.toFixed(0)}°`, pad.l - 5, tyP(p) + 3);
    }
    ctx.textAlign = "center";
    for (let dec = Math.ceil(lMin); dec <= Math.floor(lMax); dec++) {
      ctx.fillText(`10^${dec}`, tx(10 ** dec), h - 6);
    }
    // Legend
    let lx = pad.l + pw;
    ctx.font = "600 10px Segoe UI, sans-serif";
    for (const key of ["MSOGI", "ESOGI", "SOGI"]) {
      const tw = ctx.measureText(key).width;
      lx -= tw + 18;
      ctx.fillStyle = styles[key].color;
      ctx.fillRect(lx, 5, 10, 3);
      ctx.fillStyle = css("--text-2");
      ctx.textAlign = "left";
      ctx.fillText(key, lx + 13, 10);
    }
    ctx.fillStyle = css("--text-3");
    ctx.textAlign = "left";
    ctx.fillText("Mag (dB)", pad.l, 11);
    ctx.fillText("Phase (deg)", pad.l, phTop - 4);
  }

  // ------------------------------------------------------------------
  // SVG Charts & Diagrams
  // ------------------------------------------------------------------
  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (text != null) el.textContent = text;
    return el;
  }

  function renderHealthGauge(score) {
    const svg = $("gauge-health");
    svg.innerHTML = "";
    const r = 31, cx = 40, cy = 40, circ = 2 * Math.PI * r;
    const col = score >= 85 ? css("--good") : score >= 65 ? css("--warn") : css("--crit");
    svg.appendChild(svgEl("circle", { cx, cy, r, fill: "none", stroke: css("--border"), "stroke-width": 8 }));
    svg.appendChild(svgEl("circle", {
      cx, cy, r, fill: "none", stroke: col, "stroke-width": 8,
      "stroke-linecap": "round",
      "stroke-dasharray": `${(circ * score) / 100} ${circ}`,
      transform: `rotate(-90 ${cx} ${cy})`,
    }));
    const txt = svgEl("text", { x: cx, y: cy + 5, "text-anchor": "middle", fill: col, "font-size": 16, "font-weight": 800, "font-family": "Cascadia Mono, monospace" }, `${score}`);
    svg.appendChild(txt);
  }

  function renderDonut(svgId, legendId, items) {
    const svg = $(svgId);
    svg.innerHTML = "";
    const total = items.reduce((a, b) => a + b.value, 0);
    const cx = 90, cy = 90, r = 60, sw = 24, circ = 2 * Math.PI * r;

    if (total === 0) {
      svg.appendChild(svgEl("circle", { cx, cy, r, fill: "none", stroke: css("--good"), "stroke-width": sw, opacity: 0.25 }));
      svg.appendChild(svgEl("text", { x: cx, y: cy + 5, "text-anchor": "middle", fill: css("--good"), "font-size": 13, "font-weight": 700 }, "No Faults"));
    } else {
      let acc = 0;
      for (const it of items) {
        if (it.value <= 0) continue;
        const frac = it.value / total;
        const seg = svgEl("circle", {
          cx, cy, r, fill: "none", stroke: it.color, "stroke-width": sw,
          "stroke-dasharray": `${frac * circ} ${circ}`,
          "stroke-dashoffset": `${-acc * circ}`,
          transform: `rotate(-90 ${cx} ${cy})`,
        });
        seg.appendChild(svgEl("title", {}, `${it.label}: ${it.value} (${(frac * 100).toFixed(1)}%)`));
        svg.appendChild(seg);
        acc += frac;
      }
      svg.appendChild(svgEl("text", { x: cx, y: cy + 4, "text-anchor": "middle", fill: css("--text"), "font-size": 20, "font-weight": 800, "font-family": "Cascadia Mono, monospace" }, String(total)));
      svg.appendChild(svgEl("text", { x: cx, y: cy + 19, "text-anchor": "middle", fill: css("--text-3"), "font-size": 9.5, "font-weight": 600 }, "Events"));
    }

    if (legendId) {
      const leg = $(legendId);
      leg.innerHTML = "";
      const nonZero = items.filter((i) => i.value > 0);
      const list = nonZero.length ? nonZero : items.slice(0, 4);
      for (const it of list) {
        const pct = total > 0 ? ` (${((it.value / total) * 100).toFixed(0)}%)` : "";
        const row = document.createElement("div");
        row.className = "legend-item";
        row.innerHTML = `<span class="legend-left"><span class="swatch" style="background:${it.color}"></span>${it.label}</span><strong class="mono">${it.value}${pct}</strong>`;
        leg.appendChild(row);
      }
    }
  }

  function renderAttributionChart(matrix) {
    const svg = $("chart-attribution");
    svg.innerHTML = "";
    const cats = [
      { label: "Impact", obj: matrix.impact },
      { label: "No Impact (Mitigated)", obj: matrix.no_impact },
    ];
    const maxSum = Math.max(
      2,
      cats[0].obj.external + cats[0].obj.internal + cats[0].obj.undetermined,
      cats[1].obj.external + cats[1].obj.internal + cats[1].obj.undetermined
    );
    const padL = 36, padB = 34, top = 22, h = 190 - top - padB;
    for (let i = 0; i <= 4; i++) {
      const y = top + (h * i) / 4;
      svg.appendChild(svgEl("line", { x1: padL, x2: 345, y1: y, y2: y, stroke: css("--grid-line"), "stroke-width": 1 }));
      const val = Math.round(maxSum * (1 - i / 4));
      svg.appendChild(svgEl("text", { x: padL - 6, y: y + 4, "text-anchor": "end", fill: css("--text-3"), "font-size": 10, "font-family": "Cascadia Mono, monospace" }, String(val)));
    }
    const cols = { external: "#f59e0b", internal: "#6366f1", undetermined: "#94a3b8" };
    cats.forEach((c, idx) => {
      const bx = 95 + idx * 145;
      let yCur = top + h;
      for (const k of ["external", "internal", "undetermined"]) {
        const v = c.obj[k];
        if (v <= 0) continue;
        const bh = (v / maxSum) * h;
        yCur -= bh;
        const rect = svgEl("rect", { x: bx, y: yCur, width: 58, height: bh, rx: 3, fill: cols[k] });
        rect.appendChild(svgEl("title", {}, `${c.label} · ${k}: ${v}`));
        svg.appendChild(rect);
      }
      svg.appendChild(svgEl("text", { x: bx + 29, y: top + h + 16, "text-anchor": "middle", fill: css("--text-2"), "font-size": 11, "font-weight": 600 }, c.label));
    });
    const leg = [["External (Grid)", cols.external], ["Internal (Load/PV)", cols.internal], ["Undetermined", cols.undetermined]];
    let lx = 52;
    for (const [lb, co] of leg) {
      svg.appendChild(svgEl("rect", { x: lx, y: 176, width: 9, height: 9, rx: 2, fill: co }));
      svg.appendChild(svgEl("text", { x: lx + 13, y: 184, fill: css("--text-3"), "font-size": 10, "font-weight": 600 }, lb));
      lx += 108;
    }
  }

  function renderPowerFlowDiagram(kpis, compOn, irrAvg) {
    const svg = $("svg-powerflow");
    svg.innerHTML = "";
    const exporting = kpis.p_grid_avg_kw < -0.5;
    const night = irrAvg < 50;

    function box(x, y, w, h, title, val, sub, accent) {
      svg.appendChild(svgEl("rect", { x, y, width: w, height: h, rx: 9, fill: css("--surface-2"), stroke: accent, "stroke-width": 1.8 }));
      svg.appendChild(svgEl("text", { x: x + w / 2, y: y + 20, "text-anchor": "middle", fill: css("--text"), "font-size": 11.5, "font-weight": 700 }, title));
      svg.appendChild(svgEl("text", { x: x + w / 2, y: y + 39, "text-anchor": "middle", fill: accent, "font-size": 13.5, "font-weight": 800, "font-family": "Cascadia Mono, monospace" }, val));
      svg.appendChild(svgEl("text", { x: x + w / 2, y: y + 54, "text-anchor": "middle", fill: css("--text-3"), "font-size": 9.8 }, sub));
    }

    function arrow(x1, y1, x2, y2, color, label) {
      svg.appendChild(svgEl("line", { x1, y1, x2, y2, stroke: color, "stroke-width": 2.4 }));
      const ang = Math.atan2(y2 - y1, x2 - x1);
      const sz = 6;
      const pts = `${x2},${y2} ${x2 - sz * Math.cos(ang - 0.5)},${y2 - sz * Math.sin(ang - 0.5)} ${x2 - sz * Math.cos(ang + 0.5)},${y2 - sz * Math.sin(ang + 0.5)}`;
      svg.appendChild(svgEl("polygon", { points: pts, fill: color }));
      if (label) {
        svg.appendChild(svgEl("text", { x: (x1 + x2) / 2, y: (y1 + y2) / 2 - 6, "text-anchor": "middle", fill: color, "font-size": 9.5, "font-weight": 700 }, label));
      }
    }

    box(12, 22, 118, 64, "Utility Grid", `${kpis.p_grid_avg_kw > 0 ? "+" : ""}${kpis.p_grid_avg_kw.toFixed(1)} kW`, `415 V · PF ${kpis.pf_compensated.toFixed(3)}`, exporting ? css("--good") : css("--primary"));
    box(170, 22, 120, 64, "SAPF (Series)", compOn ? "ACTIVE" : "BYPASSED", compOn ? `V_THD ${kpis.v_thd_after_pct}%` : "No Voltage Fix", compOn ? css("--info") : css("--crit"));
    box(330, 22, 118, 64, "Nonlinear Load", `${kpis.p_load_avg_kw.toFixed(1)} kW`, `I_THD ${kpis.i_thd_before_pct}%`, css("--warn"));

    box(170, 118, 120, 64, "DC Bus & PAPF", `${kpis.v_dc_avg.toFixed(1)} V`, compOn ? `I_THD ${kpis.i_thd_after_pct}%` : "BYPASSED", css("--purple"));
    box(12, 118, 118, 64, "Solar PV Array", `${kpis.p_pvg_avg_kw.toFixed(1)} kW`, night ? "DSTATCOM Mode" : `${irrAvg.toFixed(0)} W/m²`, night ? css("--text-3") : css("--good"));
    box(330, 118, 118, 64, "PQ Monitor", state.sim.monitoring.operating_status.state, `${kpis.total_events} Alert(s)`, state.sim.monitoring.operating_status.state === "CRITICAL" ? css("--crit") : css("--good"));

    // Power flow arrows
    if (exporting) {
      arrow(170, 54, 130, 54, css("--good"), "Export");
    } else {
      arrow(130, 54, 170, 54, css("--primary"), "Import");
    }
    arrow(290, 54, 330, 54, css("--info"), "Clean V");
    if (!night) {
      arrow(130, 150, 170, 150, css("--good"), "P_pvg");
    }
    arrow(230, 118, 230, 86, css("--purple"), "V_dc");
    arrow(290, 150, 330, 150, css("--text-3"), "Telemetry");
  }

  function renderArchitectureDiagram() {
    const svg = $("svg-architecture");
    if (!svg || svg.childNodes.length) return;
    function node(x, y, w, h, title, sub, col) {
      svg.appendChild(svgEl("rect", { x, y, width: w, height: h, rx: 8, fill: css("--surface-2"), stroke: col, "stroke-width": 1.8 }));
      svg.appendChild(svgEl("text", { x: x + w / 2, y: y + 21, "text-anchor": "middle", fill: css("--text"), "font-size": 11.5, "font-weight": 700 }, title));
      svg.appendChild(svgEl("text", { x: x + w / 2, y: y + 37, "text-anchor": "middle", fill: css("--text-3"), "font-size": 9.8 }, sub));
    }
    function line(x1, y1, x2, y2, col) {
      svg.appendChild(svgEl("line", { x1, y1, x2, y2, stroke: col, "stroke-width": 2 }));
    }
    node(14, 24, 128, 52, "Utility Grid (RYB)", "415 V · 50 Hz · v_g", "#dc2626");
    node(176, 24, 146, 52, "Series Transformer", "L_s=4mH · SAPF VSC", "#0284c7");
    node(358, 24, 148, 52, "Nonlinear Load", "Bridge Rectifier + RL", "#d97706");
    node(546, 24, 168, 52, "Smart PQ Monitor", "FFT THD · Sag/Swell · PF", "#059669");
    node(748, 24, 156, 52, "Alert & Export Hub", "IEEE-519 / 1159 · CSV", "#dc2626");

    node(14, 124, 128, 52, "PV Array (MPPT)", "41 kW · 24s × 8p", "#059669");
    node(176, 124, 146, 52, "DC Bus Capacitor", "725 V · 9400 µF · PI", "#7c3aed");
    node(358, 124, 148, 52, "PAPF Shunt VSC", "L_p=1mH · Hysteresis", "#2563eb");
    node(546, 124, 358, 52, "MSOGI-FLL + Complementary Notch Filter", "G_IP & G_QP · m=1.414, k=0.707, ωn=314.16 rad/s (Eq. 6–8)", "#2563eb");

    line(142, 50, 176, 50, "#64748b");
    line(322, 50, 358, 50, "#64748b");
    line(506, 50, 546, 50, "#059669");
    line(714, 50, 748, 50, "#dc2626");
    line(142, 150, 176, 150, "#059669");
    line(322, 150, 358, 150, "#7c3aed");
    line(249, 124, 249, 76, "#7c3aed");
    line(432, 124, 432, 76, "#2563eb");
    line(506, 150, 546, 150, "#2563eb");
    svg.appendChild(svgEl("line", { x1: 630, y1: 124, x2: 630, y2: 76, stroke: "#2563eb", "stroke-width": 1.6, "stroke-dasharray": "4 3" }));
    svg.appendChild(svgEl("text", { x: 460, y: 204, "text-anchor": "middle", fill: css("--text-3"), "font-size": 10.5 }, "Signal path: SOGI extracts fundamental (0 dB, 0°/-90°) + LPF blocks quadrature DC + (1 − G_NF) attenuates lower/higher harmonics."));
  }

  // ------------------------------------------------------------------
  // Render Functions for Each Tab
  // ------------------------------------------------------------------
  function updateHeaderAndBanner() {
    const pq = state.sim.monitoring;
    const st = pq.operating_status;
    const k = pq.kpis;

    $("hdr-crit").textContent = k.critical_count;
    $("hdr-warn").textContent = k.warning_count;
    $("hdr-info").textContent = k.info_count;
    $("hdr-total").textContent = k.total_events;
    $("nav-alert-count").textContent = k.total_events;

    const badge = $("status-badge");
    badge.className = `status-badge ${st.state.toLowerCase()}`;
    $("status-badge-text").textContent = st.state;

    const tbtn = $("btn-comp-toggle");
    tbtn.classList.toggle("active", state.compEnabled);
    $("comp-toggle-label").textContent = state.compEnabled ? "UAPF: ON" : "UAPF: BYPASS";

    // Automatic warning banner
    const banner = $("auto-warning-banner");
    const unmitCrit = pq.alerts.filter((a) => a.severity === "CRITICAL" && !a.mitigated);
    const unmitWarn = pq.alerts.filter((a) => a.severity === "WARNING" && !a.mitigated);
    const mitAny = pq.alerts.filter((a) => a.severity !== "INFO" && a.mitigated);

    if (unmitCrit.length > 0) {
      banner.className = "warning-banner";
      $("wb-icon").textContent = "!";
      $("wb-title").textContent = `AUTOMATIC CRITICAL WARNING — ${unmitCrit.length} Unmitigated Power Quality Fault(s)`;
      $("wb-detail").textContent = unmitCrit.map((a) => `${a.category}: ${a.value}`).slice(0, 3).join(" · ");
      $("wb-mitigate-btn").classList.toggle("hidden", state.compEnabled);
      maybeBeep(`crit-${state.req.scenario}-${state.req.filter_type}-${state.compEnabled}`);
    } else if (unmitWarn.length > 0) {
      banner.className = "warning-banner warn-mode";
      $("wb-icon").textContent = "!";
      $("wb-title").textContent = `AUTOMATIC WARNING — Poor Power Quality Detected (${unmitWarn.length})`;
      $("wb-detail").textContent = unmitWarn.map((a) => `${a.category}: ${a.value}`).slice(0, 3).join(" · ");
      $("wb-mitigate-btn").classList.toggle("hidden", state.compEnabled);
    } else if (mitAny.length > 0) {
      banner.className = "warning-banner info-mode";
      $("wb-icon").textContent = "✓";
      $("wb-title").textContent = `Disturbance Detected & Actively Compensated by ${state.req.filter_type}-UAPF`;
      $("wb-detail").textContent = `Mitigated ${mitAny.length} event(s): V_THD ${k.v_thd_before_pct}% → ${k.v_thd_after_pct}% | I_THD ${k.i_thd_before_pct}% → ${k.i_thd_after_pct}% | Grid PF ${k.pf_compensated.toFixed(3)}.`;
      $("wb-mitigate-btn").classList.add("hidden");
    } else {
      banner.className = "warning-banner hidden";
    }
  }

  function maybeBeep(key) {
    if (!$("chk-audio-alert").checked || state.lastBeepKey === key) return;
    state.lastBeepKey = key;
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      const ac = new AC();
      const osc = ac.createOscillator();
      const gain = ac.createGain();
      osc.frequency.value = 660;
      gain.gain.value = 0.06;
      osc.connect(gain);
      gain.connect(ac.destination);
      osc.start();
      osc.stop(ac.currentTime + 0.18);
    } catch { /* ignore autoplay block */ }
  }

  function renderOverview() {
    const pq = state.sim.monitoring;
    const wf = state.sim.waveforms;
    const k = pq.kpis;
    const st = pq.operating_status;
    const tr = pq.trends;

    // KPIs
    $("kpi-health").textContent = st.health_score;
    renderHealthGauge(st.health_score);
    const pill = $("kpi-state-pill");
    pill.textContent = st.state;
    pill.className = `mini-pill ${st.state === "NORMAL" ? "pass" : st.state === "COMPENSATED" ? "info" : st.state === "WARNING" ? "warn" : "crit"}`;
    $("kpi-mode").textContent = st.mode;

    $("kpi-vthd-after").textContent = k.v_thd_after_pct.toFixed(2);
    $("kpi-vthd-before").textContent = `${k.v_thd_before_pct.toFixed(2)}%`;
    $("kpi-vthd-red").textContent = k.v_thd_reduction_pct > 0 ? `↓ ${k.v_thd_reduction_pct}%` : "Clean";
    $("kpi-vthd-red").className = `delta ${st.ieee519_voltage_pass ? "good" : "bad"}`;
    const vb = $("kpi-vthd-badge");
    vb.textContent = st.ieee519_voltage_pass ? "IEEE-519 ✓" : "EXCEEDS 5%";
    vb.className = `mini-pill ${st.ieee519_voltage_pass ? "pass" : "crit"}`;

    $("kpi-ithd-after").textContent = k.i_thd_after_pct.toFixed(2);
    $("kpi-ithd-before").textContent = `${k.i_thd_before_pct.toFixed(2)}%`;
    $("kpi-ithd-red").textContent = k.i_thd_reduction_pct > 0 ? `↓ ${k.i_thd_reduction_pct}%` : "—";
    $("kpi-ithd-red").className = `delta ${st.ieee519_current_pass ? "good" : "bad"}`;
    const ib = $("kpi-ithd-badge");
    ib.textContent = st.ieee519_current_pass ? "IEEE-519 ✓" : "EXCEEDS 5%";
    ib.className = `mini-pill ${st.ieee519_current_pass ? "pass" : "crit"}`;

    $("kpi-pf-comp").textContent = k.pf_compensated.toFixed(3);
    $("kpi-dpf-note").textContent = `DPF ${(k.dpf_compensated ?? k.pf_compensated).toFixed(3)}`;
    $("kpi-pf-uncomp").textContent = k.pf_uncompensated.toFixed(3);
    const pfb = $("kpi-pf-badge");
    pfb.textContent = st.pf_target_pass ? "≥ 0.95 ✓" : "< 0.95 !";
    pfb.className = `mini-pill ${st.pf_target_pass ? "pass" : "warn"}`;
    $("kpi-pf-state").textContent = st.pf_target_pass ? "Near UPF" : "Lagging";
    $("kpi-pf-state").className = `delta ${st.pf_target_pass ? "good" : "bad"}`;

    $("kpi-vg-rms").textContent = k.v_grid_rms_avg.toFixed(1);
    $("kpi-vg-pu").textContent = `${k.v_grid_min_pu.toFixed(2)}–${k.v_grid_max_pu.toFixed(2)}`;
    $("kpi-vl-pu").textContent = `${k.v_load_min_pu.toFixed(2)}–${k.v_load_max_pu.toFixed(2)}`;
    const hasSag = k.v_grid_min_pu < 0.9;
    const hasSwell = k.v_grid_max_pu > 1.1;
    const sb = $("kpi-sag-badge");
    sb.textContent = hasSag && hasSwell ? "Sag + Swell" : hasSag ? "Sag Detected" : hasSwell ? "Swell Detected" : "Nominal";
    sb.className = `mini-pill ${(hasSag || hasSwell) ? "warn" : "pass"}`;

    $("kpi-vdc").textContent = k.v_dc_avg.toFixed(1);
    $("kpi-ppvg").textContent = `${k.p_pvg_avg_kw.toFixed(1)} kW`;
    $("kpi-pgrid").textContent = `${k.p_grid_avg_kw.toFixed(1)} kW`;

    // PME Donuts & Attribution
    const ec = pq.event_counts;
    renderDonut("chart-events-donut", "legend-events-donut", [
      { label: "Sags", value: ec.Sags || 0, color: "#0ea5e9" },
      { label: "Swells", value: ec.Swells || 0, color: "#f59e0b" },
      { label: "Harmonics", value: ec.Harmonics || 0, color: "#dc2626" },
      { label: "Unbalance", value: ec.Unbalance || 0, color: "#7c3aed" },
      { label: "DC Offset", value: ec["DC Offset"] || 0, color: "#ec4899" },
      { label: "Low PF", value: ec["Low PF"] || 0, color: "#ea580c" },
      { label: "Transients", value: ec.Transients || 0, color: "#10b981" },
      { label: "Interruptions", value: ec.Interruptions || 0, color: "#64748b" },
    ]);

    const im = pq.impact_matrix;
    const impSum = im.impact.external + im.impact.internal + im.impact.undetermined;
    const noImpSum = im.no_impact.external + im.no_impact.internal + im.no_impact.undetermined;
    renderDonut("chart-impact-donut", "impact-legend", [
      { label: "Impact (Unmitigated)", value: impSum, color: "#dc2626" },
      { label: "No Impact (Mitigated/Info)", value: noImpSum, color: "#059669" },
    ]);
    $("impact-big-num").textContent = String(impSum + noImpSum);
    $("impact-big-num").style.color = impSum > 0 ? css("--crit") : css("--good");

    renderAttributionChart(im);

    // Trend Charts
    drawScope("cv-trend-pf", tr.t_ms, [
      { label: "Uncomp. PF", data: tr.pf_uncomp, color: "#dc2626", dash: [5, 3], width: 1.6 },
      { label: "Grid PF", data: tr.pf_grid, color: "#2563eb", width: 2.2 },
    ], {
      yRange: [0.5, 1.04],
      hLines: [{ y: 0.95, color: "#059669", label: "Target 0.95" }],
      yUnit: "PF",
    });

    drawScope("cv-trend-thd", tr.t_ms, [
      { label: "V THD Before", data: tr.v_thd_before, color: "#dc2626", dash: [4, 3], width: 1.5 },
      { label: "V THD After", data: tr.v_thd_after, color: "#059669", width: 2.1 },
      { label: "I THD After", data: tr.i_thd_after, color: "#2563eb", width: 2.0 },
    ], {
      yRange: [0, Math.max(8, Math.max(...tr.v_thd_before, ...tr.i_thd_after) * 1.15)],
      hLines: [{ y: 5.0, color: "#dc2626", label: "IEEE-519 5%" }],
      yUnit: "%",
    });

    drawScope("cv-trend-unb", tr.t_ms, [
      { label: "Grid V(pu)", data: tr.vg_pu_avg, color: "#f59e0b", dash: [4, 3], width: 1.6 },
      { label: "Load V(pu)", data: tr.vl_pu_avg, color: "#059669", width: 2.1 },
    ], {
      yRange: [0.5, 1.45],
      hLines: [
        { y: 1.10, color: "#dc2626", label: "Swell 1.10" },
        { y: 0.90, color: "#d97706", label: "Sag 0.90" },
      ],
      yUnit: "pu",
    });

    // Overview Triple Voltage Comparison Waveform
    const fw = wf.fault_window_ms;
    const x0 = fw[1] > fw[0] ? Math.max(0, fw[0] - 40) : 60;
    const x1 = Math.min(wf.duration_ms, x0 + 160);
    drawScope("cv-overview-wave", wf.t_ms, [
      { label: "Normal Ref", data: wf.v_norm_r, color: "#94a3b8", dash: [4, 3], width: 1.2 },
      { label: "Distorted v_gr", data: wf.v_gr, color: "#dc2626", width: 1.4, alpha: 0.85 },
      { label: "Compensated v_lr", data: wf.v_lr, color: "#059669", width: 2.0 },
    ], {
      xMin: x0, xMax: x1, symmetric: true, yUnit: "V",
      shadeWindows: fw[1] > fw[0] ? [[fw[0], fw[1], "rgba(220,38,38,0.06)", "Disturbance"]] : [],
    });

    const scObj = (state.meta?.scenarios || []).find((s) => s.id === state.req.scenario);
    $("overview-scenario-code").textContent = scObj ? scObj.code : state.req.scenario;
    const avgIrr = tr.irradiance.reduce((a, b) => a + b, 0) / Math.max(1, tr.irradiance.length);
    renderPowerFlowDiagram(k, state.compEnabled, avgIrr);
  }

  function renderWaveforms() {
    const wf = state.sim.waveforms;
    const dur = wf.duration_ms;
    $("rng-zoom").max = String(Math.ceil(dur));
    const zoom = Math.min(state.zoomMs, dur);
    const maxOff = Math.max(0, dur - zoom);
    $("rng-offset").max = String(Math.ceil(maxOff));
    const offset = Math.min(state.offsetMs, maxOff);
    state.offsetMs = offset;
    $("rng-zoom").value = String(zoom);
    $("rng-offset").value = String(Math.round(offset));
    $("lbl-zoom").textContent = `${Math.round(zoom)} ms`;
    $("lbl-offset").textContent = `${Math.round(offset)} ms`;

    const showR = $("chk-ph-r").checked;
    const showY = $("chk-ph-y").checked;
    const showB = $("chk-ph-b").checked;
    const showNorm = $("chk-norm-ref").checked;

    const shades = [];
    if (wf.fault_window_ms[1] > wf.fault_window_ms[0]) {
      const lbl = state.req.scenario === "sag_swell" ? "Sag" : state.req.scenario === "irradiance" ? "0 W/m²" : "Fault";
      shades.push([wf.fault_window_ms[0], wf.fault_window_ms[1], "rgba(220,38,38,0.07)", lbl]);
    }
    if (wf.secondary_window_ms[1] > wf.secondary_window_ms[0]) {
      const lbl2 = state.req.scenario === "sag_swell" ? "Swell" : "400 W/m²";
      shades.push([wf.secondary_window_ms[0], wf.secondary_window_ms[1], "rgba(245,158,11,0.08)", lbl2]);
    }

    const common = { xMin: offset, xMax: offset + zoom, shadeWindows: shades, syncHover: true };

    drawScope("cv-sc-vg", wf.t_ms, [
      { label: "Norm R", data: wf.v_norm_r, color: "#94a3b8", dash: [4, 3], width: 1.1, visible: showNorm },
      { label: "v_gr", data: wf.v_gr, color: css("--ph-r"), width: 1.6, visible: showR },
      { label: "v_gy", data: wf.v_gy, color: css("--ph-y"), width: 1.3, visible: showY },
      { label: "v_gb", data: wf.v_gb, color: css("--ph-b"), width: 1.3, visible: showB },
    ], { ...common, symmetric: true, yUnit: "V" });

    drawScope("cv-sc-vc", wf.t_ms, [
      { label: "v_cr", data: wf.v_cr, color: css("--ph-r"), width: 1.6, visible: showR },
      { label: "v_cy", data: wf.v_cy, color: css("--ph-y"), width: 1.3, visible: showY },
      { label: "v_cb", data: wf.v_cb, color: css("--ph-b"), width: 1.3, visible: showB },
    ], { ...common, symmetric: true, yUnit: "V" });

    drawScope("cv-sc-vl", wf.t_ms, [
      { label: "Norm R", data: wf.v_norm_r, color: "#94a3b8", dash: [4, 3], width: 1.1, visible: showNorm },
      { label: "v_lr", data: wf.v_lr, color: css("--good"), width: 1.9, visible: showR },
      { label: "v_ly", data: wf.v_ly, color: css("--ph-y"), width: 1.2, visible: showY },
      { label: "v_lb", data: wf.v_lb, color: css("--ph-b"), width: 1.2, visible: showB },
    ], { ...common, symmetric: true, yUnit: "V" });

    drawScope("cv-sc-il", wf.t_ms, [
      { label: "i_lr", data: wf.i_lr, color: css("--ph-r"), width: 1.6, visible: showR },
      { label: "i_ly", data: wf.i_ly, color: css("--ph-y"), width: 1.2, visible: showY },
      { label: "i_lb", data: wf.i_lb, color: css("--ph-b"), width: 1.2, visible: showB },
    ], { ...common, symmetric: true, yUnit: "A" });

    drawScope("cv-sc-ig", wf.t_ms, [
      { label: "i_gr", data: wf.i_gr, color: css("--ph-r"), width: 1.8, visible: showR },
      { label: "i_gy", data: wf.i_gy, color: css("--ph-y"), width: 1.2, visible: showY },
      { label: "i_gb", data: wf.i_gb, color: css("--ph-b"), width: 1.2, visible: showB },
    ], { ...common, symmetric: true, yUnit: "A" });

    drawScope("cv-sc-vdc", wf.t_ms, [
      { label: "v_dc", data: wf.v_dc, color: css("--purple"), width: 2.0 },
    ], {
      ...common, yUnit: "V",
      yRange: [Math.min(715, Math.min(...wf.v_dc) - 3), Math.max(735, Math.max(...wf.v_dc) + 3)],
      hLines: [{ y: 725, color: "#64748b", label: "Ref 725 V" }],
    });

    drawScope("cv-sc-pow", wf.t_ms, [
      { label: "P_pvg", data: wf.p_pvg_kw, color: "#059669", width: 1.9 },
      { label: "P_load", data: wf.p_load_kw, color: "#6366f1", width: 1.7 },
      { label: "P_grid", data: wf.p_grid_kw, color: "#dc2626", width: 1.9 },
    ], { ...common, yUnit: "kW", hLines: [{ y: 0, color: "#94a3b8" }] });

    const k = state.sim.monitoring.kpis;
    $("meta-vg").textContent = `V_THD before: ${k.v_thd_before_pct}% · ${k.v_grid_min_pu}–${k.v_grid_max_pu} pu`;
    $("meta-vl").textContent = `V_THD after: ${k.v_thd_after_pct}% (${state.compEnabled ? state.req.filter_type : "BYPASS"})`;
    $("meta-vdc").textContent = `Range: ${k.v_dc_min}–${k.v_dc_max} V (Ref 725 V)`;
  }

  function renderFFT() {
    const pq = state.sim.monitoring;
    const f = pq.fft;
    const k = pq.kpis;
    const wf = state.sim.waveforms;

    $("fft-vb-thd").textContent = f.v_before.thd_pct.toFixed(2);
    $("fft-vb-f1").textContent = f.v_before.fundamental_peak.toFixed(1);
    $("fft-va-thd").textContent = f.v_after.thd_pct.toFixed(2);
    $("fft-va-f1").textContent = f.v_after.fundamental_peak.toFixed(1);
    $("fft-ib-thd").textContent = f.i_before.thd_pct.toFixed(2);
    $("fft-ib-f1").textContent = f.i_before.fundamental_peak.toFixed(1);
    $("fft-i-phase").textContent = k.i_fft_phase || "R";
    $("fft-ia-thd").textContent = f.i_after.thd_pct.toFixed(2);
    $("fft-ia-dc").textContent = f.i_after.dc_offset.toFixed(2);
    $("fft-win-lbl").textContent = `Window: ${f.window_ms[0]}–${f.window_ms[1]} ms`;

    const vp = $("fft-va-pill");
    vp.textContent = pq.operating_status.ieee519_voltage_pass ? "PASS ✓" : "FAIL >5%";
    vp.className = `mini-pill ${pq.operating_status.ieee519_voltage_pass ? "pass" : "crit"}`;
    const ip = $("fft-ia-pill");
    ip.textContent = pq.operating_status.ieee519_current_pass ? "PASS ✓" : "FAIL >5%";
    ip.className = `mini-pill ${pq.operating_status.ieee519_current_pass ? "pass" : "crit"}`;

    const vbH = f.v_before.harmonics.filter((h) => h.order >= 2);
    const vaH = f.v_after.harmonics.filter((h) => h.order >= 2);
    const ibH = f.i_before.harmonics.filter((h) => h.order >= 2);
    const iaH = f.i_after.harmonics.filter((h) => h.order >= 2);
    const orders = vbH.map((h) => h.order);

    drawGroupedBars("cv-fft-v", orders,
      { label: `Before (${f.v_before.thd_pct}%)`, data: vbH.map((h) => h.pct_fund), color: "#dc2626" },
      { label: `After (${f.v_after.thd_pct}%)`, data: vaH.map((h) => h.pct_fund), color: "#059669" },
      { limitY: 5.0, limitLabel: "IEEE-519 5%" }
    );
    drawGroupedBars("cv-fft-i", orders,
      { label: `Before (${f.i_before.thd_pct}%)`, data: ibH.map((h) => h.pct_fund), color: "#d97706" },
      { label: `After (${f.i_after.thd_pct}%)`, data: iaH.map((h) => h.pct_fund), color: "#2563eb" },
      { limitY: 5.0, limitLabel: "IEEE-519 5%" }
    );

    drawScope("cv-fft-wave", wf.t_ms, [
      { label: "Normal Ref", data: wf.v_norm_r, color: "#94a3b8", dash: [4, 3], width: 1.2 },
      { label: "Distorted v_gr", data: wf.v_gr, color: "#dc2626", width: 1.6 },
      { label: "Compensated v_lr", data: wf.v_lr, color: "#059669", width: 2.1 },
    ], { xMin: f.window_ms[0], xMax: f.window_ms[1], symmetric: true, yUnit: "V" });

    // Table
    const tbody = $("tbl-harmonics").querySelector("tbody");
    tbody.innerHTML = "";
    for (let i = 0; i < f.v_before.harmonics.length; i++) {
      const vb = f.v_before.harmonics[i];
      if (vb.order > 19 || (vb.order > 1 && vb.order % 2 === 0 && vb.order > 6)) continue;
      const va = f.v_after.harmonics[i];
      const ib = f.i_before.harmonics[i];
      const ia = f.i_after.harmonics[i];
      const vAtt = vb.order === 1 ? "Fund." : vb.pct_fund > 0.3 ? `-${((1 - va.pct_fund / vb.pct_fund) * 100).toFixed(0)}%` : "—";
      const iAtt = ib.order === 1 ? "Fund." : ib.pct_fund > 0.3 ? `-${((1 - ia.pct_fund / ib.pct_fund) * 100).toFixed(0)}%` : "—";
      const pass = vb.order === 1 || (va.pct_fund <= 5.0 && ia.pct_fund <= 5.0);
      const tr = document.createElement("tr");
      tr.innerHTML = `<td class="mono"><strong>${vb.order === 1 ? "1st (Fund)" : vb.order + "th"}</strong></td>
        <td class="mono">${vb.freq_hz}</td>
        <td class="mono">${vb.pct_fund.toFixed(2)}%</td>
        <td class="mono ${va.pct_fund <= 5 || vb.order === 1 ? "ok-txt" : "bad-txt"}">${va.pct_fund.toFixed(2)}%</td>
        <td class="mono">${vAtt}</td>
        <td class="mono">${ib.pct_fund.toFixed(2)}%</td>
        <td class="mono ${ia.pct_fund <= 5 || vb.order === 1 ? "ok-txt" : "bad-txt"}">${ia.pct_fund.toFixed(2)}%</td>
        <td class="mono">${iAtt}</td>
        <td><span class="mini-pill ${pass ? "pass" : "crit"}">${pass ? "PASS" : "LIMIT"}</span></td>`;
      tbody.appendChild(tr);
    }
  }

  function renderBode() {
    if (!state.bode) return;
    const b = state.bode;
    drawBodePanel("cv-bode-ip", b.w_rad_s, b.g_ip, b.omega_n);
    drawBodePanel("cv-bode-qp", b.w_rad_s, b.g_qp, b.omega_n);

    const stBody = $("tbl-stability").querySelector("tbody");
    stBody.innerHTML = "";
    for (const r of b.stability) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><strong>${r.controller}</strong></td>
        <td class="mono">${r.g_ip.gm}</td><td class="mono">${r.g_ip.pm}</td>
        <td><span class="mini-pill ${r.g_ip.hurwitz_stable ? "pass" : "crit"}">${r.g_ip.hurwitz_stable ? "Stable" : "Unstable"}</span></td>
        <td class="mono">${r.g_qp.gm}</td><td class="mono">${r.g_qp.pm}</td>
        <td><span class="mini-pill ${r.g_qp.hurwitz_stable ? "pass" : "crit"}">${r.g_qp.hurwitz_stable ? "Stable" : "Unstable"}</span></td>`;
      stBody.appendChild(tr);
    }

    const rjBody = $("tbl-bode-rej").querySelector("tbody");
    rjBody.innerHTML = "";
    const rt = b.rejection_table;
    for (let i = 0; i < rt.labels.length; i++) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><strong>${rt.labels[i]}</strong></td>
        <td class="mono">${rt.g_ip_db.SOGI[i]} dB</td>
        <td class="mono ok-txt">${rt.g_ip_db.MSOGI[i]} dB</td>
        <td class="mono ${rt.g_qp_db.SOGI[i] > 0 ? "bad-txt" : ""}">${rt.g_qp_db.SOGI[i]} dB</td>
        <td class="mono">${rt.g_qp_db.ESOGI[i]} dB</td>
        <td class="mono ok-txt">${rt.g_qp_db.MSOGI[i]} dB</td>`;
      rjBody.appendChild(tr);
    }

    renderArchitectureDiagram();
    if (state.compare) renderCompare();
    if (state.sensitivity) renderSensitivity();
  }

  function renderCompare() {
    if (!state.compare) return;
    $("cmp-scenario-tag").textContent = `Scenario: ${state.compare.scenario}`;
    const tb = $("tbl-compare").querySelector("tbody");
    tb.innerHTML = "";
    for (const r of state.compare.comparison) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><strong>${r.filter}</strong></td>
        <td class="mono ${r.v_thd_after_pct <= 5 ? "ok-txt" : "bad-txt"}">${r.v_thd_after_pct.toFixed(2)}%</td>
        <td class="mono ${r.i_thd_after_pct <= 5 ? "ok-txt" : "bad-txt"}">${r.i_thd_after_pct.toFixed(2)}%</td>
        <td class="mono">${r.pf_compensated.toFixed(3)}</td>
        <td class="mono ${r.dc_offset_residual_a < 1.0 ? "ok-txt" : "warn-txt"}">${r.dc_offset_residual_a.toFixed(2)}</td>
        <td class="mono">${r.convergence_ms.toFixed(1)}</td>
        <td><span class="mini-pill ${r.ieee519_pass ? "pass" : "crit"}">${r.ieee519_pass ? "PASS" : "FAIL"}</span></td>`;
      tb.appendChild(tr);
    }
    const ov = state.compare.iqr_overlay;
    drawScope("cv-compare-iqr", ov.t_ms, [
      { label: "Ref i_qr", data: ov.ref, color: "#64748b", dash: [4, 3], width: 1.4 },
      { label: "SOGI", data: ov.curves.SOGI, color: "#10b981", width: 1.5 },
      { label: "ESOGI", data: ov.curves.ESOGI, color: "#f59e0b", width: 1.5 },
      { label: "MSOGI", data: ov.curves.MSOGI, color: "#2563eb", width: 2.1 },
    ], { xMin: Math.max(0, ov.t_ms[0]), xMax: ov.t_ms[ov.t_ms.length - 1], yUnit: "A" });
  }

  function renderSensitivity() {
    if (!state.sensitivity) return;
    const tb = $("tbl-sensitivity").querySelector("tbody");
    tb.innerHTML = "";
    const comp = state.sensitivity.computed;
    const ref = state.sensitivity.paper_table8;
    for (let i = 0; i < comp.length; i++) {
      const c = comp[i], p = ref[i] || {};
      const opt = c.m === 1.414 && c.k === 0.707 && Math.abs(c.omega_n - 314) < 1;
      const tr = document.createElement("tr");
      if (opt) tr.style.background = css("--primary-soft");
      tr.innerHTML = `<td class="mono">${opt ? "<strong>" + c.m + "</strong>" : c.m}</td>
        <td class="mono">${c.k}</td><td class="mono">${c.omega_n}</td>
        <td class="mono ok-txt">${c.i_thd_after_pct.toFixed(2)}%</td>
        <td class="mono muted-txt">${p.thd_igr_pct ?? "—"}%</td>
        <td class="mono">${c.convergence_ms} ms</td>
        <td class="mono muted-txt">${p.convergence_ms ?? "—"} ms</td>`;
      tb.appendChild(tr);
    }
  }

  function renderAlerts() {
    const pq = state.sim.monitoring;
    const f = state.alertFilter;
    const filtered = pq.alerts.filter((a) => {
      if (f === "ALL") return true;
      if (f === "UNMIT") return !a.mitigated;
      if (f === "MIT") return a.mitigated;
      return a.severity === f;
    });

    const tb = $("tbl-alerts").querySelector("tbody");
    tb.innerHTML = "";
    if (filtered.length === 0) {
      tb.innerHTML = `<tr><td colspan="9" class="muted-txt" style="text-align:center;padding:18px;">No matching power quality warnings. System operating within selected filter criteria.</td></tr>`;
    } else {
      for (const a of filtered) {
        const cls = a.severity === "CRITICAL" ? "crit" : a.severity === "WARNING" ? "warn" : "info";
        const tr = document.createElement("tr");
        tr.innerHTML = `<td class="mono">${a.id}</td>
          <td><span class="mini-pill ${cls}">${a.severity}</span></td>
          <td><strong>${a.category}</strong></td>
          <td class="mono">${a.time_start_ms}–${a.time_end_ms}</td>
          <td>${a.source}</td>
          <td class="mono">${a.value}</td>
          <td class="mono">${a.threshold}</td>
          <td><span class="mini-pill ${a.mitigated ? "pass" : "crit"}">${a.status}</span></td>
          <td><div>${a.message}</div><small class="muted-txt">${a.recommendation}</small></td>`;
        tb.appendChild(tr);
      }
    }

    // Operating condition matrix (req #6)
    const k = pq.kpis;
    const st = pq.operating_status;
    const cards = [
      { title: "Voltage THD (IEEE-519)", status: st.ieee519_voltage_pass ? "pass" : "crit", lbl: st.ieee519_voltage_pass ? "NORMAL" : "ABNORMAL", desc: `Measured ${k.v_thd_after_pct}% (before ${k.v_thd_before_pct}%), limit 5.0%.` },
      { title: "Current THD (IEEE-519)", status: st.ieee519_current_pass ? "pass" : "crit", lbl: st.ieee519_current_pass ? "NORMAL" : "ABNORMAL", desc: `Measured ${k.i_thd_after_pct}% (before ${k.i_thd_before_pct}%), limit 5.0%.` },
      { title: "Sag / Swell Envelope", status: (k.v_load_min_pu >= 0.9 && k.v_load_max_pu <= 1.1) ? "pass" : "crit", lbl: (k.v_load_min_pu >= 0.9 && k.v_load_max_pu <= 1.1) ? "PROTECTED" : "FAULT", desc: `Grid: ${k.v_grid_min_pu}–${k.v_grid_max_pu} pu | Load: ${k.v_load_min_pu}–${k.v_load_max_pu} pu.` },
      { title: "Power Factor Target", status: st.pf_target_pass ? "pass" : "warn", lbl: st.pf_target_pass ? "OPTIMAL" : "POOR PF", desc: `Compensated ${k.pf_compensated.toFixed(3)} vs uncomp. ${k.pf_uncompensated.toFixed(3)} (target ≥ 0.95).` },
      { title: "Phase Balance", status: (k.v_unbalance_load_max_pct <= 2.0 && k.i_unbalance_grid_max_pct <= 8.0) ? "pass" : "warn", lbl: (k.v_unbalance_load_max_pct <= 2.0 && k.i_unbalance_grid_max_pct <= 8.0) ? "BALANCED" : "UNBALANCED", desc: `Load V_unb: ${k.v_unbalance_load_max_pct}% | Grid I_unb: ${k.i_unbalance_grid_max_pct}%.` },
      { title: "DC Bus Voltage Lock", status: (k.v_dc_min >= 705 && k.v_dc_max <= 745) ? "pass" : "warn", lbl: (k.v_dc_min >= 705 && k.v_dc_max <= 745) ? "STABLE" : "TRANSIENT", desc: `Range ${k.v_dc_min}–${k.v_dc_max} V around 725 V reference.` },
    ];
    $("condition-matrix").innerHTML = cards.map((c) => `
      <div class="cond-box ${c.status}">
        <div class="cond-top"><span>${c.title}</span><span class="mini-pill ${c.status}">${c.lbl}</span></div>
        <div class="cond-desc">${c.desc}</div>
      </div>`).join("");
  }

  function renderBenchmarksStatic() {
    if (!state.meta) return;
    const bm = state.meta.paper_benchmarks;
    const p = state.meta.system_parameters;

    $("method-notes-list").innerHTML = bm.method_notes.map((n) => `<li>${n}</li>`).join("");

    const t6 = $("tbl-paper6").querySelector("tbody");
    t6.innerHTML = bm.table6_thd_comparison.map((r) => `
      <tr><td>${r.scenario}</td><td>${r.metric}</td>
      <td class="mono">${r.sogi.toFixed(2)}%</td>
      <td class="mono">${r.esogi.toFixed(2)}%</td>
      <td class="mono ok-txt"><strong>${r.proposed.toFixed(2)}%</strong></td></tr>`).join("");

    const t5 = $("tbl-paper5").querySelector("tbody");
    t5.innerHTML = bm.table5_power_sharing.map((r) => `
      <tr><td class="mono">${r.time_s}</td><td class="mono">${r.irradiance_wm2}</td>
      <td class="mono">${r.p_load_kw}</td><td class="mono">${r.p_grid_kw}</td>
      <td class="mono ok-txt">${r.p_pvg_kw}</td></tr>`).join("");

    const tiles = [
      ["V_L-L (Grid)", `${p.v_ll_rms} V`], ["Frequency", `${p.freq_hz} Hz`],
      ["V_dc Ref", `${p.v_dc_ref} V`], ["C_dc", `${p.c_dc_uf} µF`],
      ["L_s / L_p", `${p.l_s_mh} / ${p.l_p_mh} mH`], ["R_s / R_p", `${p.r_s_ohm} / ${p.r_p_ohm} Ω`],
      ["C_s / C_p", `${p.c_s_uf} / ${p.c_p_uf} µF`], ["PV Rating", `${p.pv_nominal_kw} kW`],
      ["PV Array", `${p.pv_ns}s × ${p.pv_np}p`], ["Transformer", `${p.transformer_kva} kVA`],
      ["PI Gains (kp/ki)", `${p.kp_dc} / ${p.ki_dc}`], ["MSOGI (m / k)", `${p.m_damping} / ${p.k_notch}`],
    ];
    $("param-grid").innerHTML = tiles.map(([k, v]) => `<div class="param-tile"><span>${k}</span><strong>${v}</strong></div>`).join("");
  }

  function renderActiveTab() {
    if (!state.sim) return;
    updateHeaderAndBanner();
    if (state.activeTab === "overview") renderOverview();
    else if (state.activeTab === "waveforms") renderWaveforms();
    else if (state.activeTab === "fft") renderFFT();
    else if (state.activeTab === "bode") renderBode();
    else if (state.activeTab === "alerts") renderAlerts();
  }

  // ------------------------------------------------------------------
  // API Calls
  // ------------------------------------------------------------------
  async function runSimulation() {
    setLoading(true);
    try {
      state.req.compensation_enabled = state.compEnabled;
      const res = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.req),
      });
      state.sim = await res.json();
      const fw = state.sim.waveforms.fault_window_ms;
      const dur = state.sim.waveforms.duration_ms;
      if (!state.playing) {
        if (state.req.scenario === "sag_swell") { state.zoomMs = Math.min(280, dur); state.offsetMs = 80; }
        else if (state.req.scenario === "irradiance") { state.zoomMs = dur; state.offsetMs = 0; }
        else if (fw[1] > fw[0]) { state.zoomMs = 200; state.offsetMs = Math.max(0, fw[0] - 50); }
        else { state.zoomMs = 160; state.offsetMs = 60; }
      }
      renderActiveTab();
    } finally {
      setLoading(false);
    }
  }

  async function fetchBode() {
    const { m, k, omega_n } = state.req;
    const res = await fetch(`/api/bode?omega_n=${encodeURIComponent(omega_n)}&m=${encodeURIComponent(m)}&k=${encodeURIComponent(k)}`);
    state.bode = await res.json();
    if (state.activeTab === "bode") renderBode();
  }

  async function runCompareFilters() {
    setLoading(true);
    try {
      const res = await fetch("/api/compare-filters", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.req),
      });
      state.compare = await res.json();
      renderCompare();
    } finally {
      setLoading(false);
    }
  }

  async function runSensitivity() {
    setLoading(true);
    try {
      const res = await fetch("/api/sensitivity", { method: "POST" });
      state.sensitivity = await res.json();
      renderSensitivity();
    } finally {
      setLoading(false);
    }
  }

  async function downloadExport(fmt) {
    const res = await fetch(`/api/export/${fmt}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.req),
    });
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `pq_${state.req.scenario}_${state.req.filter_type}.${fmt}`;
    a.click();
    URL.revokeObjectURL(url);
  }

  // ------------------------------------------------------------------
  // Live Sweep Animation & Synchronized Hover
  // ------------------------------------------------------------------
  function togglePlay() {
    state.playing = !state.playing;
    $("btn-play").textContent = state.playing ? "❚❚ Pause" : "▶ Live Sweep";
    if (state.playing) {
      state.lastFrameTs = performance.now();
      const tick = (now) => {
        if (!state.playing || !state.sim) return;
        const dtS = (now - state.lastFrameTs) / 1000;
        state.lastFrameTs = now;
        const speed = parseFloat($("sel-speed").value) || 1;
        const dur = state.sim.waveforms.duration_ms;
        const zoom = Math.min(state.zoomMs, dur);
        const maxOff = Math.max(10, dur - zoom);
        state.offsetMs += dtS * 48 * speed;
        if (state.offsetMs > maxOff) state.offsetMs = 0;
        if (state.activeTab === "waveforms") renderWaveforms();
        state.rafId = requestAnimationFrame(tick);
      };
      state.rafId = requestAnimationFrame(tick);
    } else if (state.rafId) {
      cancelAnimationFrame(state.rafId);
    }
  }

  function setupScopeHover() {
    const ids = ["cv-sc-vg", "cv-sc-vc", "cv-sc-vl", "cv-sc-il", "cv-sc-ig", "cv-sc-vdc", "cv-sc-pow"];
    for (const id of ids) {
      const cv = $(id);
      if (!cv) continue;
      cv.addEventListener("mousemove", (e) => {
        const meta = cv._scopeMeta;
        if (!meta || !state.sim) return;
        const rect = cv.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const frac = (x - meta.pad.l) / meta.pw;
        if (frac < 0 || frac > 1) return;
        const tMs = meta.xMin + frac * (meta.xMax - meta.xMin);
        state.hoverTimeMs = tMs;
        const wf = state.sim.waveforms;
        let idx = 0;
        while (idx < wf.t_ms.length - 1 && wf.t_ms[idx] < tMs) idx++;
        $("scope-readout").innerHTML =
          `<span><strong>t = ${wf.t_ms[idx].toFixed(1)} ms</strong></span>` +
          `<span style="color:${css("--ph-r")}">v_gr ${wf.v_gr[idx].toFixed(1)}V</span>` +
          `<span style="color:${css("--good")}">v_lr ${wf.v_lr[idx].toFixed(1)}V</span>` +
          `<span>v_cr ${wf.v_cr[idx].toFixed(1)}V</span>` +
          `<span>i_lr ${wf.i_lr[idx].toFixed(1)}A</span>` +
          `<span style="color:${css("--primary")}">i_gr ${wf.i_gr[idx].toFixed(1)}A</span>` +
          `<span style="color:${css("--purple")}">v_dc ${wf.v_dc[idx].toFixed(1)}V</span>` +
          `<span>P_grid ${wf.p_grid_kw[idx].toFixed(1)}kW</span>`;
        if (state.activeTab === "waveforms") renderWaveforms();
      });
      cv.addEventListener("mouseleave", () => {
        state.hoverTimeMs = null;
        if (state.activeTab === "waveforms") renderWaveforms();
      });
    }
  }

  // ------------------------------------------------------------------
  // Navigation & Event Wiring
  // ------------------------------------------------------------------
  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".tab").forEach((b) => {
      const on = b.dataset.tab === tabName;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabName}`);
    });
    requestAnimationFrame(() => {
      renderActiveTab();
      if (tabName === "bode" && !state.compare) runCompareFilters();
    });
  }

  function wireControls() {
    document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
    document.querySelectorAll("[data-jump-tab]").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.jumpTab)));
    $("wb-view-alerts").addEventListener("click", () => switchTab("alerts"));

    $("btn-theme").addEventListener("click", () => {
      const root = document.documentElement;
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      $("svg-architecture").innerHTML = "";
      renderActiveTab();
    });

    $("btn-comp-toggle").addEventListener("click", () => {
      state.compEnabled = !state.compEnabled;
      runSimulation();
    });
    $("wb-mitigate-btn").addEventListener("click", () => {
      state.compEnabled = true;
      state.req.filter_type = "MSOGI";
      $("sel-filter").value = "MSOGI";
      runSimulation();
    });

    $("sel-scenario").addEventListener("change", (e) => {
      state.req.scenario = e.target.value;
      if (e.target.value === "dc_offset") { state.req.dc_offset_a = 5.0; $("sl-dcoff").value = "5"; $("val-dcoff").textContent = "5.0 A"; }
      else if (e.target.value !== "custom") { state.req.dc_offset_a = 0.0; $("sl-dcoff").value = "0"; $("val-dcoff").textContent = "0.0 A"; }
      runSimulation();
      if (state.activeTab === "bode") runCompareFilters();
    });

    $("sel-filter").addEventListener("change", (e) => {
      state.req.filter_type = e.target.value;
      runSimulation();
    });

    document.querySelectorAll(".demo-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const d = JSON.parse(btn.dataset.demo);
        state.req.scenario = d.scenario;
        state.req.filter_type = d.filter_type;
        state.compEnabled = d.compensation_enabled;
        state.req.dc_offset_a = d.scenario === "dc_offset" ? 5.0 : 0.0;
        $("sel-scenario").value = d.scenario;
        $("sel-filter").value = d.filter_type;
        runSimulation();
      });
    });

    $("btn-export-csv").addEventListener("click", () => downloadExport("csv"));
    $("btn-export-json").addEventListener("click", () => downloadExport("json"));
    $("btn-alert-csv").addEventListener("click", () => downloadExport("csv"));
    $("btn-alert-json").addEventListener("click", () => downloadExport("json"));

    $("btn-play").addEventListener("click", togglePlay);
    $("rng-zoom").addEventListener("input", (e) => { state.zoomMs = parseFloat(e.target.value); renderWaveforms(); });
    $("rng-offset").addEventListener("input", (e) => { state.offsetMs = parseFloat(e.target.value); renderWaveforms(); });
    ["chk-ph-r", "chk-ph-y", "chk-ph-b", "chk-norm-ref"].forEach((id) => $(id).addEventListener("change", renderWaveforms));
    $("chk-ripple").addEventListener("change", (e) => { state.req.include_switching_ripple = e.target.checked; runSimulation(); });

    // Custom disturbance sliders
    const bindS = (id, lblId, key, suffix, fmt = (v) => v) => {
      $(id).addEventListener("input", (e) => {
        const v = parseFloat(e.target.value);
        state.req[key] = v;
        $(lblId).textContent = `${fmt(v)}${suffix}`;
      });
    };
    bindS("sl-h3", "val-h3", "h3_pct", "%");
    bindS("sl-h5", "val-h5", "h5_pct", "%");
    bindS("sl-h7", "val-h7", "h7_pct", "%");
    bindS("sl-h11", "val-h11", "h11_pct", "%");
    bindS("sl-sag", "val-sag", "sag_depth_pct", "%");
    bindS("sl-swell", "val-swell", "swell_height_pct", "%");
    bindS("sl-irr", "val-irr", "irradiance_wm2", " W/m²");
    bindS("sl-dcoff", "val-dcoff", "dc_offset_a", " A", (v) => v.toFixed(1));
    bindS("sl-phi", "val-phi", "load_pf_lag_deg", "°");
    $("chk-unbal").addEventListener("change", (e) => { state.req.unbalanced_load = e.target.checked; });
    $("btn-apply-custom").addEventListener("click", () => {
      state.req.scenario = "custom";
      $("sel-scenario").value = "custom";
      runSimulation();
    });

    // Bode sliders (debounced live updates)
    let bodeTimer = null;
    const onBode = () => {
      state.req.m = parseFloat($("sl-m").value);
      state.req.k = parseFloat($("sl-k").value);
      state.req.omega_n = parseFloat($("sl-wn").value);
      $("val-m").textContent = state.req.m.toFixed(3);
      $("val-k").textContent = state.req.k.toFixed(3);
      $("val-wn").textContent = state.req.omega_n.toFixed(2);
      clearTimeout(bodeTimer);
      bodeTimer = setTimeout(() => { fetchBode(); runSimulation(); }, 150);
    };
    ["sl-m", "sl-k", "sl-wn"].forEach((id) => $(id).addEventListener("input", onBode));
    $("btn-reset-bode").addEventListener("click", () => {
      $("sl-m").value = "1.414"; $("sl-k").value = "0.707"; $("sl-wn").value = "314.16";
      onBode();
    });
    $("btn-run-compare").addEventListener("click", runCompareFilters);
    $("btn-run-sens").addEventListener("click", runSensitivity);

    // Alert filter chips
    document.querySelectorAll("#alert-filters .filter-chip").forEach((c) => {
      c.addEventListener("click", () => {
        document.querySelectorAll("#alert-filters .filter-chip").forEach((x) => x.classList.remove("active"));
        c.classList.add("active");
        state.alertFilter = c.dataset.sev;
        renderAlerts();
      });
    });

    setupScopeHover();
    window.addEventListener("resize", () => renderActiveTab());
  }

  async function init() {
    wireControls();
    const res = await fetch("/api/meta");
    state.meta = await res.json();
    const sel = $("sel-scenario");
    sel.innerHTML = state.meta.scenarios
      .map((s) => `<option value="${s.id}">${s.code} · ${s.title}</option>`)
      .join("");
    sel.value = state.req.scenario;
    renderBenchmarksStatic();
    await Promise.all([runSimulation(), fetchBode()]);
    // Pre-fetch sensitivity table lazily in background
    fetch("/api/sensitivity", { method: "POST" }).then((r) => r.json()).then((d) => {
      state.sensitivity = d;
      if (state.activeTab === "bode") renderSensitivity();
    }).catch(() => {});
  }

  document.addEventListener("DOMContentLoaded", init);
})();
