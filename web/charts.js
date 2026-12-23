/**
 * Zero-Dependency Apple-Minimalist Scientific SVG Chart Library for EvoMatter.
 *
 * Renders crisp high-DPI vector charts:
 *   - S5000 Time-Machine Speedup Trajectory (1x -> 141.49x)
 *   - Multi-Bar ABBA Evolution Ladder (v0 -> v1 -> v2 -> v3)
 *   - Multi-Series Line Chart (MSD(t), Partial RDF g(r), Training Curve) with live cursor
 *   - Arrhenius ln(D) vs 1000/T Plot with 95% CI error bars & fitted E_a line
 */

const NS = 'http://www.w3.org/2000/svg';

function el(tag, attrs = {}, text = null) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    n.setAttribute(k, String(v));
  }
  if (text !== null) n.textContent = String(text);
  return n;
}

export function renderLineChart(container, opts) {
  container.innerHTML = '';
  const w = opts.width || 560;
  const h = opts.height || 240;
  const pad = { l: 54, r: 20, t: 18, b: 36 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const series = opts.series || [];
  const allX = [];
  const allY = [];
  for (const s of series) {
    for (const p of s.points || []) {
      if (Number.isFinite(p.x) && Number.isFinite(p.y)) {
        allX.push(p.x);
        allY.push(p.y);
      }
    }
  }
  if (!allX.length) {
    container.innerHTML = '<div class="muted" style="padding:24px;text-align:center">No data series available yet.</div>';
    return;
  }

  const xMin = opts.xMin ?? Math.min(...allX);
  const xMax = opts.xMax ?? Math.max(...allX);
  const yMin = opts.yMin ?? Math.min(0, ...allY);
  const yMaxRaw = opts.yMax ?? Math.max(...allY);
  const yMax = yMaxRaw === yMin ? yMin + 1 : yMaxRaw * 1.08;

  const sx = (x) => pad.l + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * pw;
  const sy = (y) => pad.t + ph - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * ph;

  const svg = el('svg', { viewBox: `0 0 ${w} ${h}`, style: 'width:100%;height:auto;display:block;' });

  // Horizontal grid lines & Y ticks
  const nTicks = 4;
  for (let i = 0; i <= nTicks; i++) {
    const val = yMin + (i / nTicks) * (yMax - yMin);
    const y = sy(val);
    svg.appendChild(el('line', {
      x1: pad.l, y1: y, x2: w - pad.r, y2: y,
      stroke: 'rgba(0,0,0,0.07)', 'stroke-width': 1,
    }));
    const lbl = Math.abs(val) >= 100 ? val.toFixed(0) : (Math.abs(val) >= 1 ? val.toFixed(1) : val.toFixed(2));
    svg.appendChild(el('text', {
      x: pad.l - 8, y: y + 4, 'text-anchor': 'end',
      fill: '#86868b', 'font-size': 10.5, 'font-family': 'SF Mono, Consolas, monospace',
    }, lbl));
  }

  // X ticks
  for (let i = 0; i <= 4; i++) {
    const val = xMin + (i / 4) * (xMax - xMin);
    const x = sx(val);
    svg.appendChild(el('text', {
      x, y: h - 14, 'text-anchor': 'middle',
      fill: '#86868b', 'font-size': 10.5, 'font-family': 'SF Mono, Consolas, monospace',
    }, Math.abs(val) >= 10 ? val.toFixed(1) : val.toFixed(2)));
  }

  // Axis labels
  if (opts.xLabel) {
    svg.appendChild(el('text', {
      x: pad.l + pw / 2, y: h - 2, 'text-anchor': 'middle',
      fill: '#6e6e73', 'font-size': 11, 'font-weight': 600,
    }, opts.xLabel));
  }
  if (opts.yLabel) {
    svg.appendChild(el('text', {
      x: 14, y: pad.t + ph / 2, 'text-anchor': 'middle',
      transform: `rotate(-90 14 ${pad.t + ph / 2})`,
      fill: '#6e6e73', 'font-size': 11, 'font-weight': 600,
    }, opts.yLabel));
  }

  // Series paths + dots
  for (const s of series) {
    const pts = (s.points || []).filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
    if (!pts.length) continue;
    const d = pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.x).toFixed(2)},${sy(p.y).toFixed(2)}`).join(' ');
    if (s.area) {
      const areaD = `${d} L${sx(pts[pts.length - 1].x).toFixed(2)},${sy(yMin).toFixed(2)} L${sx(pts[0].x).toFixed(2)},${sy(yMin).toFixed(2)} Z`;
      svg.appendChild(el('path', { d: areaD, fill: s.color, opacity: 0.1 }));
    }
    svg.appendChild(el('path', {
      d, fill: 'none', stroke: s.color,
      'stroke-width': s.width || 2.4,
      'stroke-dasharray': s.dashed ? '5,4' : 'none',
      'stroke-linecap': 'round', 'stroke-linejoin': 'round',
    }));
    if (s.showDots) {
      for (const p of pts) {
        const c = el('circle', {
          cx: sx(p.x), cy: sy(p.y), r: p.highlight ? 5.5 : 3.8,
          fill: p.highlight ? '#1d1d1f' : s.color,
          stroke: '#fff', 'stroke-width': 1.6,
        });
        if (p.label) {
          const title = el('title', {}, p.label);
          c.appendChild(title);
        }
        svg.appendChild(c);
      }
    }
  }

  // Optional vertical synchronized playback cursor
  if (Number.isFinite(opts.cursorX)) {
    const cx = sx(opts.cursorX);
    svg.appendChild(el('line', {
      x1: cx, y1: pad.t, x2: cx, y2: pad.t + ph,
      stroke: '#0071e3', 'stroke-width': 1.5, 'stroke-dasharray': '3,3',
    }));
  }

  container.appendChild(svg);

  // Clean inline legend
  if (series.length > 1) {
    const leg = document.createElement('div');
    leg.style.cssText = 'display:flex;flex-wrap:wrap;gap:14px;margin-top:6px;font-size:12px;color:#6e6e73;';
    for (const s of series) {
      const item = document.createElement('span');
      item.innerHTML = `<span style="display:inline-block;width:10px;height:3px;border-radius:2px;background:${s.color};vertical-align:middle;margin-right:6px;"></span>${s.name}`;
      leg.appendChild(item);
    }
    container.appendChild(leg);
  }
}

export function renderBarChart(container, items, opts = {}) {
  container.innerHTML = '';
  if (!items || !items.length) {
    container.innerHTML = '<div class="muted" style="padding:20px;text-align:center">No benchmark bars available yet.</div>';
    return;
  }
  const maxVal = Math.max(...items.map((x) => x.value), 1e-6);
  const wrap = document.createElement('div');
  wrap.style.cssText = 'display:flex;flex-direction:column;gap:12px;';

  for (const it of items) {
    const pct = Math.max(3, Math.min(100, (it.value / maxVal) * 100));
    const row = document.createElement('div');
    row.innerHTML = `
      <div class="row-between" style="margin-bottom:5px;font-size:12.5px;">
        <span style="font-weight:600;color:#1d1d1f;">${it.label}</span>
        <span class="mono" style="font-weight:600;color:${it.color || '#0071e3'};">${it.display || it.value.toFixed(2) + (opts.unit || 'x')}</span>
      </div>
      <div style="height:10px;border-radius:999px;background:rgba(0,0,0,0.06);overflow:hidden;">
        <div style="height:100%;width:${pct.toFixed(1)}%;border-radius:999px;background:${it.color || '#0071e3'};transition:width 0.4s ease;"></div>
      </div>
      ${it.sub ? `<div class="muted" style="font-size:11.5px;margin-top:3px;">${it.sub}</div>` : ''}
    `;
    wrap.appendChild(row);
  }
  container.appendChild(wrap);
}
