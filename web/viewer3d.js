/**
 * Zero-Dependency High-DPI 3D Interactive Molecular Trajectory Renderer.
 *
 * Works 100% offline (no CDN Three.js required) at 60 FPS for 256-416 atom periodic cells,
 * with interactive drag-to-orbit, scroll-to-zoom, Phong-shaded atoms, unit-cell wireframe,
 * and mobile-ion displacement trails (highlighting Li+ superionic hopping vs winter lock-in).
 */

const ATOM_STYLE = {
  Li: { r: 0.72, color: '#7c3aed', hi: '#c4b5fd', trail: '#7c3aed' },
  Na: { r: 0.86, color: '#9333ea', hi: '#e9d5ff', trail: '#9333ea' },
  P:  { r: 0.92, color: '#ea580c', hi: '#fed7aa', trail: '#ea580c' },
  Si: { r: 0.94, color: '#d97706', hi: '#fde68a', trail: '#d97706' },
  S:  { r: 0.88, color: '#ca8a04', hi: '#fef08a', trail: '#ca8a04' },
  O:  { r: 0.68, color: '#dc2626', hi: '#fecaca', trail: '#dc2626' },
  H:  { r: 0.44, color: '#94a3b8', hi: '#f8fafc', trail: '#38bdf8' },
  Cl: { r: 0.90, color: '#0d9488', hi: '#99f6e4', trail: '#0d9488' },
  Br: { r: 0.96, color: '#b45309', hi: '#fde68a', trail: '#b45309' },
  I:  { r: 1.04, color: '#6d28d9', hi: '#ddd6fe', trail: '#6d28d9' },
  Ge: { r: 1.00, color: '#0284c7', hi: '#bae6fd', trail: '#0284c7' },
  Zr: { r: 1.06, color: '#0891b2', hi: '#a5f3fc', trail: '#0891b2' },
  Ti: { r: 1.02, color: '#0ea5e9', hi: '#bae6fd', trail: '#0ea5e9' },
  Y:  { r: 1.12, color: '#e11d48', hi: '#fecdd3', trail: '#e11d48' },
  La: { r: 1.16, color: '#059669', hi: '#a7f3d0', trail: '#059669' },
  Ta: { r: 1.08, color: '#4f46e5', hi: '#c7d2fe', trail: '#4f46e5' },
  Al: { r: 0.88, color: '#64748b', hi: '#cbd5e1', trail: '#64748b' },
  In: { r: 1.08, color: '#a855f7', hi: '#e9d5ff', trail: '#a855f7' },
  Sc: { r: 1.04, color: '#14b8a6', hi: '#99f6e4', trail: '#14b8a6' },
  Co: { r: 0.98, color: '#2563eb', hi: '#bfdbfe', trail: '#2563eb' },
  Ag: { r: 1.08, color: '#64748b', hi: '#e2e8f0', trail: '#0071e3' },
  Pd: { r: 1.04, color: '#2563eb', hi: '#bfdbfe', trail: '#2563eb' },
};

export class MolecularViewer3D {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.yaw = opts.yaw ?? 0.55;
    this.pitch = opts.pitch ?? 0.36;
    this.zoom = opts.zoom ?? 1.0;
    this.autoRotate = Boolean(opts.autoRotate);
    this.showTrails = opts.showTrails ?? true;
    this.dimFramework = opts.dimFramework ?? true;

    this.traj = null;
    this.frameIdx = 0;
    this._dragging = false;
    this._lastX = 0;
    this._lastY = 0;
    this._raf = null;

    this._bindEvents();
    this._resize();
    window.addEventListener('resize', () => this._resize());
    if (this.autoRotate) this._startLoop();
  }

  _bindEvents() {
    this.canvas.style.cursor = 'grab';
    this.canvas.addEventListener('pointerdown', (e) => {
      this._dragging = true;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      this.canvas.style.cursor = 'grabbing';
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener('pointermove', (e) => {
      if (!this._dragging) return;
      const dx = e.clientX - this._lastX;
      const dy = e.clientY - this._lastY;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      this.yaw += dx * 0.008;
      this.pitch = Math.max(-1.35, Math.min(1.35, this.pitch + dy * 0.008));
      this.render();
    });
    const endDrag = () => {
      this._dragging = false;
      this.canvas.style.cursor = 'grab';
    };
    this.canvas.addEventListener('pointerup', endDrag);
    this.canvas.addEventListener('pointercancel', endDrag);
    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.zoom = Math.max(0.55, Math.min(2.2, this.zoom * (e.deltaY > 0 ? 0.93 : 1.08)));
      this.render();
    }, { passive: false });
  }

  _resize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(200, Math.floor(rect.width));
    const h = Math.max(200, Math.floor(rect.height));
    if (this.canvas.width !== w * dpr || this.canvas.height !== h * dpr) {
      this.canvas.width = w * dpr;
      this.canvas.height = h * dpr;
    }
    this.w = w;
    this.h = h;
    this.dpr = dpr;
    this.render();
  }

  setTrajectory(traj) {
    this.traj = traj;
    this.frameIdx = 0;
    if (traj && traj.box) {
      const a = traj.box[0];
      const b = traj.box[1];
      const c = traj.box[2];
      this.center = [
        0.5 * (a[0] + b[0] + c[0]),
        0.5 * (a[1] + b[1] + c[1]),
        0.5 * (a[2] + b[2] + c[2]),
      ];
      this.boxDiag = Math.hypot(a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]);
    }
    this._resize();
    this.render();
  }

  setFrame(idx) {
    if (!this.traj || !this.traj.frames.length) return;
    this.frameIdx = Math.max(0, Math.min(this.traj.frames.length - 1, idx));
    this.render();
  }

  _startLoop() {
    const step = () => {
      if (this.autoRotate && !this._dragging) {
        this.yaw += 0.0045;
        this.render();
      }
      this._raf = requestAnimationFrame(step);
    };
    this._raf = requestAnimationFrame(step);
  }

  _project(pt) {
    const cx = pt[0] - this.center[0];
    const cy = pt[1] - this.center[1];
    const cz = pt[2] - this.center[2];

    const cyaw = Math.cos(this.yaw);
    const syaw = Math.sin(this.yaw);
    const x1 = cx * cyaw - cz * syaw;
    const z1 = cx * syaw + cz * cyaw;

    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const y2 = cy * cp - z1 * sp;
    const z2 = cy * sp + z1 * cp;

    const camDist = this.boxDiag * 1.48 / this.zoom;
    const fov = Math.min(this.w, this.h) * 1.15;
    const denom = Math.max(2.0, camDist + z2);
    const scale = fov / denom;
    return {
      x: this.w * 0.5 + x1 * scale,
      y: this.h * 0.5 - y2 * scale,
      z: z2,
      scale,
    };
  }

  render() {
    const ctx = this.ctx;
    if (!ctx) return;
    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.clearRect(0, 0, this.w, this.h);

    if (!this.traj || !this.traj.frames || !this.traj.frames.length) {
      ctx.fillStyle = '#86868b';
      ctx.font = '500 13px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Loading 3D atomic trajectory...', this.w / 2, this.h / 2);
      ctx.restore();
      return;
    }

    // 1. Unit cell wireframe
    const [va, vb, vc] = this.traj.box;
    const corners = [
      [0, 0, 0], va, vb, vc,
      [va[0] + vb[0], va[1] + vb[1], va[2] + vb[2]],
      [va[0] + vc[0], va[1] + vc[1], va[2] + vc[2]],
      [vb[0] + vc[0], vb[1] + vc[1], vb[2] + vc[2]],
      [va[0] + vb[0] + vc[0], va[1] + vb[1] + vc[1], va[2] + vb[2] + vc[2]],
    ].map((p) => this._project(p));
    const edges = [
      [0, 1], [0, 2], [0, 3],
      [1, 4], [1, 5], [2, 4], [2, 6],
      [3, 5], [3, 6], [4, 7], [5, 7], [6, 7],
    ];
    ctx.strokeStyle = 'rgba(29, 29, 31, 0.16)';
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    for (const [i, j] of edges) {
      ctx.moveTo(corners[i].x, corners[i].y);
      ctx.lineTo(corners[j].x, corners[j].y);
    }
    ctx.stroke();

    const frame = this.traj.frames[this.frameIdx];
    const syms = this.traj.symbols;
    const hiSp = this.traj.highlight_species || 'Li';

    // 2. Highlighted mobile-ion hopping trails (last 10 frames, skipping periodic wrap jumps)
    if (this.showTrails && this.frameIdx > 0) {
      const tStart = Math.max(0, this.frameIdx - 12);
      ctx.lineWidth = 1.6;
      for (let a = 0; a < syms.length; a++) {
        if (syms[a] !== hiSp) continue;
        const dNow = frame.disp ? frame.disp[a] : 0;
        if (dNow < 0.85) continue; // Only highlight actively hopping / mobile ions!
        ctx.strokeStyle = dNow > 2.5 ? 'rgba(0, 113, 227, 0.52)' : 'rgba(124, 58, 237, 0.34)';
        ctx.beginPath();
        let prev = null;
        for (let f = tStart; f <= this.frameIdx; f++) {
          const p3 = this.traj.frames[f].pos[a];
          if (prev) {
            const jump = Math.hypot(p3[0] - prev[0], p3[1] - prev[1], p3[2] - prev[2]);
            if (jump > 4.0) {
              prev = p3;
              continue; // Skip PBC wrap boundary line
            }
          }
          const proj = this._project(p3);
          if (!prev) ctx.moveTo(proj.x, proj.y);
          else ctx.lineTo(proj.x, proj.y);
          prev = p3;
        }
        ctx.stroke();
      }
    }

    // 3. Depth-sorted Phong-shaded atomic spheres
    const atoms = [];
    for (let i = 0; i < syms.length; i++) {
      const proj = this._project(frame.pos[i]);
      atoms.push({
        i,
        sym: syms[i],
        disp: frame.disp ? frame.disp[i] : 0,
        ...proj,
      });
    }
    atoms.sort((a, b) => b.z - a.z);

    for (const at of atoms) {
      const st = ATOM_STYLE[at.sym] || { r: 0.8, color: '#6b7280', hi: '#e5e7eb' };
      const isHi = at.sym === hiSp;
      const rad = Math.max(2.6, st.r * at.scale * 0.42);
      let baseCol = st.color;
      let hiCol = st.hi;
      if (isHi && at.disp > 2.2) {
        // Mobile hopping ion turns vivid cobalt-cyan!
        baseCol = '#0071e3';
        hiCol = '#bae6fd';
      } else if (isHi && at.disp > 1.2) {
        baseCol = '#6d28d9';
        hiCol = '#ddd6fe';
      }

      ctx.globalAlpha = (!isHi && this.dimFramework && (hiSp === 'Li' || hiSp === 'Na')) ? 0.42 : 0.94;
      const grad = ctx.createRadialGradient(
        at.x - rad * 0.32, at.y - rad * 0.32, rad * 0.1,
        at.x, at.y, rad
      );
      grad.addColorStop(0, hiCol);
      grad.addColorStop(0.65, baseCol);
      grad.addColorStop(1, '#1d1d1f');

      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(at.x, at.y, rad, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.globalAlpha = 1.0;
    ctx.restore();
  }
}
