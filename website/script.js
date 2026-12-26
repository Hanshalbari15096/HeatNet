// HeatNet — interactive thermal field renderer & page interactions
'use strict';

const REDUCED_MOTION = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/* ------------------------------------------------------------------ */
/* Thermal field model (illustrative surrogate response)               */
/* ------------------------------------------------------------------ */
const DOMAIN_L = 160; // mm
const DOMAIN_H = 60;  // mm
const BASE_T = 4;     // base-plate thickness, mm
const T_IN = 298;     // inlet temperature, K

const DEFAULT_PARAMS = {
    finHeight: 15, finThickness: 2, finSpacing: 6,
    nFins: 6, inletVel: 2.5, heatFlux: 10000
};

function deltaFor(p) {
    const velCool = 1 / (1 + (p.inletVel - 0.5) * 0.20);
    return (14 + (p.heatFlux / 20000) * 58) * velCool;
}

function finLayout(p) {
    const total = p.nFins * p.finThickness + (p.nFins - 1) * p.finSpacing;
    const startX = Math.max(8, (DOMAIN_L - total) / 2);
    const rects = [];
    for (let i = 0; i < p.nFins; i++) {
        rects.push({ x: startX + i * (p.finThickness + p.finSpacing), top: BASE_T + p.finHeight });
    }
    return { rects, total, startX };
}

function solidInfo(x, y, p, layout) {
    if (y <= BASE_T) return { solid: true, inBase: true, frac: y / BASE_T };
    for (const r of layout.rects) {
        if (x >= r.x && x <= r.x + p.finThickness && y <= r.top) {
            return { solid: true, inBase: false, frac: (y - BASE_T) / p.finHeight };
        }
    }
    return { solid: false };
}

function tempAt(x, y, p, delta, layout) {
    const u = x / DOMAIN_L;
    const cx = layout.startX + layout.total * 0.42;
    const cy = BASE_T + p.finHeight * 0.35;
    const sd = 17;
    const hot = delta * 0.26 * Math.exp(-((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (2 * sd * sd));
    const s = solidInfo(x, y, p, layout);

    if (s.solid && s.inBase) return T_IN + delta * (0.88 + 0.22 * u) - y * 1.1 + hot * 0.7;
    if (s.solid) return T_IN + delta * (1.04 - 0.48 * s.frac) + hot;
    const excess = delta * (0.16 + 0.52 * u) * Math.exp(-Math.max(0, y - 6) / 70)
        + delta * 0.20 * Math.exp(-Math.max(0, y - BASE_T) / 10);
    const channelBoost = y < BASE_T + p.finHeight
        ? delta * 0.08 * (1 - Math.max(0, y - BASE_T) / p.finHeight) : 0;
    return T_IN + excess + channelBoost + hot * 0.55;
}

const COLORMAP = [
    [0.00, [27, 73, 101]],
    [0.35, [78, 140, 168]],
    [0.55, [217, 164, 65]],
    [0.80, [217, 72, 15]],
    [1.00, [163, 22, 33]]
];

function colorAt(t) {
    const clamped = Math.min(1, Math.max(0, t));
    for (let i = 1; i < COLORMAP.length; i++) {
        if (clamped <= COLORMAP[i][0]) {
            const [t1, c1] = COLORMAP[i - 1];
            const [t2, c2] = COLORMAP[i];
            const f = (clamped - t1) / (t2 - t1);
            return [
                Math.round(c1[0] + (c2[0] - c1[0]) * f),
                Math.round(c1[1] + (c2[1] - c1[1]) * f),
                Math.round(c1[2] + (c2[2] - c1[2]) * f)
            ];
        }
    }
    return COLORMAP[COLORMAP.length - 1][1];
}

/* ------------------------------------------------------------------ */
/* Scene: cached interpolated field + live streamline particles        */
/* ------------------------------------------------------------------ */
class ThermalScene {
    constructor(canvas, getParams, opts) {
        this.canvas = canvas;
        this.ctx = canvas.getContext('2d');
        this.getParams = getParams;
        this.axes = opts.axes;
        this.margins = opts.margins;
        this.fieldCache = null;
        this.cacheKey = '';
        this.particles = [];
        const lanes = [9, 15, 21, 27, 34, 42, 51];
        for (let i = 0; i < 30; i++) {
            this.particles.push({
                x: Math.random() * DOMAIN_L,
                y: lanes[i % lanes.length] + (Math.random() * 2 - 1),
                j: 0.7 + Math.random() * 0.6
            });
        }
        this.fit();
    }

    fit() {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const rect = this.canvas.getBoundingClientRect();
        if (rect.width < 10 || rect.height < 10) return;
        this.cssW = rect.width;
        this.cssH = rect.height;
        this.canvas.width = Math.round(rect.width * dpr);
        this.canvas.height = Math.round(rect.height * dpr);
        this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        this.fieldCache = null;
    }

    plotRect() {
        const m = this.margins;
        return { x: m.l, y: m.t, w: this.cssW - m.l - m.r, h: this.cssH - m.t - m.b };
    }

    mx(xmm, plot) { return plot.x + (xmm / DOMAIN_L) * plot.w; }
    my(ymm, plot) { return plot.y + plot.h - (ymm / DOMAIN_H) * plot.h; }

    renderField() {
        const p = this.getParams();
        const plot = this.plotRect();
        const key = [p.finHeight, p.finThickness, p.finSpacing, p.nFins, p.inletVel, p.heatFlux,
            Math.round(plot.w), Math.round(plot.h)].join('|');
        if (this.fieldCache && key === this.cacheKey) return;
        this.cacheKey = key;

        const delta = deltaFor(p);
        const layout = finLayout(p);
        const tLo = T_IN - 1;
        const tHi = T_IN + delta * 1.32;
        const cell = 3;
        const cols = Math.max(2, Math.ceil(plot.w / cell));
        const rows = Math.max(2, Math.ceil(plot.h / cell));
        const off = document.createElement('canvas');
        off.width = cols; off.height = rows;
        const octx = off.getContext('2d');
        const img = octx.createImageData(cols, rows);

        for (let r = 0; r < rows; r++) {
            const ymm = DOMAIN_H - ((r + 0.5) / rows) * DOMAIN_H;
            for (let c = 0; c < cols; c++) {
                const xmm = ((c + 0.5) / cols) * DOMAIN_L;
                const t = tempAt(xmm, ymm, p, delta, layout);
                const [cr, cg, cb] = colorAt((t - tLo) / (tHi - tLo));
                const o = (r * cols + c) * 4;
                img.data[o] = cr; img.data[o + 1] = cg; img.data[o + 2] = cb; img.data[o + 3] = 255;
            }
        }
        octx.putImageData(img, 0, 0);
        this.fieldCache = off;
        this.delta = delta;
        this.layout = layout;
        this.tHi = tHi;
    }

    drawFinOutlines(plot, p) {
        const ctx = this.ctx;
        ctx.save();
        ctx.strokeStyle = 'rgba(8, 12, 16, 0.55)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.rect(this.mx(0, plot), this.my(BASE_T, plot), plot.w, this.my(0, plot) - this.my(BASE_T, plot));
        for (const r of this.layout.rects) {
            ctx.rect(this.mx(r.x, plot), this.my(r.top, plot),
                (p.finThickness / DOMAIN_L) * plot.w,
                this.my(BASE_T, plot) - this.my(r.top, plot));
        }
        ctx.stroke();
        ctx.restore();
    }

    drawAxes(plot) {
        const ctx = this.ctx;
        ctx.save();
        ctx.font = '10px "JetBrains Mono", monospace';
        ctx.fillStyle = '#A9B8C6';
        ctx.strokeStyle = 'rgba(226, 232, 240, 0.32)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(plot.x, plot.y + plot.h);
        ctx.lineTo(plot.x + plot.w, plot.y + plot.h);
        ctx.moveTo(plot.x, plot.y);
        ctx.lineTo(plot.x, plot.y + plot.h);
        ctx.stroke();

        ctx.textAlign = 'center'; ctx.textBaseline = 'top';
        for (const xmm of [0, 40, 80, 120, 160]) {
            const x = this.mx(xmm, plot);
            ctx.beginPath(); ctx.moveTo(x, plot.y + plot.h); ctx.lineTo(x, plot.y + plot.h + 4); ctx.stroke();
            ctx.fillText(String(xmm), x, plot.y + plot.h + 7);
        }
        ctx.textAlign = 'right'; ctx.textBaseline = 'top';
        ctx.fillText('x · mm', plot.x + plot.w, plot.y + plot.h + 20);

        ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
        for (const ymm of [0, 20, 40, 60]) {
            const y = this.my(ymm, plot);
            ctx.beginPath(); ctx.moveTo(plot.x - 4, y); ctx.lineTo(plot.x, y); ctx.stroke();
            ctx.fillText(String(ymm), plot.x - 8, y);
        }
        ctx.save();
        ctx.translate(11, plot.y + plot.h / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.textAlign = 'center';
        ctx.fillText('y · mm', 0, 0);
        ctx.restore();
        ctx.restore();
    }

    drawParticles(dt, p) {
        const plot = this.plotRect();
        const ctx = this.ctx;
        const speed = (5 + p.inletVel * 9);
        ctx.save();
        ctx.strokeStyle = 'rgba(240, 246, 252, 0.55)';
        ctx.lineWidth = 1.1;
        ctx.lineCap = 'round';
        for (const pt of this.particles) {
            pt.x += speed * pt.j * dt;
            if (pt.x > DOMAIN_L + 4) { pt.x = -4; pt.y = 9 + Math.random() * 42; }
            if (solidInfo(pt.x, pt.y, p, this.layout).solid) continue;
            const x1 = this.mx(Math.max(0, pt.x - 3), plot);
            const y1 = this.my(pt.y, plot);
            const x2 = this.mx(Math.min(DOMAIN_L, pt.x), plot);
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y1);
            ctx.stroke();
            // arrowhead
            ctx.beginPath();
            ctx.moveTo(x2, y1);
            ctx.lineTo(x2 - 3.4, y1 - 1.8);
            ctx.moveTo(x2, y1);
            ctx.lineTo(x2 - 3.4, y1 + 1.8);
            ctx.stroke();
        }
        ctx.restore();
    }

    draw(time, dt) {
        if (!this.cssW) return;
        const ctx = this.ctx;
        const p = this.getParams();
        const plot = this.plotRect();
        this.renderField();

        ctx.clearRect(0, 0, this.cssW, this.cssH);
        ctx.fillStyle = '#0B1117';
        ctx.fillRect(0, 0, this.cssW, this.cssH);

        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(this.fieldCache, plot.x, plot.y, plot.w, plot.h);
        ctx.restore();

        // subtle pulsing hot-spot glow (live gradient feel)
        const cxMm = this.layout.startX + this.layout.total * 0.42;
        const cyMm = BASE_T + p.finHeight * 0.35;
        const gx = this.mx(cxMm, plot);
        const gy = this.my(cyMm, plot);
        const pulse = 0.10 + 0.05 * Math.sin(time * 1.6);
        const grad = ctx.createRadialGradient(gx, gy, 0, gx, gy, plot.w * 0.30);
        grad.addColorStop(0, `rgba(217, 72, 15, ${pulse.toFixed(3)})`);
        grad.addColorStop(1, 'rgba(217, 72, 15, 0)');
        ctx.fillStyle = grad;
        ctx.fillRect(plot.x, plot.y, plot.w, plot.h);

        this.drawFinOutlines(plot, p);
        if (this.axes) this.drawAxes(plot);
        this.drawParticles(dt, p);
    }

    invalidate() { this.cacheKey = '__invalid__'; }
}

/* ------------------------------------------------------------------ */
/* Scenes                                                              */
/* ------------------------------------------------------------------ */
const heroParams = { finHeight: 19, finThickness: 2.5, finSpacing: 7, nFins: 6, inletVel: 2.2, heatFlux: 12000 };
const demoParams = { ...DEFAULT_PARAMS };

let heroScene = null;
let demoScene = null;

function initScenes() {
    heroScene = new ThermalScene(document.getElementById('thermalCanvas'), () => heroParams, {
        axes: false, margins: { l: 10, t: 10, r: 10, b: 10 }
    });
    demoScene = new ThermalScene(document.getElementById('demoCanvas'), () => demoParams, {
        axes: true, margins: { l: 46, t: 12, r: 68, b: 36 }
    });
    if (REDUCED_MOTION) {
        heroScene.draw(0, 0);
        demoScene.draw(0, 0);
    } else {
        let last = performance.now();
        const loop = (now) => {
            const dt = Math.min(0.05, (now - last) / 1000);
            last = now;
            heroScene.draw(now / 1000, dt);
            demoScene.draw(now / 1000, dt);
            requestAnimationFrame(loop);
        };
        requestAnimationFrame(loop);
    }
}

let resizeTimer = null;
window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
        if (heroScene) { heroScene.fit(); heroScene.draw(0, 0); }
        if (demoScene) { demoScene.fit(); demoScene.draw(0, 0); }
    }, 120);
});

/* ------------------------------------------------------------------ */
/* Demo controls & metrics                                             */
/* ------------------------------------------------------------------ */
const fmtInt = (n) => Math.round(n).toLocaleString('en-US');

function sliderFill(input) {
    const min = parseFloat(input.min);
    const max = parseFloat(input.max);
    const pct = ((parseFloat(input.value) - min) / (max - min)) * 100;
    input.style.setProperty('--p', pct.toFixed(1) + '%');
}

function updateMetrics() {
    const d = deltaFor(demoParams);
    const tMax = T_IN + d * 1.30;
    const heatRemoval = (2.2 + demoParams.inletVel * 1.35 + demoParams.nFins * 0.35)
        * (0.55 + demoParams.heatFlux / 20000);
    const inference = 2.4 + demoParams.nFins * 0.18 + demoParams.finHeight * 0.02 + demoParams.finThickness * 0.05;

    document.getElementById('tMax').textContent = tMax.toFixed(1) + ' K';
    document.getElementById('heatRemoval').textContent = heatRemoval.toFixed(2) + ' W';
    document.getElementById('inferenceTime').textContent = inference.toFixed(1) + ' ms';

    const top = Math.ceil((T_IN + d * 1.32) / 5) * 5;
    document.getElementById('cbTop').textContent = String(top);
    document.getElementById('cbMid').textContent = String(Math.round(((T_IN + top) / 2) / 5) * 5);
    document.getElementById('vpCase').innerHTML =
        'q″ = ' + fmtInt(demoParams.heatFlux) + ' W/m<sup>2</sup> · U = ' + demoParams.inletVel.toString().replace('.0', '') + ' m/s';
}

function setupControls() {
    const controls = [
        { id: 'finHeight', key: 'finHeight', label: 'finHeightVal', format: (v) => v + ' mm' },
        { id: 'finThickness', key: 'finThickness', label: 'finThicknessVal', format: (v) => parseFloat(v).toString() + ' mm' },
        { id: 'finSpacing', key: 'finSpacing', label: 'finSpacingVal', format: (v) => v + ' mm' },
        { id: 'nFins', key: 'nFins', label: 'nFinsVal', format: (v) => String(parseInt(v, 10)) },
        { id: 'inletVel', key: 'inletVel', label: 'inletVelVal', format: (v) => parseFloat(v).toString() + ' m/s' },
        { id: 'heatFlux', key: 'heatFlux', label: 'heatFluxVal', format: (v) => fmtInt(v) + ' W/m<sup>2</sup>' }
    ];
    for (const c of controls) {
        const input = document.getElementById(c.id);
        const label = document.getElementById(c.label);
        sliderFill(input);
        input.addEventListener('input', () => {
            const val = parseFloat(input.value);
            demoParams[c.key] = val;
            label.innerHTML = c.format(val);
            sliderFill(input);
            if (demoScene) demoScene.invalidate();
            updateMetrics();
            if (REDUCED_MOTION && demoScene) demoScene.draw(0, 0);
        });
    }
    updateMetrics();
}

/* ------------------------------------------------------------------ */
/* Loss-term inspector                                                 */
/* ------------------------------------------------------------------ */
const LOSS_TERMS = {
    data: {
        title: 'λ<sub>1</sub> · Data',
        eq: '‖T̂ − T‖₂ / ‖T‖₂ + MSE(T̂, T) / ΔT²',
        role: 'Supervised fit on the Kelvin-reconstructed field. The network predicts the train-standardised temperature, which is converted back to physical units before any term is evaluated — every residual stays dimensionally honest.'
    },
    physics: {
        title: 'λ<sub>2</sub> · Physics',
        eq: 'solid: ∇·(k∇T̂) = 0 &nbsp;·&nbsp; fluid: ρc<sub>p</sub> u·∇T̂ − ∇·(k∇T̂) = 0',
        role: 'Steady conduction in the aluminium solid; advection–diffusion in the air. Gradients and divergences come from graph least-squares operators on same-region edges, scaled per region. Ramps in after a 10-epoch warmup.'
    },
    boundary: {
        title: 'λ<sub>3</sub> · Boundary',
        eq: 'inlet: T̂ = T<sub>in</sub> &nbsp;·&nbsp; heated base: k<sub>s</sub> ∂T̂/∂y + q″ = 0',
        role: 'Dirichlet temperature at the inlet and the imposed heat-flux (Neumann) condition at the heated base, each normalised by its physical scale so the residual is O(1).'
    },
    interface: {
        title: 'λ<sub>4</sub> · Interface',
        eq: 'jump: (T̂<sub>i</sub> − T̂<sub>j</sub>) / ΔT = 0 &nbsp;·&nbsp; flux: k<sub>i</sub>∇T̂<sub>i</sub>·n̂ − k<sub>j</sub>∇T̂<sub>j</sub>·n̂ = 0',
        role: 'Temperature continuity and heat-flux continuity across the conformal fluid–solid interface edges (is_interface) — the coupling that makes the problem conjugate rather than two separate solves.'
    },
    peak: {
        title: 'λ<sub>5</sub> · Peak',
        eq: 'Huber<sub>δ=2 K</sub>(max T̂, max T) + mean Huber over top-10 hottest cells',
        role: 'Hot-spot fidelity: a Huber penalty (δ = 2 K) on the predicted vs. true peak temperature, plus the ten hottest ground-truth cells. Weighted λ₅ = 0.5 — the term design decisions actually hinge on.'
    }
};

function setupLossPills() {
    const pills = document.querySelectorAll('.loss-pill');
    const titleEl = document.getElementById('lossTitle');
    const eqEl = document.getElementById('lossEq');
    const roleEl = document.getElementById('lossRole');
    if (!titleEl) return;

    function activate(key) {
        const term = LOSS_TERMS[key];
        if (!term) return;
        pills.forEach((pill) => {
            const active = pill.dataset.loss === key;
            pill.classList.toggle('is-active', active);
            pill.setAttribute('aria-pressed', String(active));
        });
        titleEl.innerHTML = term.title;
        eqEl.innerHTML = term.eq;
        roleEl.textContent = term.role;
    }

    pills.forEach((pill) => {
        pill.addEventListener('click', () => activate(pill.dataset.loss));
        pill.addEventListener('mouseenter', () => activate(pill.dataset.loss));
        pill.addEventListener('focus', () => activate(pill.dataset.loss));
    });
}

/* ------------------------------------------------------------------ */
/* Copy button                                                         */
/* ------------------------------------------------------------------ */
function setupCopyButton() {
    const btn = document.getElementById('copyBtn');
    if (!btn) return;
    const code = 'from datasets import load_dataset\n\nds = load_dataset("Hanshal15096/heatnet-cht-2d")\nprint(ds)';
    const labelCopy = btn.querySelector('.copy-label');
    const labelCopied = btn.querySelector('.copied-label');
    let timer = null;

    async function copyText(text) {
        if (navigator.clipboard && navigator.clipboard.writeText) {
            try { await navigator.clipboard.writeText(text); return; } catch (e) { /* fall through */ }
        }
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand('copy'); } catch (e) { /* nothing else to do */ }
        document.body.removeChild(ta);
    }

    btn.addEventListener('click', async () => {
        await copyText(code);
        btn.classList.add('is-copied');
        labelCopy.hidden = true;
        labelCopied.hidden = false;
        clearTimeout(timer);
        timer = setTimeout(() => {
            btn.classList.remove('is-copied');
            labelCopy.hidden = false;
            labelCopied.hidden = true;
        }, 1800);
    });
}

/* ------------------------------------------------------------------ */
/* Navigation                                                          */
/* ------------------------------------------------------------------ */
function setupNav() {
    const toggle = document.getElementById('navToggle');
    const links = document.getElementById('navLinks');
    if (toggle && links) {
        toggle.addEventListener('click', () => {
            const open = links.classList.toggle('open');
            toggle.setAttribute('aria-expanded', String(open));
        });
        links.querySelectorAll('a').forEach((a) => {
            a.addEventListener('click', () => {
                links.classList.remove('open');
                toggle.setAttribute('aria-expanded', 'false');
            });
        });
    }

    const sections = ['overview', 'demo', 'architecture', 'results', 'pipeline', 'dataset']
        .map((id) => document.getElementById(id))
        .filter(Boolean);
    const navById = {};
    document.querySelectorAll('[data-nav]').forEach((a) => { navById[a.dataset.nav] = a; });

    const observer = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
            if (entry.isIntersecting) {
                Object.values(navById).forEach((a) => a.classList.remove('is-active'));
                const link = navById[entry.target.id];
                if (link) link.classList.add('is-active');
            }
        });
    }, { rootMargin: '-38% 0px -55% 0px' });
    sections.forEach((s) => observer.observe(s));
}

/* ------------------------------------------------------------------ */
document.addEventListener('DOMContentLoaded', () => {
    initScenes();
    setupControls();
    setupLossPills();
    setupCopyButton();
    setupNav();
});
