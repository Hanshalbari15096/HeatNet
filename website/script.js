// HeatNet — Interactive Thermal Visualization

// Hero thermal canvas animation
const heroCanvas = document.getElementById('thermalCanvas');
const heroCtx = heroCanvas.getContext('2d');

function resizeCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * window.devicePixelRatio;
    canvas.height = rect.height * window.devicePixelRatio;
    canvas.getContext('2d').scale(window.devicePixelRatio, window.devicePixelRatio);
}

function initHeroCanvas() {
    resizeCanvas(heroCanvas);
    const width = heroCanvas.getBoundingClientRect().width;
    const height = heroCanvas.getBoundingClientRect().height;
    
    let time = 0;
    
    function animate() {
        heroCtx.clearRect(0, 0, width, height);
        
        // Create thermal gradient effect
        const gradient = heroCtx.createRadialGradient(
            width / 2, height / 2, 0,
            width / 2, height / 2, Math.max(width, height) / 2
        );
        
        const hue = 20 + Math.sin(time * 0.01) * 10;
        gradient.addColorStop(0, `hsla(${hue}, 100%, 60%, 0.8)`);
        gradient.addColorStop(0.5, `hsla(${hue + 20}, 100%, 50%, 0.4)`);
        gradient.addColorStop(1, 'rgba(13, 27, 42, 0)');
        
        heroCtx.fillStyle = gradient;
        heroCtx.fillRect(0, 0, width, height);
        
        // Draw heat particles
        for (let i = 0; i < 50; i++) {
            const x = (Math.sin(time * 0.02 + i) * 0.5 + 0.5) * width;
            const y = (Math.cos(time * 0.015 + i * 0.5) * 0.5 + 0.5) * height;
            const size = 2 + Math.sin(time * 0.03 + i) * 1;
            
            heroCtx.beginPath();
            heroCtx.arc(x, y, size, 0, Math.PI * 2);
            heroCtx.fillStyle = `hsla(${20 + Math.sin(time * 0.02 + i) * 20}, 100%, 60%, 0.6)`;
            heroCtx.fill();
        }
        
        time++;
        requestAnimationFrame(animate);
    }
    
    animate();
}

// Demo thermal field visualization
const demoCanvas = document.getElementById('demoCanvas');
const demoCtx = demoCanvas.getContext('2d');

const params = {
    finHeight: 15,
    finThickness: 2,
    finSpacing: 6,
    nFins: 6,
    inletVel: 2.5,
    heatFlux: 10000
};

function initDemoCanvas() {
    resizeCanvas(demoCanvas);
    drawThermalField();
}

function drawThermalField() {
    const width = demoCanvas.getBoundingClientRect().width;
    const height = demoCanvas.getBoundingClientRect().height;
    
    demoCtx.clearRect(0, 0, width, height);
    
    // Background
    demoCtx.fillStyle = '#0A0F1A';
    demoCtx.fillRect(0, 0, width, height);
    
    // Draw base plate (heated)
    const baseHeight = 20;
    const baseY = height - baseHeight - 20;
    
    // Heat flux affects base temperature
    const heatIntensity = params.heatFlux / 20000;
    const baseGradient = demoCtx.createLinearGradient(0, baseY, 0, height - 20);
    baseGradient.addColorStop(0, `rgba(239, 68, 68, ${0.5 + heatIntensity * 0.5})`);
    baseGradient.addColorStop(1, `rgba(249, 115, 22, ${0.3 + heatIntensity * 0.3})`);
    
    demoCtx.fillStyle = baseGradient;
    demoCtx.fillRect(20, baseY, width - 40, baseHeight);
    
    // Draw fins
    const finWidth = params.finThickness * 3;
    const finHeightPx = params.finHeight * 8;
    const spacing = params.finSpacing * 8;
    const totalWidth = params.nFins * finWidth + (params.nFins - 1) * spacing;
    const startX = (width - totalWidth) / 2;
    
    for (let i = 0; i < params.nFins; i++) {
        const x = startX + i * (finWidth + spacing);
        const y = baseY - finHeightPx;
        
        // Fin temperature gradient (hot at base, cooler at tip)
        const finGradient = demoCtx.createLinearGradient(0, baseY, 0, y);
        const velFactor = 1 - (params.inletVel - 0.5) / 4.5 * 0.5; // Higher velocity = cooler
        
        finGradient.addColorStop(0, `rgba(239, 68, 68, ${0.8 * velFactor})`);
        finGradient.addColorStop(0.5, `rgba(249, 115, 22, ${0.6 * velFactor})`);
        finGradient.addColorStop(1, `rgba(59, 130, 246, ${0.4 * velFactor})`);
        
        demoCtx.fillStyle = finGradient;
        demoCtx.fillRect(x, y, finWidth, finHeightPx);
        
        // Fin outline
        demoCtx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
        demoCtx.strokeRect(x, y, finWidth, finHeightPx);
    }
    
    // Draw flow arrows
    demoCtx.strokeStyle = 'rgba(59, 130, 246, 0.6)';
    demoCtx.lineWidth = 2;
    const arrowCount = Math.floor(params.inletVel * 2);
    
    for (let i = 0; i < arrowCount; i++) {
        const y = 40 + (i * (height - 100)) / arrowCount;
        const arrowLength = 30 + params.inletVel * 10;
        
        demoCtx.beginPath();
        demoCtx.moveTo(30, y);
        demoCtx.lineTo(30 + arrowLength, y);
        demoCtx.lineTo(30 + arrowLength - 8, y - 4);
        demoCtx.moveTo(30 + arrowLength, y);
        demoCtx.lineTo(30 + arrowLength - 8, y + 4);
        demoCtx.stroke();
    }
    
    // Hot spot indicator
    const hotSpotX = startX + totalWidth / 2;
    const hotSpotY = baseY - finHeightPx / 2;
    const pulse = Math.sin(Date.now() * 0.005) * 0.3 + 0.7;
    
    demoCtx.beginPath();
    demoCtx.arc(hotSpotX, hotSpotY, 15 * pulse, 0, Math.PI * 2);
    demoCtx.fillStyle = `rgba(239, 68, 68, ${0.3 * pulse})`;
    demoCtx.fill();
    
    demoCtx.beginPath();
    demoCtx.arc(hotSpotX, hotSpotY, 5, 0, Math.PI * 2);
    demoCtx.fillStyle = '#EF4444';
    demoCtx.fill();
    
    // Update metrics
    updateMetrics();
}

function updateMetrics() {
    // Simplified physics model for demo
    const baseTemp = 298 + (params.heatFlux / 1000) * 2;
    const finEffect = params.finHeight * 0.5;
    const velEffect = (5 - params.inletVel) * 3;
    const spacingEffect = (10 - params.finSpacing) * 1.5;
    
    const tMax = baseTemp + finEffect + velEffect + spacingEffect;
    const heatRemoval = (params.inletVel * 2 + params.finHeight * 0.1) * (1 + heatIntensity());
    const inferenceTime = 2 + Math.random() * 2;
    
    document.getElementById('tMax').textContent = tMax.toFixed(1) + ' K';
    document.getElementById('heatRemoval').textContent = heatRemoval.toFixed(2) + ' W';
    document.getElementById('inferenceTime').textContent = inferenceTime.toFixed(1) + ' ms';
}

function heatIntensity() {
    return params.heatFlux / 20000;
}

// Control handlers
function setupControls() {
    const controls = [
        { id: 'finHeight', key: 'finHeight', label: 'finHeightVal', unit: 'mm' },
        { id: 'finThickness', key: 'finThickness', label: 'finThicknessVal', unit: 'mm' },
        { id: 'finSpacing', key: 'finSpacing', label: 'finSpacingVal', unit: 'mm' },
        { id: 'nFins', key: 'nFins', label: 'nFinsVal', unit: '' },
        { id: 'inletVel', key: 'inletVel', label: 'inletVelVal', unit: 'm/s' },
        { id: 'heatFlux', key: 'heatFlux', label: 'heatFluxVal', unit: 'W/m²' }
    ];
    
    controls.forEach(ctrl => {
        const input = document.getElementById(ctrl.id);
        const label = document.getElementById(ctrl.label);
        
        input.addEventListener('input', (e) => {
            params[ctrl.key] = parseFloat(e.target.value);
            label.textContent = e.target.value + ' ' + ctrl.unit;
            drawThermalField();
        });
    });
}

// Initialize
window.addEventListener('load', () => {
    initHeroCanvas();
    initDemoCanvas();
    setupControls();
    
    // Animate demo canvas
    setInterval(drawThermalField, 100);
    
    // Handle resize
    window.addEventListener('resize', () => {
        resizeCanvas(heroCanvas);
        resizeCanvas(demoCanvas);
        drawThermalField();
    });
});

// Smooth scroll for navigation
document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function (e) {
        e.preventDefault();
        const target = document.querySelector(this.getAttribute('href'));
        if (target) {
            target.scrollIntoView({
                behavior: 'smooth',
                block: 'start'
            });
        }
    });
});

// ---------------------------------------------------------------------------
// Phase 8 dashboard (static mirror of src/app/dashboard.py)
// Explorer/Screening compute a seeded LHS pool in-browser with the demo
// surrogate; Benchmark/QA show config targets & gates (Streamlit fills those
// tabs from artifacts/reports/* when the pipeline has run).
// ---------------------------------------------------------------------------
(function initPhase8Dashboard() {
    const DIMS = [
        { key: 'finHeight', min: 5, max: 30, dec: 1 },
        { key: 'finThickness', min: 1, max: 4, dec: 2 },
        { key: 'finSpacing', min: 2, max: 10, dec: 1 },
        { key: 'nFins', min: 3, max: 10, dec: 0, int: true },
        { key: 'inletVel', min: 0.5, max: 5, dec: 2 },
        { key: 'heatFlux', min: 1000, max: 20000, dec: 0 },
        { key: 'inletTemp', min: 298, max: 313, dec: 1 }
    ];
    const TOP_K = 5;
    let pool = [];
    let paretoIdx = new Set();
    let topIndices = [];

    function mulberry32(seed) {
        return function () {
            seed |= 0; seed = seed + 0x6D2B79F5 | 0;
            let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
            t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
            return ((t ^ t >>> 14) >>> 0) / 4294967296;
        };
    }

    // Demo surrogate: identical to updateMetrics() at the demo defaults
    // (extra terms are centred on the defaults so they vanish there).
    function predict(p) {
        const tMax = 298
            + (p.heatFlux / 1000) * 2
            + p.finHeight * 0.5
            + (5 - p.inletVel) * 3
            + (10 - p.finSpacing) * 1.5
            + (p.inletTemp - 298) * 0.8
            - (p.finThickness - 2) * 1.0
            - (p.nFins - 6) * 0.6;
        const heat = Math.max(0.1,
            (p.inletVel * 2 + p.finHeight * 0.1)
            * (1 + p.heatFlux / 20000)
            * (1 + (p.nFins - 6) * 0.03 + (p.finThickness - 2) * 0.04));
        return { tMaxK: tMax, heatW: heat };
    }

    function sampleLHS(n, seed) {
        const rng = mulberry32(seed);
        const strata = DIMS.map(() => {
            const idx = Array.from({ length: n }, (_, i) => i);
            for (let i = n - 1; i > 0; i--) {
                const j = Math.floor(rng() * (i + 1));
                [idx[i], idx[j]] = [idx[j], idx[i]];
            }
            return idx;
        });
        const rows = [];
        for (let i = 0; i < n; i++) {
            const row = {};
            DIMS.forEach((d, dim) => {
                const u = (strata[dim][i] + rng()) / n;
                let v = d.min + u * (d.max - d.min);
                if (d.int) v = Math.min(d.max, Math.max(d.min, Math.round(v)));
                row[d.key] = v;
            });
            rows.push(row);
        }
        return rows;
    }

    // Weight-free Pareto fronts on (max heat removal, min peak T) —
    // same non-dominated sorting as scripts/screen_designs.py.
    function paretoFronts(objectives) {
        const remaining = new Set(objectives.map((_, i) => i));
        const fronts = [];
        while (remaining.size) {
            const front = [];
            for (const i of remaining) {
                const [hi, ti] = objectives[i];
                let dominated = false;
                for (const j of remaining) {
                    if (j === i) continue;
                    const [hj, tj] = objectives[j];
                    if (hj >= hi && tj <= ti && (hj > hi || tj < ti)) { dominated = true; break; }
                }
                if (!dominated) front.push(i);
            }
            if (!front.length) break;
            fronts.push(front.sort((a, b) => a - b));
            front.forEach(i => remaining.delete(i));
        }
        return fronts;
    }

    function buildPool(n, seed) {
        pool = sampleLHS(n, seed).map((p, i) => ({
            caseId: 'cand-' + String(i + 1).padStart(3, '0'),
            ...p,
            ...predict(p)
        }));
        const objectives = pool.map(c => [c.heatW, c.tMaxK]);
        const fronts = paretoFronts(objectives);
        paretoIdx = new Set(fronts.length ? fronts[0] : []);
        topIndices = [];
        for (const front of fronts) {
            const sorted = [...front].sort((a, b) => objectives[a][1] - objectives[b][1]);
            topIndices.push(...sorted);
            if (topIndices.length >= TOP_K) break;
        }
        topIndices = topIndices.slice(0, TOP_K);
    }

    function setupCanvas(canvas) {
        const rect = canvas.getBoundingClientRect();
        if (!rect.width || !rect.height) return null;
        const dpr = window.devicePixelRatio || 1;
        canvas.width = Math.round(rect.width * dpr);
        canvas.height = Math.round(rect.height * dpr);
        const ctx = canvas.getContext('2d');
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        return { ctx, w: rect.width, h: rect.height };
    }

    function velColor(t) {
        const r = Math.round(59 + (249 - 59) * t);
        const g = Math.round(130 + (115 - 130) * t);
        const b = Math.round(246 + (22 - 246) * t);
        return `rgba(${r},${g},${b},0.78)`;
    }

    function drawScatter() {
        const canvas = document.getElementById('dashScatter');
        if (!canvas || !pool.length) return;
        const s = setupCanvas(canvas);
        if (!s) return;
        const { ctx, w, h } = s;
        const pad = { l: 58, r: 18, t: 30, b: 44 };
        const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
        ctx.fillStyle = '#0A0F1A';
        ctx.fillRect(0, 0, w, h);

        const xs = pool.map(c => c.heatW), ys = pool.map(c => c.tMaxK);
        let xMin = Math.min(...xs), xMax = Math.max(...xs);
        let yMin = Math.min(...ys), yMax = Math.max(...ys);
        const xPad = (xMax - xMin) * 0.06 || 1, yPad = (yMax - yMin) * 0.06 || 1;
        xMin -= xPad; xMax += xPad; yMin -= yPad; yMax += yPad;
        const X = v => pad.l + (v - xMin) / (xMax - xMin) * iw;
        const Y = v => pad.t + (yMax - v) / (yMax - yMin) * ih;

        ctx.font = '11px Inter, sans-serif';
        ctx.strokeStyle = 'rgba(255,255,255,0.09)';
        ctx.fillStyle = 'rgba(255,255,255,0.65)';
        ctx.lineWidth = 1;
        for (let g = 0; g <= 4; g++) {
            const xv = xMin + (xMax - xMin) * g / 4;
            const yv = yMin + (yMax - yMin) * g / 4;
            ctx.beginPath(); ctx.moveTo(X(xv), pad.t); ctx.lineTo(X(xv), pad.t + ih); ctx.stroke();
            ctx.beginPath(); ctx.moveTo(pad.l, Y(yv)); ctx.lineTo(pad.l + iw, Y(yv)); ctx.stroke();
            ctx.textAlign = 'center';
            ctx.fillText(xv.toFixed(1), X(xv), pad.t + ih + 16);
            ctx.textAlign = 'right';
            ctx.fillText(yv.toFixed(0), pad.l - 8, Y(yv) + 4);
        }
        ctx.textAlign = 'center';
        ctx.fillStyle = 'rgba(255,255,255,0.85)';
        ctx.fillText('Heat removal [W]', pad.l + iw / 2, h - 6);
        ctx.save();
        ctx.translate(14, pad.t + ih / 2); ctx.rotate(-Math.PI / 2);
        ctx.fillText('Predicted Tmax [K]', 0, 0);
        ctx.restore();

        pool.forEach((c, idx) => {
            const t = (c.inletVel - 0.5) / 4.5;
            ctx.beginPath();
            ctx.arc(X(c.heatW), Y(c.tMaxK), 2.4, 0, Math.PI * 2);
            ctx.fillStyle = velColor(t);
            ctx.fill();
        });
        paretoIdx.forEach(idx => {
            const c = pool[idx];
            ctx.beginPath();
            ctx.arc(X(c.heatW), Y(c.tMaxK), 4.2, 0, Math.PI * 2);
            ctx.fillStyle = '#F97316';
            ctx.fill();
            ctx.strokeStyle = 'rgba(255,255,255,0.9)';
            ctx.lineWidth = 1.4;
            ctx.stroke();
        });
        topIndices.forEach(idx => {
            const c = pool[idx];
            ctx.beginPath();
            ctx.arc(X(c.heatW), Y(c.tMaxK), 8, 0, Math.PI * 2);
            ctx.strokeStyle = '#22C55E';
            ctx.lineWidth = 2;
            ctx.stroke();
        });

        ctx.textAlign = 'left';
        ctx.fillStyle = '#F97316';
        ctx.fillText('● Pareto front', pad.l + 6, pad.t + 4);
        ctx.fillStyle = '#22C55E';
        ctx.fillText('◎ Top-5 selected', pad.l + 96, pad.t + 4);
        ctx.fillStyle = 'rgba(255,255,255,0.65)';
        ctx.fillText('colour = inlet velocity', pad.l + 196, pad.t + 4);
    }

    function drawBench() {
        const canvas = document.getElementById('benchChart');
        if (!canvas) return;
        const s = setupCanvas(canvas);
        if (!s) return;
        const { ctx, w, h } = s;
        ctx.fillStyle = '#0A0F1A';
        ctx.fillRect(0, 0, w, h);
        const rows = [
            { label: 'OpenFOAM CFD solve (~hours)', seconds: 7200, display: '~2 h', color: '#64748B' },
            { label: 'HeatNet inference (demo)', seconds: 0.0035, display: '~3 ms', color: '#F97316' }
        ];
        const lo = -3, hi = 4; // log10(seconds): 1 ms .. 10^4 s
        const padL = 18, padR = 70;
        const bw = w - padL - padR;
        const barH = 34;
        ctx.font = '12px Inter, sans-serif';
        rows.forEach((r, i) => {
            const y = 36 + i * (barH + 52);
            ctx.textAlign = 'left';
            ctx.fillStyle = 'rgba(255,255,255,0.85)';
            ctx.fillText(r.label, padL, y - 10);
            const frac = (Math.log10(r.seconds) - lo) / (hi - lo);
            ctx.fillStyle = 'rgba(255,255,255,0.08)';
            ctx.fillRect(padL, y, bw, barH);
            ctx.fillStyle = r.color;
            ctx.fillRect(padL, y, Math.max(3, frac * bw), barH);
            ctx.fillStyle = 'rgba(255,255,255,0.9)';
            ctx.font = '700 13px Inter, sans-serif';
            ctx.fillText(r.display, padL + Math.max(3, frac * bw) + 8, y + barH / 2 + 4);
            ctx.font = '12px Inter, sans-serif';
        });
        ctx.fillStyle = 'rgba(255,255,255,0.55)';
        ctx.textAlign = 'left';
        ctx.fillText('log scale (seconds)  ·  target: ≥100× speed-up', padL, h - 12);
    }

    function drawScreen() {
        const canvas = document.getElementById('screenChart');
        if (!canvas || !topIndices.length) return;
        const s = setupCanvas(canvas);
        if (!s) return;
        const { ctx, w, h } = s;
        const pad = { l: 52, r: 16, t: 26, b: 40 };
        const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
        ctx.fillStyle = '#0A0F1A';
        ctx.fillRect(0, 0, w, h);
        const vals = topIndices.map(i => pool[i].tMaxK);
        let yMin = Math.floor(Math.min(...vals) - 4);
        let yMax = Math.ceil(Math.max(...vals) + 4);
        if (yMax - yMin < 10) { yMax += 5; yMin -= 5; }
        const Y = v => pad.t + (yMax - v) / (yMax - yMin) * ih;
        ctx.font = '11px Inter, sans-serif';
        ctx.strokeStyle = 'rgba(255,255,255,0.09)';
        ctx.fillStyle = 'rgba(255,255,255,0.65)';
        for (let g = 0; g <= 3; g++) {
            const yv = yMin + (yMax - yMin) * g / 3;
            ctx.beginPath(); ctx.moveTo(pad.l, Y(yv)); ctx.lineTo(pad.l + iw, Y(yv)); ctx.stroke();
            ctx.textAlign = 'right';
            ctx.fillText(yv.toFixed(0), pad.l - 8, Y(yv) + 4);
        }
        const slot = iw / vals.length;
        const barW = Math.min(64, slot * 0.62);
        vals.forEach((v, k) => {
            const x = pad.l + slot * k + (slot - barW) / 2;
            const grad = ctx.createLinearGradient(0, Y(v), 0, pad.t + ih);
            grad.addColorStop(0, '#F97316');
            grad.addColorStop(1, '#EF4444');
            ctx.fillStyle = grad;
            ctx.fillRect(x, Y(v), barW, pad.t + ih - Y(v));
            ctx.fillStyle = 'rgba(255,255,255,0.9)';
            ctx.textAlign = 'center';
            ctx.font = '700 12px Inter, sans-serif';
            ctx.fillText(v.toFixed(1) + ' K', x + barW / 2, Y(v) - 8);
            ctx.font = '11px Inter, sans-serif';
            ctx.fillStyle = 'rgba(255,255,255,0.65)';
            ctx.fillText(pool[topIndices[k]].caseId, x + barW / 2, pad.t + ih + 16);
        });
        ctx.save();
        ctx.translate(14, pad.t + ih / 2); ctx.rotate(-Math.PI / 2);
        ctx.textAlign = 'center';
        ctx.fillStyle = 'rgba(255,255,255,0.85)';
        ctx.fillText('Predicted Tmax [K]', 0, 0);
        ctx.restore();
    }

    function renderTablesAndKpis() {
        const tVals = pool.map(c => c.tMaxK), hVals = pool.map(c => c.heatW);
        document.getElementById('dashCandidates').textContent = pool.length;
        document.getElementById('dashTmaxRange').textContent =
            `${Math.min(...tVals).toFixed(1)} – ${Math.max(...tVals).toFixed(1)} K`;
        document.getElementById('dashHeatRange').textContent =
            `${Math.min(...hVals).toFixed(2)} – ${Math.max(...hVals).toFixed(2)} W`;
        document.getElementById('screenSucceeded').textContent = `${pool.length}/${pool.length}`;
        document.getElementById('screenTopK').textContent = topIndices.length;
        document.getElementById('screenFailures').textContent = '0';

        const topRows = topIndices.map(i => pool[i]);
        document.getElementById('dashTopTable').innerHTML = topRows.map(c =>
            `<tr><td><strong>${c.caseId}</strong></td><td>${c.finHeight.toFixed(1)}</td><td>${c.finThickness.toFixed(2)}</td><td>${c.finSpacing.toFixed(1)}</td><td>${c.nFins}</td><td>${c.inletVel.toFixed(2)}</td><td>${Math.round(c.heatFlux)}</td><td>${c.tMaxK.toFixed(1)}</td><td>${c.heatW.toFixed(2)}</td></tr>`
        ).join('');
        document.getElementById('screenTopTable').innerHTML = topRows.map(c =>
            `<tr><td><strong>${c.caseId}</strong></td><td>${c.tMaxK.toFixed(1)}</td><td>${c.heatW.toFixed(2)}</td><td>${c.finHeight.toFixed(1)}</td><td>${c.inletVel.toFixed(2)}</td><td>${Math.round(c.heatFlux)}</td></tr>`
        ).join('');
    }

    function regenerate() {
        const n = parseInt(document.getElementById('dashCount').value, 10) || 500;
        const seed = parseInt(document.getElementById('dashSeedInput').value, 10) || 42;
        buildPool(n, seed);
        renderTablesAndKpis();
        drawScatter();
        if (document.getElementById('panel-screening').classList.contains('active')) drawScreen();
    }

    function activateTab(tab) {
        document.querySelectorAll('.dash-tab').forEach(b => {
            const on = b.dataset.tab === tab;
            b.classList.toggle('active', on);
            b.setAttribute('aria-selected', on ? 'true' : 'false');
        });
        document.querySelectorAll('.dash-panel').forEach(p => {
            p.classList.toggle('active', p.id === 'panel-' + tab);
        });
        requestAnimationFrame(() => {
            if (tab === 'explorer') drawScatter();
            if (tab === 'benchmark') drawBench();
            if (tab === 'screening') drawScreen();
        });
    }

    document.querySelectorAll('.dash-tab').forEach(btn => {
        btn.addEventListener('click', () => activateTab(btn.dataset.tab));
    });
    document.getElementById('dashRegen').addEventListener('click', regenerate);
    document.getElementById('dashCount').addEventListener('change', regenerate);
    window.addEventListener('resize', () => {
        drawScatter();
        if (document.getElementById('panel-benchmark').classList.contains('active')) drawBench();
        if (document.getElementById('panel-screening').classList.contains('active')) drawScreen();
    });

    buildPool(500, 42);
    renderTablesAndKpis();
    requestAnimationFrame(drawScatter);
})();
