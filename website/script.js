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
