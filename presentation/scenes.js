/* Bespoke 60fps High-DPI Manim-Style Canvas Scenes for RoboJEPA Keynote
 * Design rules:
 * - Warm paper canvas (#FFFFFF inside elevated stage on #FAF9F6 deck)
 * - Strictly semantic color coding (Failure: #B43427, Cobalt: #164B9A, Emerald: #176B45, Goal: #9A6300)
 * - Smooth easeOutCubic motion, zero bouncy springs, purposeful opacity layering
 * - 100% ground-truth numbers read from window.DECK_DATA
 */

(function () {
  const T = window.DECK_DATA.tokens;
  const SANS = "'IBM Plex Sans', 'Lato', 'Liberation Sans', sans-serif";
  const MONO = "'JetBrains Mono', 'Liberation Mono', monospace";

  const clamp01 = (v) => Math.max(0, Math.min(1, v));
  const easeOutCubic = (t) => 1 - Math.pow(1 - clamp01(t), 3);
  const easeInOutCubic = (t) => {
    const x = clamp01(t);
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  };
  const lerp = (a, b, t) => a + (b - a) * t;

  // Deterministic PRNG for clean repeatable sampling clouds
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function prepCanvas(canvas) {
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return null;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(rect.width * dpr);
    const h = Math.round(rect.height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: rect.width, h: rect.height };
  }

  function drawStar(ctx, cx, cy, spikes, outerR, innerR, fill, stroke, lw = 1.4) {
    let rot = (Math.PI / 2) * 3;
    const step = Math.PI / spikes;
    ctx.beginPath();
    ctx.moveTo(cx, cy - outerR);
    for (let i = 0; i < spikes; i++) {
      ctx.lineTo(cx + Math.cos(rot) * outerR, cy + Math.sin(rot) * outerR);
      rot += step;
      ctx.lineTo(cx + Math.cos(rot) * innerR, cy + Math.sin(rot) * innerR);
      rot += step;
    }
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lw;
      ctx.stroke();
    }
  }

  function drawArrow(ctx, x1, y1, x2, y2, color, lw = 2, headLen = 9, dash = []) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy);
    if (len < 2) return;
    const ang = Math.atan2(dy, dx);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = lw;
    ctx.lineCap = 'round';
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2 - Math.cos(ang) * (headLen * 0.65), y2 - Math.sin(ang) * (headLen * 0.65));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - headLen * Math.cos(ang - 0.42), y2 - headLen * Math.sin(ang - 0.42));
    ctx.lineTo(x2 - headLen * Math.cos(ang + 0.42), y2 - headLen * Math.sin(ang + 0.42));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
  }

  // ── Precomputed deterministic particles for Hero & Bottleneck scenes ─────────
  const rngHero = mulberry32(6323);
  const heroDots = Array.from({ length: 190 }, () => {
    const ang = rngHero() * Math.PI * 2;
    const rad = Math.pow(rngHero(), 0.62);
    return { ang, rad, phase: rngHero() * Math.PI * 2, speed: 0.4 + rngHero() * 0.8, size: 1.8 + rngHero() * 2.1 };
  });

  const rngBottle = mulberry32(991);
  const bottleDots = Array.from({ length: 240 }, () => {
    const ang = rngBottle() * Math.PI * 2;
    const rad = Math.pow(rngBottle(), 0.58);
    return { ang, rad, phase: rngBottle() * Math.PI * 2, speed: 0.5 + rngBottle() * 0.9, size: 1.8 + rngBottle() * 2.0 };
  });

  // ═════════════════════════════════════════════════════════════════════════════
  // SCENE 1: HERO SPLIT CONTRAST (AMBIENT LOOP)
  // ═════════════════════════════════════════════════════════════════════════════
  function renderHero(now, state) {
    const p = prepCanvas(document.getElementById('canvas-hero'));
    if (!p) return;
    const { ctx, w, h } = p;
    ctx.clearRect(0, 0, w, h);

    const mid = w * 0.49;
    // Subtle vertical divider
    ctx.strokeStyle = T.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(mid, 24);
    ctx.lineTo(mid, h - 24);
    ctx.stroke();

    // Left half: CEM brute-force spray
    const lCx = mid * 0.50;
    const lCy = h * 0.55;
    const lRx = Math.min(mid * 0.36, h * 0.34);
    const lRy = lRx * 0.72;

    ctx.fillStyle = T.failure;
    ctx.font = `600 14px ${SANS}`;
    ctx.textAlign = 'left';
    ctx.fillText('Prior baseline: CEM sampling', 24, 32);
    ctx.fillStyle = T.inkMuted;
    ctx.font = `500 12.5px ${MONO}`;
    ctx.fillText('56,320 random rollouts / ep', 24, 52);

    // Search boundary dashed circle
    ctx.save();
    ctx.strokeStyle = 'rgba(180, 52, 39, 0.28)';
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.ellipse(lCx, lCy, lRx, lRy, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    const tSec = now * 0.001;
    // Animated sampling swarm
    for (let i = 0; i < heroDots.length; i++) {
      const d = heroDots[i];
      const wobble = state.reducedMotion ? 0 : Math.sin(tSec * d.speed + d.phase) * 0.06;
      const r = clamp01(d.rad + wobble);
      const x = lCx + Math.cos(d.ang + (state.reducedMotion ? 0 : tSec * 0.06)) * r * lRx;
      const y = lCy + Math.sin(d.ang + (state.reducedMotion ? 0 : tSec * 0.06)) * r * lRy;
      const alpha = 0.14 + 0.38 * (1 - r * 0.5);
      ctx.fillStyle = `rgba(180, 52, 39, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(x, y, d.size, 0, Math.PI * 2);
      ctx.fill();
    }
    // Start & goal in left half
    ctx.fillStyle = T.ink;
    ctx.beginPath();
    ctx.arc(lCx - lRx * 0.56, lCy + lRy * 0.25, 5, 0, Math.PI * 2);
    ctx.fill();
    drawStar(ctx, lCx + lRx * 0.58, lCy - lRy * 0.22, 5, 9, 4.2, T.goalFill, T.goal, 1.3);

    // Right half: Ray-GN curved manifold sweep
    const rLeft = mid + 28;
    const rW = w - rLeft - 24;
    ctx.fillStyle = T.cobalt;
    ctx.font = `600 14px ${SANS}`;
    ctx.textAlign = 'left';
    ctx.fillText('Ours: Ray-Extrapolated Gauss-Newton', rLeft, 32);
    ctx.fillStyle = T.emerald;
    ctx.font = `500 12.5px ${MONO}`;
    ctx.fillText('~260 forward passes · 0 backprop', rLeft, 52);

    const cx = rLeft + rW * 0.50;
    const R = Math.min(rW * 0.44, h * 0.56);
    const cy = h * 0.55 + R * 0.46;
    const aStart = Math.PI * 0.86;
    const aEnd = Math.PI * 0.14;

    // Manifold ribbon
    ctx.save();
    ctx.strokeStyle = 'rgba(22, 75, 154, 0.14)';
    ctx.lineWidth = 14;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.arc(cx, cy, R, -aStart, -aEnd, false);
    ctx.stroke();

    ctx.strokeStyle = T.cobalt;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.arc(cx, cy, R, -aStart, -aEnd, false);
    ctx.stroke();
    ctx.restore();

    const ptOnArc = (u) => {
      const a = lerp(aStart, aEnd, u);
      return { x: cx + R * Math.cos(a), y: cy - R * Math.sin(a) };
    };
    const p0 = ptOnArc(0.06);
    const pGoal = ptOnArc(0.94);

    // Cycle progress (5.4s calm loop, settles cleanly when reduced motion)
    const cycle = state.reducedMotion ? 0.85 : ((tSec % 5.4) / 5.4);
    const rayProg = easeOutCubic(clamp01((cycle - 0.12) / 0.52));

    // Subtle tangent line
    const pTan = ptOnArc(0.10);
    const tx = pTan.x - p0.x;
    const ty = pTan.y - p0.y;
    const tn = Math.hypot(tx, ty) || 1;
    const ux = tx / tn;
    const uy = ty / tn;
    ctx.save();
    ctx.strokeStyle = 'rgba(82, 82, 91, 0.35)';
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(p0.x - ux * 16, p0.y - uy * 16);
    ctx.lineTo(p0.x + ux * (R * 0.62), p0.y + uy * (R * 0.62));
    ctx.stroke();
    ctx.restore();

    // Sweeping emerald arc above manifold
    if (rayProg > 0.02) {
      const sweepEnd = lerp(aStart - 0.08, aEnd + 0.06, rayProg);
      ctx.save();
      ctx.strokeStyle = T.emerald;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(cx, cy, R + 13, -(aStart - 0.08), -sweepEnd, false);
      ctx.stroke();
      ctx.restore();
    }

    // Ray markers (2x, 4x, 8x, 16x)
    const rayUs = [0.22, 0.45, 0.69, 0.87];
    const rayLabels = ['2×', '4×', '8×', '16×'];
    for (let i = 0; i < rayUs.length; i++) {
      const showT = easeOutCubic(clamp01((rayProg - i * 0.16) / 0.25));
      if (showT <= 0.01) continue;
      const pt = ptOnArc(rayUs[i]);
      ctx.save();
      ctx.globalAlpha = showT;
      ctx.fillStyle = T.emerald;
      ctx.strokeStyle = T.surfaceElevated;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 4.8 * showT, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = T.emerald;
      ctx.font = `600 11.5px ${MONO}`;
      ctx.textAlign = 'center';
      const lyOff = i === 3 ? -16 : 20;
      const lxOff = i === 3 ? 18 : 0;
      ctx.fillText(rayLabels[i], pt.x + lxOff, pt.y + lyOff);
      ctx.restore();
    }

    // Start & goal dots
    ctx.fillStyle = T.cobalt;
    ctx.strokeStyle = T.surfaceElevated;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(p0.x, p0.y, 6.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = T.cobalt;
    ctx.font = `600 12px ${MONO}`;
    ctx.textAlign = 'right';
    ctx.fillText('F(U)', p0.x - 11, p0.y + 4);

    // Goal star + arrival ring
    if (rayProg > 0.85) {
      const ring = clamp01((rayProg - 0.85) / 0.15);
      ctx.save();
      ctx.strokeStyle = `rgba(23, 107, 69, ${(1 - ring * 0.65) * 0.55})`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(pGoal.x, pGoal.y, 11 + ring * 9, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
    drawStar(ctx, pGoal.x, pGoal.y, 5, 10.5, 4.8, T.goalFill, T.goal, 1.4);
    ctx.fillStyle = T.goal;
    ctx.font = `600 12px ${MONO}`;
    ctx.textAlign = 'center';
    ctx.fillText('z_goal', pGoal.x, pGoal.y + 23);
  }

  // ═════════════════════════════════════════════════════════════════════════════
  // SCENE 2: BOTTLENECK — FROZEN LOOP -> CEM FLOOD -> LOCAL FAILURES (3 BEATS)
  // ═════════════════════════════════════════════════════════════════════════════
  function renderBottleneck(now, state) {
    const p = prepCanvas(document.getElementById('canvas-bottleneck'));
    if (!p) return;
    const { ctx, w, h } = p;
    ctx.clearRect(0, 0, w, h);

    const beat = state.beat;
    const elapsed = (now - state.beatTime) * 0.001;
    const prog = state.reducedMotion ? 1 : easeOutCubic(elapsed / 0.75);
    const tSec = now * 0.001;

    // Top half: Frozen World-Model Architecture Strip (dims slightly on beats 1 & 2)
    const archAlpha = beat === 0 ? 1.0 : (beat === 1 ? 0.42 : 0.30);
    ctx.save();
    ctx.globalAlpha = archAlpha;

    const topY = 24;
    const boxH = Math.min(92, h * 0.24);
    const midY = topY + boxH * 0.5;
    const padX = 28;
    const span = w - padX * 2;

    const drawNode = (x, y, bw, bh, title, sub, fill, stroke, textCol) => {
      roundRect(ctx, x, y, bw, bh, 8);
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = textCol;
      ctx.font = `600 13.5px ${SANS}`;
      ctx.textAlign = 'center';
      ctx.fillText(title, x + bw / 2, y + bh * 0.44);
      ctx.fillStyle = T.inkSecondary;
      ctx.font = `500 11.5px ${MONO}`;
      ctx.fillText(sub, x + bw / 2, y + bh * 0.72);
    };

    const n1W = span * 0.16;
    const n2W = span * 0.18;
    const n3W = span * 0.24;
    const n4W = span * 0.20;
    const gap = (span - n1W - n2W - n3W - n4W) / 3;
    const x1 = padX;
    const x2 = x1 + n1W + gap;
    const x3 = x2 + n2W + gap;
    const x4 = x3 + n3W + gap;

    drawNode(x1, topY, n1W, boxH, 'Cameras', 'View 0 + 1', T.surface, T.border, T.ink);
    drawNode(x2, topY, n2W, boxH, 'ViT-G Encoder', 'Frozen', T.cobaltSoft, T.cobalt, T.cobalt);
    drawNode(x3, topY, n3W, boxH, 'Predictor P', 'Frozen · 22M→1B', T.cobaltSoft, T.cobalt, T.cobalt);
    drawNode(x4, topY, n4W, boxH, 'L1 Latent Cost', '||F(U) - z_goal||₁', T.goalSoft, T.goal, T.goal);

    drawArrow(ctx, x1 + n1W + 4, midY, x2 - 4, midY, T.inkSecondary, 1.8, 8);
    drawArrow(ctx, x2 + n2W + 4, midY, x3 - 4, midY, T.cobalt, 1.8, 8);
    drawArrow(ctx, x3 + n3W + 4, midY, x4 - 4, midY, T.cobalt, 1.8, 8);

    // Animated signal dot traversing frozen pipeline on beat 0
    if (beat === 0 && !state.reducedMotion) {
      const u = (tSec * 0.45) % 1;
      const px = lerp(x1 + n1W * 0.5, x4 + n4W * 0.5, u);
      ctx.fillStyle = T.cobalt;
      ctx.beginPath();
      ctx.arc(px, topY - 10, 4, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    // Lower Main Stage Area
    const lowTop = topY + boxH + 24;
    const lowH = h - lowTop - 20;

    if (beat === 0) {
      // Clean MPC feedback loop callout
      const boxW = Math.min(540, w * 0.68);
      const bx = (w - boxW) / 2;
      const by = lowTop + lowH * 0.24;
      const bh = Math.min(118, lowH * 0.56);
      roundRect(ctx, bx, by, boxW, bh, 10);
      ctx.fillStyle = T.surface;
      ctx.fill();
      ctx.strokeStyle = T.cobalt;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      ctx.fillStyle = T.cobalt;
      ctx.font = `600 16px ${SANS}`;
      ctx.textAlign = 'center';
      ctx.fillText('Swappable Action Optimizer', w / 2, by + bh * 0.38);
      ctx.fillStyle = T.inkSecondary;
      ctx.font = `400 14px ${SANS}`;
      ctx.fillText('Choose candidate actions U, score via frozen P, execute u₀, replan.', w / 2, by + bh * 0.68);

      // Curved arrows connecting Cost -> Optimizer -> Predictor
      drawArrow(ctx, x4 + n4W * 0.5, topY + boxH + 5, bx + boxW - 20, by - 4, T.goal, 1.7, 8, [5, 4]);
      drawArrow(ctx, bx + 40, by - 4, x3 + n3W * 0.5, topY + boxH + 5, T.cobalt, 1.9, 8);
    }

    if (beat >= 1) {
      const cemAlpha = beat === 1 ? 1.0 : 0.20;
      const splitX = beat === 1 ? w * 0.5 : w * 0.25;
      const cx = splitX;
      const cy = lowTop + lowH * 0.56;
      const radX = Math.min((beat === 1 ? w * 0.36 : w * 0.20), lowH * 0.54);
      const radY = Math.min(lowH * 0.38, radX * 0.78);

      ctx.save();
      ctx.globalAlpha = cemAlpha;

      // Dashed domain ellipse
      ctx.strokeStyle = 'rgba(180, 52, 39, 0.32)';
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.ellipse(cx, cy, radX, radY, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      const visibleCount = beat === 1 ? Math.floor(bottleDots.length * prog) : bottleDots.length;
      for (let i = 0; i < visibleCount; i++) {
        const d = bottleDots[i];
        const jit = state.reducedMotion ? 0 : Math.sin(tSec * d.speed + d.phase) * 0.05;
        const r = clamp01(d.rad + jit);
        const x = cx + Math.cos(d.ang) * r * radX;
        const y = cy + Math.sin(d.ang) * r * radY;
        ctx.fillStyle = `rgba(180, 52, 39, ${(0.18 + 0.42 * (1 - r * 0.45)).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(x, y, d.size, 0, Math.PI * 2);
        ctx.fill();
      }

      drawStar(ctx, cx + radX * 0.52, cy - radY * 0.24, 5, 9.5, 4.4, T.goalFill, T.goal, 1.3);

      const rollCount = beat === 1 ? Math.round(56320 * prog) : 56320;
      ctx.fillStyle = T.failure;
      ctx.font = `600 ${beat === 1 ? 18 : 14}px ${MONO}`;
      ctx.textAlign = 'center';
      ctx.fillText(beat === 1 ? `${rollCount.toLocaleString()} CEM rollouts / episode` : '56,320 CEM rollouts', cx, lowTop + 20);
      ctx.restore();
    }

    if (beat === 2) {
      // Two clean local failure diagnostics on right / foreground
      const rx = w * 0.48;
      const rw = w - rx - 24;
      const cardH = (lowH - 18) / 2;

      // Top diagnostic: Autodiff backprop jitter & 5.3x tax
      ctx.save();
      ctx.globalAlpha = prog;
      const yA = lowTop + 4;
      roundRect(ctx, rx, yA, rw, cardH, 10);
      ctx.fillStyle = T.failureSoft;
      ctx.fill();
      ctx.strokeStyle = T.failureBorder;
      ctx.lineWidth = 1.4;
      ctx.stroke();

      ctx.fillStyle = T.failure;
      ctx.font = `600 14px ${SANS}`;
      ctx.textAlign = 'left';
      ctx.fillText('1. Autodiff shooting (Adam / L-BFGS)', rx + 16, yA + 25);
      ctx.fillStyle = T.inkSecondary;
      ctx.font = `500 11.5px ${MONO}`;
      ctx.fillText('5.3× backward tax (325 ms/roll) · ViT jitter', rx + 16, yA + 44);

      // Jagged high-frequency loss landscape trace
      const gx0 = rx + 18;
      const gx1 = rx + rw - 18;
      const gyBase = yA + cardH - 18;
      const gyAmp = Math.min(26, cardH * 0.28);
      ctx.strokeStyle = T.failure;
      ctx.lineWidth = 2;
      ctx.beginPath();
      const steps = 64;
      for (let i = 0; i <= steps; i++) {
        const u = i / steps;
        if (u > prog) break;
        const x = lerp(gx0, gx1, u);
        const bowl = Math.pow(u - 0.55, 2) * gyAmp * 1.6;
        const jitter = Math.sin(u * 52) * 5.5 + Math.cos(u * 87) * 3.0;
        const y = gyBase - gyAmp * 0.8 + bowl + jitter;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Bottom diagnostic: Plain GN 1x shrinkage stall
      const yB = yA + cardH + 14;
      roundRect(ctx, rx, yB, rw, cardH, 10);
      ctx.fillStyle = T.failureSoft;
      ctx.fill();
      ctx.strokeStyle = T.failureBorder;
      ctx.lineWidth = 1.4;
      ctx.stroke();

      ctx.fillStyle = T.failure;
      ctx.font = `600 14px ${SANS}`;
      ctx.textAlign = 'left';
      ctx.fillText('2. Plain Gauss-Newton (1× step)', rx + 16, yB + 25);
      ctx.fillStyle = T.inkSecondary;
      ctx.font = `500 11.5px ${MONO}`;
      ctx.fillText('Right direction, shrinks to mm → 24.8 cm stall', rx + 16, yB + 44);

      // Mini curved arc showing tiny red arrow stalling
      const mx0 = rx + 26;
      const mx1 = rx + rw - 32;
      const my0 = yB + cardH - 16;
      const myPeak = yB + 56;
      ctx.strokeStyle = T.cobalt;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(mx0, my0);
      ctx.quadraticCurveTo((mx0 + mx1) / 2, myPeak - 22, mx1, my0);
      ctx.stroke();
      drawArrow(ctx, mx0, my0, lerp(mx0, mx0 + 44, prog), lerp(my0, my0 - 17, prog), T.failure, 2.8, 8);
      drawStar(ctx, mx1, my0, 5, 7.5, 3.5, T.goalFill, T.goal, 1.2);
      ctx.restore();
    }
  }

  // ═════════════════════════════════════════════════════════════════════════════
  // SCENE 3: HERO MECHANISM — CURVED-MANIFOLD SHRINKAGE & RAY-GN (4 BEATS)
  // ═════════════════════════════════════════════════════════════════════════════
  function renderRayGN(now, state) {
    const p = prepCanvas(document.getElementById('canvas-raygn'));
    if (!p) return;
    const { ctx, w, h } = p;
    ctx.clearRect(0, 0, w, h);

    const beat = state.beat;
    const elapsed = (now - state.beatTime) * 0.001;
    const prog = state.reducedMotion ? 1 : easeOutCubic(elapsed / 0.85);
    const tSec = now * 0.001;

    // Geometry parameters: generous clean dome centered horizontally
    const cx = w * 0.50;
    const R = Math.min(w * 0.39, h * 0.58);
    const cy = h * 0.58 + R * 0.42;
    const aStart = Math.PI * 0.84;
    const aEnd = Math.PI * 0.16;

    const ptOnArc = (u) => {
      const a = lerp(aStart, aEnd, u);
      return { x: cx + R * Math.cos(a), y: cy - R * Math.sin(a) };
    };
    const p0 = ptOnArc(0.05);
    const pGoal = ptOnArc(0.95);

    // Tangent unit vector at p0
    const pTanRef = ptOnArc(0.08);
    const dtx = pTanRef.x - p0.x;
    const dty = pTanRef.y - p0.y;
    const dtn = Math.hypot(dtx, dty) || 1;
    const ux = dtx / dtn;
    const uy = dty / dtn;

    // Beat 0: Manifold arc draws cleanly left-to-right
    const arcProg = beat === 0 ? prog : 1;
    const curEnd = lerp(aStart, aEnd, arcProg);

    // Subtle manifold ribbon
    ctx.save();
    ctx.strokeStyle = 'rgba(22, 75, 154, 0.13)';
    ctx.lineWidth = 22;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.arc(cx, cy, R, -aStart, -curEnd, false);
    ctx.stroke();

    ctx.strokeStyle = T.cobalt;
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.arc(cx, cy, R, -aStart, -curEnd, false);
    ctx.stroke();
    ctx.restore();

    // Manifold label on top-left or arc
    ctx.save();
    ctx.globalAlpha = beat === 0 ? 1.0 : 0.45;
    ctx.fillStyle = T.cobalt;
    ctx.font = `600 13.5px ${SANS}`;
    ctx.textAlign = 'left';
    ctx.fillText('Curved latent manifold M  (frozen predictor P)', 24, 30);
    ctx.restore();

    // Euclidean residual chord r_k (cleanly fades label away on beats >= 2 so it never collides with Plain GN callout)
    if (arcProg > 0.72) {
      const chordA = beat === 0 ? clamp01((arcProg - 0.72) / 0.28) : (beat === 1 ? 0.30 : 0.22);
      ctx.save();
      ctx.globalAlpha = chordA;
      drawArrow(ctx, p0.x + 10, p0.y, pGoal.x - 14, pGoal.y, T.inkMuted, 1.6, 8, [5, 5]);
      if (beat <= 1) {
        ctx.fillStyle = T.inkSecondary;
        ctx.font = `500 12.5px ${MONO}`;
        ctx.textAlign = 'center';
        ctx.fillText('Euclidean residual  r_k = F(U_k) - z_goal', cx, p0.y + 22);
      }
      ctx.restore();
    }

    // Beat 1: +/- 2 cm FD probes & local tangent line J_k
    if (beat >= 1) {
      const probeAlpha = beat === 1 ? 1.0 : (beat === 2 ? 0.55 : 0.24);
      const pProg = beat === 1 ? prog : 1;
      ctx.save();
      ctx.globalAlpha = probeAlpha;

      // Tangent line extending along local Jacobian J_k
      const tanLen = R * 0.92 * pProg;
      ctx.strokeStyle = T.inkSecondary;
      ctx.setLineDash([6, 5]);
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(p0.x - ux * 28 * pProg, p0.y - uy * 28 * pProg);
      ctx.lineTo(p0.x + ux * tanLen, p0.y + uy * tanLen);
      ctx.stroke();
      ctx.setLineDash([]);

      // +/- 2cm symmetric probe dots on manifold around p0
      const pMinus = ptOnArc(0.01);
      const pPlus = ptOnArc(0.095);
      const pulse = (beat === 1 && !state.reducedMotion) ? (1 + 0.16 * Math.sin(tSec * 4.5)) : 1;
      for (const pp of [pMinus, pPlus]) {
        ctx.fillStyle = T.cobaltSoft;
        ctx.strokeStyle = T.cobalt;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(pp.x, pp.y, 5.5 * pulse, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }

      // Label for Step 1 cleanly positioned upper-left with leader arrow
      const lx1 = 24;
      const ly1 = h * 0.23;
      ctx.fillStyle = T.cobalt;
      ctx.font = `600 14px ${SANS}`;
      ctx.textAlign = 'left';
      ctx.fillText('1. ±2 cm probes → tangent J_k', lx1, ly1);
      ctx.fillStyle = T.inkSecondary;
      ctx.font = `500 12px ${MONO}`;
      ctx.fillText('1 parallel batch · smooths ViT jitter', lx1, ly1 + 19);
      drawArrow(ctx, lx1 + 125, ly1 + 28, pPlus.x - 10, pPlus.y - 10, T.cobalt, 1.4, 7);
      ctx.restore();
    }

    // Beat 2: Plain GN (1x) step shrinks under curvature -> 24.79 cm stall
    if (beat >= 2) {
      const gnAlpha = beat === 2 ? 1.0 : 0.24;
      const gnProg = beat === 2 ? prog : 1;
      ctx.save();
      ctx.globalAlpha = gnAlpha;

      const stepDist = R * 0.24;
      const gx = p0.x + ux * stepDist * gnProg;
      const gy = p0.y + uy * stepDist * gnProg;

      // Orthogonal projection cue showing why curvature shrinks the linear step
      const p1x = { x: p0.x + ux * stepDist, y: p0.y + uy * stepDist };
      ctx.strokeStyle = 'rgba(180, 52, 39, 0.30)';
      ctx.setLineDash([3, 4]);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(pGoal.x, pGoal.y);
      ctx.lineTo(p1x.x, p1x.y);
      ctx.stroke();
      ctx.setLineDash([]);

      // Bold Rust 1x arrow
      drawArrow(ctx, p0.x, p0.y, gx, gy, T.failure, 3.4, 10);
      if (gnProg > 0.7) {
        ctx.fillStyle = T.failure;
        ctx.strokeStyle = T.surfaceElevated;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(p1x.x, p1x.y, 6.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Subtle stall pulse on beat 2
        if (beat === 2 && !state.reducedMotion) {
          const ring = (tSec * 0.9) % 1;
          ctx.strokeStyle = `rgba(180, 52, 39, ${(1 - ring) * 0.55})`;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(p1x.x, p1x.y, 8 + ring * 14, 0, Math.PI * 2);
          ctx.stroke();
        }
      }

      // Clean callout below the chord line
      const callX = cx;
      const callY = p0.y + 42;
      roundRect(ctx, callX - 186, callY - 22, 372, 52, 8);
      ctx.fillStyle = T.failureSoft;
      ctx.fill();
      ctx.strokeStyle = T.failureBorder;
      ctx.lineWidth = 1.3;
      ctx.stroke();

      ctx.fillStyle = T.failure;
      ctx.font = `600 13.5px ${SANS}`;
      ctx.textAlign = 'center';
      ctx.fillText('2. Plain GN (1×): right direction, shrinks to mm', callX, callY - 2);
      ctx.font = `600 12.5px ${MONO}`;
      ctx.fillText('Stalls at 24.79 cm  (r_T = 0.146)', callX, callY + 18);

      // Leader arrow from box to 1x dot
      drawArrow(ctx, callX - 96, callY - 24, p1x.x + 8, p1x.y + 10, T.failure, 1.4, 7);
      ctx.restore();
    }

    // Beat 3: Batched Ray-GN Sweep (0.25x .. 16x) leaps cleanly along M to z_goal!
    if (beat >= 3) {
      const rayProg = prog;

      // Emerald sweep arrow arcing cleanly above the dome
      const sweepStartA = aStart - 0.12;
      const sweepEndA = lerp(sweepStartA, aEnd + 0.06, rayProg);
      ctx.save();
      ctx.strokeStyle = T.emerald;
      ctx.lineWidth = 3.0;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.arc(cx, cy, R + 20, -sweepStartA, -sweepEndA, false);
      ctx.stroke();

      // Arrowhead at end of sweep arc
      if (rayProg > 0.15) {
        const ax = cx + (R + 20) * Math.cos(sweepEndA);
        const ay = cy - (R + 20) * Math.sin(sweepEndA);
        const axPrev = cx + (R + 20) * Math.cos(sweepEndA + 0.06);
        const ayPrev = cy - (R + 20) * Math.sin(sweepEndA + 0.06);
        drawArrow(ctx, axPrev, ayPrev, ax, ay, T.emerald, 3.0, 10);
      }
      ctx.restore();

      // Six batched projected ray points along the manifold (zero collision with sweep arc!)
      const steps = [
        { u: 0.14, lbl: '0.25×', dx: 18, dy: 16 },
        { u: 0.25, lbl: '1×',    dx: 4,  dy: 22 },
        { u: 0.39, lbl: '2×',    dx: 0,  dy: 22 },
        { u: 0.56, lbl: '4×',    dx: 0,  dy: 22 },
        { u: 0.74, lbl: '8×',    dx: -4, dy: 22 },
        { u: 0.89, lbl: '16×',   dx: 28, dy: -16 }
      ];
      for (let i = 0; i < steps.length; i++) {
        const s = steps[i];
        const sProg = easeOutCubic(clamp01((rayProg - i * 0.10) / 0.34));
        if (sProg <= 0.01) continue;
        const pt = ptOnArc(s.u);
        ctx.save();
        ctx.globalAlpha = sProg;
        const isLarge = i >= 3;
        ctx.fillStyle = isLarge ? T.emerald : T.cobaltMid;
        ctx.strokeStyle = T.surfaceElevated;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, (isLarge ? 7.2 : 5.4) * sProg, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = isLarge ? T.emerald : T.cobalt;
        ctx.font = `600 ${isLarge ? 13 : 11.5}px ${MONO}`;
        ctx.textAlign = 'center';
        ctx.fillText(s.lbl, pt.x + s.dx, pt.y + s.dy);
        ctx.restore();
      }

      // Top centered emerald callout box (clean headroom above green arc)
      ctx.save();
      ctx.globalAlpha = easeOutCubic(clamp01((rayProg - 0.15) / 0.55));
      const bx = cx - 224;
      const by = Math.max(38, cy - R - 92);
      roundRect(ctx, bx, by, 448, 52, 8);
      ctx.fillStyle = T.emeraldSoft;
      ctx.fill();
      ctx.strokeStyle = T.emerald;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.fillStyle = T.emerald;
      ctx.font = `600 14px ${SANS}`;
      ctx.textAlign = 'center';
      ctx.fillText('3. One batched ray sweep leaps across curvature', cx, by + 21);
      ctx.font = `600 12.5px ${MONO}`;
      ctx.fillText('70–85% of accepted steps pick ≥ 4×  →  0.33–0.38 cm', cx, by + 40);
      ctx.restore();

      // Gentle celebration halo on z_goal once ray arrives
      if (rayProg > 0.85 && !state.reducedMotion) {
        const ring = (tSec * 0.65) % 1;
        ctx.save();
        ctx.strokeStyle = `rgba(23, 107, 69, ${(1 - ring) * 0.55})`;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(pGoal.x, pGoal.y, 13 + ring * 16, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }
    }

    // Anchor Start F(U_k) and Goal Star z_goal always crisp on top
    ctx.fillStyle = T.cobalt;
    ctx.strokeStyle = T.surfaceElevated;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(p0.x, p0.y, 8.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = T.cobalt;
    ctx.font = `600 13.5px ${MONO}`;
    ctx.textAlign = 'right';
    ctx.fillText('F(U_k)', p0.x - 14, p0.y + 5);

    if (arcProg > 0.90) {
      const gAlpha = beat === 0 ? clamp01((arcProg - 0.90) / 0.10) : 1;
      ctx.save();
      ctx.globalAlpha = gAlpha;
      drawStar(ctx, pGoal.x, pGoal.y, 5, 13, 6.0, T.goalFill, T.goal, 1.6);
      ctx.fillStyle = T.goal;
      ctx.font = `600 13.5px ${MONO}`;
      ctx.textAlign = 'left';
      ctx.fillText('z_goal', pGoal.x + 16, pGoal.y + 5);
      ctx.restore();
    }
  }

  // ═════════════════════════════════════════════════════════════════════════════
  // SCENE 4A: SAME-GPU REACH PARETO (LOG TIME vs FINAL REWARD)
  // ═════════════════════════════════════════════════════════════════════════════
  function renderPareto(now, state) {
    const p = prepCanvas(document.getElementById('canvas-pareto'));
    if (!p) return;
    const { ctx, w, h } = p;
    ctx.clearRect(0, 0, w, h);

    const beat = state.beat;
    const elapsed = (now - state.beatTime) * 0.001;
    const prog = beat === 0 ? (state.reducedMotion ? 1 : easeOutCubic(elapsed / 0.85)) : 1;

    const m = { l: 58, r: 24, t: 28, b: 50 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;

    const minX = Math.log10(4.2);
    const maxX = Math.log10(900);
    const minY = 0.80;
    const maxY = 1.02;

    const sx = (v) => m.l + ((Math.log10(v) - minX) / (maxX - minX)) * pw;
    const sy = (v) => m.t + (1 - (v - minY) / (maxY - minY)) * ph;

    // Subtle optimal top-left region tint
    ctx.fillStyle = 'rgba(23, 107, 69, 0.06)';
    ctx.fillRect(m.l, m.t, sx(36) - m.l, sy(0.95) - m.t);
    ctx.fillStyle = T.emerald;
    ctx.font = `600 11.5px ${SANS}`;
    ctx.textAlign = 'left';
    ctx.fillText('Faster & sharper', m.l + 10, m.t + 18);

    // Gridlines & axes
    ctx.strokeStyle = 'rgba(223, 219, 210, 0.85)';
    ctx.lineWidth = 1;
    for (const yv of [0.80, 0.85, 0.90, 0.95, 1.00]) {
      const y = sy(yv);
      ctx.beginPath();
      ctx.moveTo(m.l, y);
      ctx.lineTo(w - m.r, y);
      ctx.stroke();
      ctx.fillStyle = T.inkMuted;
      ctx.font = `500 11px ${MONO}`;
      ctx.textAlign = 'right';
      ctx.fillText(yv.toFixed(2), m.l - 8, y + 4);
    }

    for (const xv of [5, 10, 20, 50, 100, 200, 500]) {
      const x = sx(xv);
      ctx.strokeStyle = 'rgba(223, 219, 210, 0.55)';
      ctx.beginPath();
      ctx.moveTo(x, m.t);
      ctx.lineTo(x, h - m.b);
      ctx.stroke();
      ctx.fillStyle = T.inkMuted;
      ctx.font = `500 11px ${MONO}`;
      ctx.textAlign = 'center';
      ctx.fillText(`${xv}s`, x, h - m.b + 18);
    }

    // Axis spines & titles
    ctx.strokeStyle = T.inkSecondary;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(m.l, m.t);
    ctx.lineTo(m.l, h - m.b);
    ctx.lineTo(w - m.r, h - m.b);
    ctx.stroke();

    ctx.fillStyle = T.inkSecondary;
    ctx.font = `600 12px ${SANS}`;
    ctx.textAlign = 'center';
    ctx.fillText('Planning time / episode (s, log scale)', m.l + pw / 2, h - 10);

    ctx.save();
    ctx.translate(16, m.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Final reward r_T', 0, 0);
    ctx.restore();

    // Connecting speedup arrow: CEM-Heavy 300M (526.8s) -> Ray-GN L1 300M (22.2s)
    const xHeavy = sx(526.8), yHeavy = sy(0.9797);
    const xRay = sx(22.2), yRay = sy(0.9865);
    if (prog > 0.45) {
      const aProg = easeOutCubic((prog - 0.45) / 0.55);
      const xCur = lerp(xHeavy - 10, xRay + 14, aProg);
      const yCur = lerp(yHeavy, yRay, aProg);
      drawArrow(ctx, xHeavy - 10, yHeavy - 3, xCur, yCur - 3, T.cobalt, 2.0, 9, [6, 4]);
      if (aProg > 0.7) {
        ctx.fillStyle = T.cobalt;
        ctx.font = `600 12px ${MONO}`;
        ctx.textAlign = 'center';
        ctx.fillText('22–24× faster · 28–31× fewer rollouts', (xHeavy + xRay) / 2, yRay - 14);
      }
    }

    // Explicit non-overlapping label positions for every real data point
    const pts = window.DECK_DATA.paretoH1;
    const labelSpec = {
      '22m_ray_l1':  { dx: 10,  dy: 18,  align: 'left' },
      '300m_ray_l1': { dx: 12,  dy: 16,  align: 'left' },
      '300m_ray_l2': { dx: 10,  dy: -14, align: 'left' },
      '1b_ray_l2':   { dx: -10, dy: 4,   align: 'right' },
      '1b_ray_l1':   { dx: 10,  dy: 4,   align: 'left' },
      '300m_adam':   { dx: 0,   dy: -12, align: 'center' },
      '300m_cem128': { dx: 10,  dy: 4,   align: 'left' },
      '1b_cem128':   { dx: 10,  dy: 4,   align: 'left' },
      '22m_cem_h':   { dx: 0,   dy: 20,  align: 'center' },
      '300m_cem_h':  { dx: -6,  dy: -14, align: 'right' }
    };

    for (let i = 0; i < pts.length; i++) {
      const pt = pts[i];
      const delay = pt.group === 'raygn' ? 0.30 : 0.0;
      const pT = easeOutCubic(clamp01((prog - delay) / 0.55));
      if (pT <= 0.01) continue;

      const x = sx(pt.planS);
      const y = sy(pt.finalR);
      const col = pt.group === 'raygn' ? (pt.hero ? T.cobalt : T.emerald) : (pt.group === 'grad' ? T.goal : T.failure);

      ctx.save();
      ctx.globalAlpha = pT;
      ctx.fillStyle = col;
      ctx.strokeStyle = T.surfaceElevated;
      ctx.lineWidth = 1.8;

      if (pt.group === 'raygn') {
        // Crisp upward triangle
        const r = pt.hero ? 8 : 6.8;
        ctx.beginPath();
        ctx.moveTo(x, y - r);
        ctx.lineTo(x + r * 0.9, y + r * 0.72);
        ctx.lineTo(x - r * 0.9, y + r * 0.72);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      } else if (pt.group === 'grad') {
        const r = 6.5;
        ctx.beginPath();
        ctx.moveTo(x, y - r);
        ctx.lineTo(x + r, y);
        ctx.lineTo(x, y + r);
        ctx.lineTo(x - r, y);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      } else {
        ctx.beginPath();
        ctx.arc(x, y, 5.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }

      // Clean label (skip duplicate 300M L2 text to keep canvas spotless; combine on L1/L2)
      const ls = labelSpec[pt.id];
      let text = pt.label;
      if (pt.id === '300m_ray_l1') text = 'Ray-GN 300M (0.33–0.38 cm)';
      if (pt.id === '300m_ray_l2') text = '';
      if (text && ls) {
        ctx.fillStyle = pt.group === 'raygn' ? T.ink : T.inkSecondary;
        ctx.font = `${pt.hero ? 600 : 500} 11.5px ${SANS}`;
        ctx.textAlign = ls.align;
        ctx.fillText(text, x + ls.dx, y + ls.dy);
      }
      ctx.restore();
    }

    // Off-chart Plain GN pill note at bottom-left
    roundRect(ctx, m.l + 10, h - m.b - 32, 268, 24, 5);
    ctx.fillStyle = T.failureSoft;
    ctx.fill();
    ctx.strokeStyle = T.failureBorder;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = T.failure;
    ctx.font = `500 11px ${MONO}`;
    ctx.textAlign = 'left';
    ctx.fillText('Off-chart: Plain GN (1×) 0.146 (23s)', m.l + 18, h - m.b - 16);
  }

  // ═════════════════════════════════════════════════════════════════════════════
  // SCENE 4B: UNIFIED OBJECTREACH (n=20) + WILCOXON SCALING LIFT
  // ═════════════════════════════════════════════════════════════════════════════
  function renderObjectReach(now, state) {
    const p = prepCanvas(document.getElementById('canvas-objreach'));
    if (!p) return;
    const { ctx, w, h } = p;
    ctx.clearRect(0, 0, w, h);

    const beat = state.beat;
    const elapsed = (now - state.beatTime) * 0.001;
    const prog = beat === 0 ? 0 : (beat === 1 ? (state.reducedMotion ? 1 : easeOutCubic(elapsed / 0.8)) : 1);
    const callProg = beat >= 2 ? (state.reducedMotion ? 1 : easeOutCubic(elapsed / 0.6)) : 0;

    const m = { l: 54, r: 22, t: 54, b: 50 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;
    const sy = (v) => m.t + (1 - v / 1.0) * ph;

    // Gridlines
    for (const yv of [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]) {
      const y = sy(yv);
      ctx.strokeStyle = 'rgba(223, 219, 210, 0.85)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(m.l, y);
      ctx.lineTo(w - m.r, y);
      ctx.stroke();
      ctx.fillStyle = T.inkMuted;
      ctx.font = `500 11px ${MONO}`;
      ctx.textAlign = 'right';
      ctx.fillText(yv.toFixed(1), m.l - 8, y + 4);
    }

    ctx.strokeStyle = T.inkSecondary;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(m.l, m.t);
    ctx.lineTo(m.l, h - m.b);
    ctx.lineTo(w - m.r, h - m.b);
    ctx.stroke();

    ctx.save();
    ctx.translate(16, m.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = T.inkSecondary;
    ctx.font = `600 12px ${SANS}`;
    ctx.textAlign = 'center';
    ctx.fillText('ObjectReach Final r_T', 0, 0);
    ctx.restore();

    const data = window.DECK_DATA.objectReach20;
    const colors = {
      baseline: '#C7C3B8',
      grad: '#D99B95',
      cem3: '#88BEA0',
      raygn: T.cobalt
    };

    // Legend cleanly along top
    const legItems = [
      { label: 'CEM 56k†', col: colors.baseline },
      { label: 'L-BFGS 5.9k†', col: colors.grad },
      { label: 'CEM-3 15.4k†', col: colors.cem3 },
      { label: 'Ray-GN ~260', col: colors.raygn, bold: true }
    ];
    let lx = m.l;
    for (const item of legItems) {
      ctx.fillStyle = item.col;
      ctx.fillRect(lx, 18, 11, 11);
      ctx.fillStyle = item.bold ? T.cobalt : T.inkSecondary;
      ctx.font = `${item.bold ? 600 : 500} 11.5px ${SANS}`;
      ctx.textAlign = 'left';
      ctx.fillText(item.label, lx + 16, 28);
      lx += ctx.measureText(item.label).width + 32;
    }

    // Draw bar groups
    const groupW = pw * 0.40;
    const groupCenters = [m.l + pw * 0.27, m.l + pw * 0.74];
    const barW = (groupW / 4) * 0.78;
    const stepW = groupW / 4;

    const rayTops = [];
    for (let g = 0; g < 2; g++) {
      const gx = groupCenters[g];
      ctx.fillStyle = T.ink;
      ctx.font = `600 13px ${SANS}`;
      ctx.textAlign = 'center';
      ctx.fillText(data.scales[g], gx, h - m.b + 24);

      for (let s = 0; s < data.series.length; s++) {
        const ser = data.series[s];
        const val = ser.values[g];
        const bx = gx - groupW / 2 + s * stepW + (stepW - barW) / 2;
        const curV = val * prog;
        const by = sy(curV);
        const bh = h - m.b - by;

        const isRay = ser.role === 'raygn';
        const dimOthers = beat >= 2 && !isRay;

        ctx.save();
        ctx.globalAlpha = dimOthers ? 0.34 : 1.0;
        roundRect(ctx, bx, by, barW, Math.max(0, bh), [4, 4, 0, 0]);
        ctx.fillStyle = colors[ser.role];
        ctx.fill();
        if (isRay) {
          ctx.strokeStyle = '#0D336B';
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }
        if (prog > 0.6) {
          ctx.fillStyle = isRay ? T.cobalt : T.inkSecondary;
          ctx.font = `${isRay ? 700 : 500} 12px ${MONO}`;
          ctx.textAlign = 'center';
          ctx.fillText(val.toFixed(3), bx + barW / 2, by - 7);
        }
        ctx.restore();

        if (isRay) rayTops.push({ x: bx + barW / 2, y: sy(val) });
      }
    }

    // Beat 2: Paired Wilcoxon scaling arc between 300M Ray-GN and 1B Ray-GN
    if (callProg > 0.02 && rayTops.length === 2) {
      const [p300, p1b] = rayTops;
      ctx.save();
      ctx.globalAlpha = callProg;
      const midX = (p300.x + p1b.x) / 2;
      const peakY = Math.min(p300.y, p1b.y) - 34;
      ctx.strokeStyle = T.cobalt;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(p300.x, p300.y - 24);
      ctx.quadraticCurveTo(midX, peakY - 10, p1b.x, p1b.y - 24);
      ctx.stroke();
      drawArrow(ctx, p1b.x - 10, p1b.y - 31, p1b.x, p1b.y - 24, T.cobalt, 2, 8);

      const pillW = 278;
      const pillX = Math.min(w - m.r - pillW, Math.max(m.l, midX - pillW / 2));
      const pillY = peakY - 38;
      roundRect(ctx, pillX, pillY, pillW, 26, 6);
      ctx.fillStyle = T.cobaltSoft;
      ctx.fill();
      ctx.strokeStyle = T.cobalt;
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.fillStyle = T.cobalt;
      ctx.font = `600 11.5px ${MONO}`;
      ctx.textAlign = 'center';
      ctx.fillText('1B vs 300M: p = 0.028 (d_T p = 0.011)', pillX + pillW / 2, pillY + 17);
      ctx.restore();
    }
  }

  // ═════════════════════════════════════════════════════════════════════════════
  // SCENE 5A: PROBE B WRIST-CAMERA FOREIGN-GOAL CONTRACTION (22M -> 1B)
  // ═════════════════════════════════════════════════════════════════════════════
  function renderProbeB(now, state) {
    const p = prepCanvas(document.getElementById('canvas-probeb'));
    if (!p) return;
    const { ctx, w, h } = p;
    ctx.clearRect(0, 0, w, h);

    const beat = state.beat;
    const elapsed = (now - state.beatTime) * 0.001;
    const prog = beat === 0 ? (state.reducedMotion ? 1 : easeOutCubic(elapsed / 0.8)) : 1;

    const m = { l: 60, r: 22, t: 24, b: 36 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;
    const minY = -0.068;
    const maxY = 0.018;
    const sx = (i) => m.l + (i / 3) * pw;
    const sy = (v) => m.t + (1 - (v - minY) / (maxY - minY)) * ph;

    // Zero line & shaded negative contraction zone
    const y0 = sy(0);
    ctx.fillStyle = 'rgba(180, 52, 39, 0.07)';
    ctx.fillRect(m.l, y0, pw, h - m.b - y0);

    for (const yv of [-0.05, -0.025, 0.0]) {
      const y = sy(yv);
      ctx.strokeStyle = yv === 0 ? T.inkSecondary : 'rgba(223, 219, 210, 0.85)';
      ctx.setLineDash(yv === 0 ? [4, 4] : []);
      ctx.lineWidth = yv === 0 ? 1.3 : 1;
      ctx.beginPath();
      ctx.moveTo(m.l, y);
      ctx.lineTo(w - m.r, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = T.inkMuted;
      ctx.font = `500 10.5px ${MONO}`;
      ctx.textAlign = 'right';
      ctx.fillText(yv.toFixed(3), m.l - 8, y + 4);
    }

    ctx.strokeStyle = T.inkSecondary;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(m.l, m.t);
    ctx.lineTo(m.l, h - m.b);
    ctx.lineTo(w - m.r, h - m.b);
    ctx.stroke();

    const pb = window.DECK_DATA.probeB;
    for (let i = 0; i < 4; i++) {
      ctx.fillStyle = T.ink;
      ctx.font = `600 11.5px ${MONO}`;
      ctx.textAlign = 'center';
      ctx.fillText(pb.scales[i], sx(i), h - m.b + 18);
    }

    const drawLine = (vals, col, lw, dash = []) => {
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = lw;
      ctx.setLineDash(dash);
      ctx.beginPath();
      const maxSeg = 3 * prog;
      for (let i = 0; i < 4; i++) {
        if (i > maxSeg) {
          const prev = i - 1;
          const frac = clamp01(maxSeg - prev);
          if (frac > 0) {
            ctx.lineTo(lerp(sx(prev), sx(i), frac), lerp(sy(vals[prev]), sy(vals[i]), frac));
          }
          break;
        }
        const x = sx(i);
        const y = sy(vals[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      for (let i = 0; i < 4; i++) {
        if (i > maxSeg + 0.02) break;
        ctx.fillStyle = col;
        ctx.strokeStyle = T.surfaceElevated;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(sx(i), sy(vals[i]), 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
      ctx.restore();
    };

    drawLine(pb.dual, T.inkMuted, 1.5, [5, 4]);
    drawLine(pb.view0, T.cobalt, 2.5);
    drawLine(pb.view1, T.failure, 2.7);

    // Inline direct line labels cleanly separated from lines
    if (prog > 0.75) {
      ctx.fillStyle = T.cobalt;
      ctx.font = `600 11.5px ${SANS}`;
      ctx.textAlign = 'right';
      ctx.fillText('View 0 side (clean ≥ 0)', sx(3) - 6, sy(pb.view0[3]) - 10);

      ctx.fillStyle = T.failure;
      ctx.font = `600 11.5px ${SANS}`;
      ctx.textAlign = 'left';
      ctx.fillText('View 1 wrist (foreign-goal drift)', sx(0) + 8, sy(-0.058));

      // -32% at 1B annotation cleanly in lower-right space below red line
      ctx.fillStyle = T.failure;
      ctx.font = `600 11px ${MONO}`;
      ctx.textAlign = 'right';
      ctx.fillText('−32% at 1B (−0.035)', sx(3) - 2, sy(-0.056));
    }
  }

  // ═════════════════════════════════════════════════════════════════════════════
  // SCENE 5B: H=5 OBSTACLEREACH SEED 1 TRAJECTORY (18 STEPS, 300M)
  // ═════════════════════════════════════════════════════════════════════════════
  function renderObstacle(now, state) {
    const p = prepCanvas(document.getElementById('canvas-obstacle'));
    if (!p) return;
    const { ctx, w, h } = p;
    ctx.clearRect(0, 0, w, h);

    const beat = state.beat;
    const elapsed = (now - state.beatTime) * 0.001;
    const prog = beat === 0 ? 0 : (beat === 1 ? (state.reducedMotion ? 1 : easeOutCubic(elapsed / 1.0)) : 1);

    const m = { l: 54, r: 24, t: 22, b: 40 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;
    const minY = 6;
    const maxY = 68;
    const sx = (step) => m.l + (step / 18) * pw;
    const sy = (cm) => m.t + (1 - (cm - minY) / (maxY - minY)) * ph;

    // StandMixer jam zone shaded band
    ctx.fillStyle = 'rgba(180, 52, 39, 0.08)';
    ctx.fillRect(sx(6), sy(38.5), sx(18) - sx(6), sy(30.5) - sy(38.5));

    for (const yv of [10, 20, 30, 40, 50, 60]) {
      const y = sy(yv);
      ctx.strokeStyle = 'rgba(223, 219, 210, 0.8)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(m.l, y);
      ctx.lineTo(w - m.r, y);
      ctx.stroke();
      ctx.fillStyle = T.inkMuted;
      ctx.font = `500 10.5px ${MONO}`;
      ctx.textAlign = 'right';
      ctx.fillText(`${yv}`, m.l - 8, y + 4);
    }

    for (const xv of [0, 3, 6, 9, 12, 15, 18]) {
      ctx.fillStyle = T.inkMuted;
      ctx.font = `500 10.5px ${MONO}`;
      ctx.textAlign = 'center';
      ctx.fillText(`${xv}`, sx(xv), h - m.b + 16);
    }

    ctx.strokeStyle = T.inkSecondary;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(m.l, m.t);
    ctx.lineTo(m.l, h - m.b);
    ctx.lineTo(w - m.r, h - m.b);
    ctx.stroke();

    ctx.fillStyle = T.inkSecondary;
    ctx.font = `600 11.5px ${SANS}`;
    ctx.textAlign = 'center';
    ctx.fillText('Closed-loop step t', m.l + pw / 2, h - 6);

    ctx.save();
    ctx.translate(15, m.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Distance (cm)', 0, 0);
    ctx.restore();

    if (prog <= 0.01) return;

    const ob = window.DECK_DATA.obstacleSeed1;
    const drawSeries = (arr, col, lw, dash = [], alpha = 1) => {
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = col;
      ctx.lineWidth = lw;
      ctx.setLineDash(dash);
      ctx.beginPath();
      const maxIdx = 18 * prog;
      for (let i = 0; i <= 18; i++) {
        if (i > maxIdx) {
          const prev = i - 1;
          const f = clamp01(maxIdx - prev);
          if (f > 0) ctx.lineTo(lerp(sx(prev), sx(i), f), lerp(sy(arr[prev]), sy(arr[i]), f));
          break;
        }
        const x = sx(i);
        const y = sy(arr[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      if (prog > 0.96) {
        ctx.fillStyle = col;
        ctx.strokeStyle = T.surfaceElevated;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(sx(18), sy(arr[18]), 4.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
      ctx.restore();
    };

    drawSeries(ob.ray15D, T.inkMuted, 1.5, [3, 4], 0.55);
    drawSeries(ob.cemV0, T.emeraldMid, 1.8, [4, 4], 0.72);
    drawSeries(ob.cemDual, T.failure, 2.3, [7, 4], 0.95);
    drawSeries(ob.cemGnV0, T.cobalt, 2.9, [], 1.0);

    if (prog > 0.85) {
      ctx.fillStyle = T.failure;
      ctx.font = `600 11.5px ${SANS}`;
      ctx.textAlign = 'right';
      ctx.fillText('CEM Dual jams at StandMixer (36.2 cm)', sx(17.7), sy(58.5));
      drawArrow(ctx, sx(11.4), sy(54.5), sx(11.4), sy(37.4), T.failure, 1.3, 6);

      ctx.fillStyle = T.cobalt;
      ctx.font = `600 12px ${MONO}`;
      ctx.textAlign = 'right';
      ctx.fillText('CEM→GN View 0: 13.3 cm (r_T = 0.730)', sx(17.2), sy(13.3) + 4);

      ctx.fillStyle = T.emerald;
      ctx.font = `500 11px ${SANS}`;
      ctx.textAlign = 'left';
      ctx.fillText('CEM View 0 lifts 2/2 seeds (0.493 → 0.556)', m.l + 10, h - m.b - 10);
    }
  }

  // ═════════════════════════════════════════════════════════════════════════════
  // APPENDIX A1: INTERACTIVE 2D CLIPPED ACTION BALL (+/- 10 cm)
  // ═════════════════════════════════════════════════════════════════════════════
  function renderClipping(now, state) {
    const p = prepCanvas(document.getElementById('canvas-clipping'));
    if (!p) return;
    const { ctx, w, h } = p;
    ctx.clearRect(0, 0, w, h);

    const mode = state.clipMode || 'wide'; // 'wide' or 'ball'
    const elapsed = (now - state.clipTime) * 0.001;
    const prog = state.reducedMotion ? 1 : easeOutCubic(elapsed / 0.65);

    const cx = w * 0.50;
    const cy = h * 0.52;
    const r30 = Math.min(w, h) * 0.39; // 0.30 m radius
    const r10 = r30 / 3;               // 0.10 m radius / half-box

    // Outer 0.30 m ball (flat blind zone outside +/- 10 cm square)
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, r30, 0, Math.PI * 2);
    ctx.fillStyle = mode === 'wide' ? 'rgba(180, 52, 39, 0.10)' : 'rgba(223, 219, 210, 0.28)';
    ctx.fill();
    ctx.strokeStyle = mode === 'wide' ? T.failure : T.border;
    ctx.setLineDash([6, 4]);
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.setLineDash([]);

    // Unclipped [-0.10, +0.10]^2 box
    ctx.fillStyle = T.cobaltSoft;
    ctx.fillRect(cx - r10, cy - r10, r10 * 2, r10 * 2);
    ctx.strokeStyle = T.cobaltMid;
    ctx.lineWidth = 1.4;
    ctx.strokeRect(cx - r10, cy - r10, r10 * 2, r10 * 2);

    // Identifiable l2 ball rho = 0.10 m
    ctx.beginPath();
    ctx.arc(cx, cy, r10, 0, Math.PI * 2);
    ctx.fillStyle = mode === 'ball' ? 'rgba(22, 75, 154, 0.16)' : 'rgba(22, 75, 154, 0.06)';
    ctx.fill();
    ctx.strokeStyle = T.cobalt;
    ctx.lineWidth = mode === 'ball' ? 2.6 : 1.5;
    ctx.stroke();
    ctx.restore();

    // Axes crosshairs
    ctx.strokeStyle = 'rgba(82, 82, 91, 0.24)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx - r30 - 18, cy);
    ctx.lineTo(cx + r30 + 18, cy);
    ctx.moveTo(cx, cy - r30 - 18);
    ctx.lineTo(cx, cy + r30 + 18);
    ctx.stroke();

    // Animated candidate steps: overshoot outside +/-10cm in 'wide' mode, snap inside rho=0.10 in 'ball' mode
    const sampleAngs = [0.35, 0.85, 1.55, 2.35, 3.65, 4.45, 5.40, 5.90];
    const targetAng = 0.42;
    for (let i = 0; i < sampleAngs.length; i++) {
      const a = sampleAngs[i];
      const rWide = r10 * (1.45 + (i % 3) * 0.45);
      const rBall = r10 * (0.62 + (i % 3) * 0.14);
      const rCur = mode === 'wide' ? lerp(rBall, rWide, prog) : lerp(rWide, rBall, prog);
      const px = cx + Math.cos(a) * rCur;
      const py = cy - Math.sin(a) * rCur;
      const isOutside = Math.abs(px - cx) > r10 || Math.abs(py - cy) > r10;

      ctx.fillStyle = isOutside ? T.failure : T.cobalt;
      ctx.beginPath();
      ctx.arc(px, py, 4.5, 0, Math.PI * 2);
      ctx.fill();
    }

    // Example command vector: wide overshoots into blind zone vs calibrated inside 10cm
    const vecR = mode === 'wide' ? lerp(r10 * 0.88, r30 * 0.82, prog) : lerp(r30 * 0.82, r10 * 0.88, prog);
    drawArrow(ctx, cx, cy, cx + Math.cos(targetAng) * vecR, cy - Math.sin(targetAng) * vecR,
      mode === 'wide' ? T.failure : T.emerald, 2.8, 9);

    // Clear labels
    ctx.fillStyle = T.ink;
    ctx.font = `600 12.5px ${MONO}`;
    ctx.textAlign = 'center';
    ctx.fillText('ρ = 0.30 m (official ball)', cx, cy - r30 - 10);

    ctx.fillStyle = mode === 'wide' ? T.failure : T.inkMuted;
    ctx.font = `600 12px ${SANS}`;
    ctx.fillText('Clipped blind zone: ∂J/∂u = 0', cx, cy + r30 - 18);

    ctx.fillStyle = T.cobalt;
    ctx.font = `600 12px ${MONO}`;
    ctx.fillText('±10 cm', cx, cy + r10 + 16);
    ctx.fillText('ρ = 0.10 m', cx, cy + r10 * 0.56);
  }

  // ═════════════════════════════════════════════════════════════════════════════
  // APPENDIX A3: LATENCY ATTRIBUTION STACKED HORIZONTAL BARS
  // ═════════════════════════════════════════════════════════════════════════════
  function renderLatency() {
    const p = prepCanvas(document.getElementById('canvas-latency'));
    if (!p) return;
    const { ctx, w, h } = p;
    ctx.clearRect(0, 0, w, h);

    const rows = window.DECK_DATA.latencyH1;
    const m = { l: 196, r: 165, t: 40, b: 44 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;
    const maxS = 120;
    const sx = (v) => m.l + (v / maxS) * pw;
    const rowH = ph / rows.length;
    const barH = Math.min(28, rowH * 0.58);

    // Legend top
    const leg = [
      { label: 'Env + ViT-G (fixed)', col: '#C7C3B8' },
      { label: 'Forward pass (CEM rate)', col: T.cobalt },
      { label: 'Small-batch / backprop tax', col: T.failure }
    ];
    let lx = m.l;
    for (const item of leg) {
      ctx.fillStyle = item.col;
      ctx.fillRect(lx, 12, 12, 12);
      ctx.fillStyle = T.inkSecondary;
      ctx.font = `500 12px ${SANS}`;
      ctx.textAlign = 'left';
      ctx.fillText(item.label, lx + 18, 22);
      lx += ctx.measureText(item.label).width + 38;
    }

    // Vertical gridlines
    for (const xv of [0, 20, 40, 60, 80, 100, 120]) {
      const x = sx(xv);
      ctx.strokeStyle = 'rgba(223, 219, 210, 0.85)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, m.t);
      ctx.lineTo(x, h - m.b);
      ctx.stroke();
      ctx.fillStyle = T.inkMuted;
      ctx.font = `500 11px ${MONO}`;
      ctx.textAlign = 'center';
      ctx.fillText(`${xv}s`, x, h - m.b + 18);
    }

    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      const y = m.t + i * rowH + (rowH - barH) / 2;

      ctx.fillStyle = r.label.includes('Ray-GN') ? T.ink : T.inkSecondary;
      ctx.font = `${r.label.includes('Ray-GN') ? 600 : 500} 12.5px ${SANS}`;
      ctx.textAlign = 'right';
      ctx.fillText(r.label, m.l - 12, y + barH * 0.68);

      const x0 = sx(0);
      const x1 = sx(r.env);
      const x2 = sx(r.env + r.fwd);
      const x3 = sx(r.total);

      ctx.fillStyle = '#C7C3B8';
      ctx.fillRect(x0, y, x1 - x0, barH);
      ctx.fillStyle = T.cobalt;
      ctx.fillRect(x1, y, x2 - x1, barH);
      if (r.tax > 0.2) {
        ctx.fillStyle = T.failure;
        ctx.fillRect(x2, y, x3 - x2, barH);
      }

      ctx.fillStyle = r.bwdTax ? T.failure : T.ink;
      ctx.font = `600 11.5px ${MONO}`;
      ctx.textAlign = 'left';
      ctx.fillText(`${r.total.toFixed(0)}s (${r.msPerRoll} ms/roll)`, x3 + 10, y + barH * 0.68);
    }

    ctx.fillStyle = T.inkSecondary;
    ctx.font = `600 12px ${SANS}`;
    ctx.textAlign = 'center';
    ctx.fillText('In-loop episode wall time (s, RTX 8000 uncompiled fp16)', m.l + pw / 2, h - 8);
  }

  // ═════════════════════════════════════════════════════════════════════════════
  // APPENDIX A4: PROBE C DETOUR MARGIN ACROSS 22M -> 1B
  // ═════════════════════════════════════════════════════════════════════════════
  function renderProbeC() {
    const p = prepCanvas(document.getElementById('canvas-probec'));
    if (!p) return;
    const { ctx, w, h } = p;
    ctx.clearRect(0, 0, w, h);

    const pc = window.DECK_DATA.probeC;
    const m = { l: 68, r: 22, t: 46, b: 44 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;
    const minY = -0.010;
    const maxY = 0.007;
    const sy = (v) => m.t + (1 - (v - minY) / (maxY - minY)) * ph;

    // Legend
    const leg = [
      { label: 'Native dual', col: T.ink },
      { label: 'View 0 (side)', col: T.cobalt },
      { label: 'View 1 (wrist)', col: T.failure }
    ];
    let lx = m.l;
    for (const item of leg) {
      ctx.fillStyle = item.col;
      ctx.fillRect(lx, 14, 11, 11);
      ctx.fillStyle = T.inkSecondary;
      ctx.font = `500 11.5px ${SANS}`;
      ctx.textAlign = 'left';
      ctx.fillText(item.label, lx + 16, 24);
      lx += ctx.measureText(item.label).width + 32;
    }

    for (const yv of [-0.008, -0.004, 0.0, 0.004]) {
      const y = sy(yv);
      ctx.strokeStyle = yv === 0 ? T.inkSecondary : 'rgba(223, 219, 210, 0.85)';
      ctx.lineWidth = yv === 0 ? 1.4 : 1;
      ctx.beginPath();
      ctx.moveTo(m.l, y);
      ctx.lineTo(w - m.r, y);
      ctx.stroke();
      ctx.fillStyle = T.inkMuted;
      ctx.font = `500 10.5px ${MONO}`;
      ctx.textAlign = 'right';
      ctx.fillText(yv.toFixed(3), m.l - 8, y + 4);
    }

    const groupW = pw / 4;
    const barW = Math.min(26, groupW * 0.24);
    const yZero = sy(0);

    for (let i = 0; i < 4; i++) {
      const gx = m.l + (i + 0.5) * groupW;
      ctx.fillStyle = T.ink;
      ctx.font = `600 12px ${MONO}`;
      ctx.textAlign = 'center';
      ctx.fillText(pc.scales[i], gx, h - m.b + 20);

      const vals = [pc.native[i], pc.view0[i], pc.view1[i]];
      const cols = [T.ink, T.cobalt, T.failure];
      for (let j = 0; j < 3; j++) {
        const bx = gx + (j - 1) * (barW + 4) - barW / 2;
        const yv = sy(vals[j]);
        const top = Math.min(yZero, yv);
        const bh = Math.abs(yv - yZero);
        ctx.fillStyle = cols[j];
        ctx.fillRect(bx, top, barW, bh);
      }
    }

    // Callout annotations
    ctx.fillStyle = T.cobalt;
    ctx.font = `600 11.5px ${MONO}`;
    ctx.textAlign = 'center';
    ctx.fillText('+0.0052 (2/2 detours)', m.l + 2.5 * groupW, sy(0.00519) - 8);

    ctx.fillStyle = T.failure;
    ctx.fillText('Native −0.0055 (V1 −0.0087)', m.l + 3.32 * groupW, sy(-0.00874) + 14);
  }

  window.DECK_SCENES = {
    render(now, state) {
      if (state.appendixOpen) {
        if (state.appendixTab === 'a1') renderClipping(now, state);
        if (state.appendixTab === 'a3') renderLatency();
        if (state.appendixTab === 'a4') renderProbeC();
        return;
      }
      switch (state.slide) {
        case 0: renderHero(now, state); break;
        case 1: renderBottleneck(now, state); break;
        case 2: renderRayGN(now, state); break;
        case 3:
          renderPareto(now, state);
          renderObjectReach(now, state);
          break;
        case 4:
          renderProbeB(now, state);
          renderObstacle(now, state);
          break;
        default: break;
      }
    }
  };
})();
