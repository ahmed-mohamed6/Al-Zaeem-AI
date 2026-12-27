/**
 * Real-time talking-photo Canvas 2D engine for Adel Mesh Tamam.
 *
 * Calibrated directly to AdelMeshTamam.jpeg (261x246):
 *   - Lip crease: left (0.305, 0.700) -> center (0.425, 0.680) -> right (0.545, 0.652), angle -11.3 deg
 *   - Left eye:  (0.285, 0.425)  |  Right eye: (0.535, 0.388)
 *
 * Drives smooth lower-jaw/chin articulation, shaded mouth interior, head nod/tilt,
 * natural eye blinks, and a 64-bar radial voice spectrum synced to Web Audio AnalyserNode.
 */

const EMOTION_PALETTES = {
  friendly: { primary: "#38bdf8", secondary: "#818cf8", glow: "rgba(56, 189, 248, 0.42)" },
  warm: { primary: "#fb7185", secondary: "#fbbf24", glow: "rgba(251, 113, 133, 0.40)" },
  happy: { primary: "#fbbf24", secondary: "#34d399", glow: "rgba(251, 191, 36, 0.42)" },
  excited: { primary: "#f59e0b", secondary: "#f472b6", glow: "rgba(245, 158, 11, 0.48)" },
  confident: { primary: "#818cf8", secondary: "#38bdf8", glow: "rgba(129, 140, 248, 0.44)" },
  calm: { primary: "#34d399", secondary: "#38bdf8", glow: "rgba(52, 211, 153, 0.38)" },
  empathetic: { primary: "#f472b6", secondary: "#a78bfa", glow: "rgba(244, 114, 182, 0.40)" },
  curious: { primary: "#22d3ee", secondary: "#a78bfa", glow: "rgba(34, 211, 238, 0.42)" },
  serious: { primary: "#94a3b8", secondary: "#6366f1", glow: "rgba(148, 163, 184, 0.36)" },
  surprised: { primary: "#facc15", secondary: "#38bdf8", glow: "rgba(250, 204, 21, 0.45)" },
  listening: { primary: "#fb7185", secondary: "#f43f5e", glow: "rgba(251, 113, 133, 0.48)" },
  thinking: { primary: "#fbbf24", secondary: "#818cf8", glow: "rgba(251, 191, 36, 0.40)" },
};

// Calibrated normalized landmarks on AdelMeshTamam.jpeg (261x246)
const LANDMARKS = {
  mouthLeft: { x: 0.305, y: 0.700 },
  mouthCenter: { x: 0.425, y: 0.678 },
  mouthRight: { x: 0.548, y: 0.651 },
  mouthAngle: -0.197, // radians (~ -11.3 deg)
  mouthWidth: 0.246,
  leftEye: { x: 0.285, y: 0.424, rx: 0.056, ry: 0.025, angle: -0.14 },
  rightEye: { x: 0.535, y: 0.388, rx: 0.062, ry: 0.026, angle: -0.12 },
};

export class AdelTalkingAvatar {
  constructor(canvas, getMetricsFn) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.getMetrics = getMetricsFn;

    this.stage = "idle"; // idle | listening | transcribing | thinking | speaking
    this.emotion = "friendly";
    this.micLevel = 0;
    this.expressiveness = 1.1;

    this.mouthOpen = 0;
    this.mouthWidthMod = 0;
    this.smoothEnergy = 0;
    this.previewUntil = 0;

    // Blink state
    this.nextBlinkAt = performance.now() + 2600;
    this.blinkProgress = 0;

    // Offscreen prepared portrait layers (512x512 face coordinates)
    this.faceSize = 512;
    this.imageLoaded = false;
    this.baseCanvas = null;
    this.jawCanvas = null;
    this.imgDrawRect = { x: 0, y: 0, w: 512, h: 512 };

    this._rafId = null;
    this._loadAvatar("/api/avatar");
  }

  _loadAvatar(url) {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      this._prepareFaceLayers(img);
      this.imageLoaded = true;
    };
    img.onerror = () => {
      this.imageLoaded = false;
    };
    img.src = url;
  }

  /**
   * Build crisp hi-res base portrait + feathered lower-jaw patch from AdelMeshTamam.jpeg.
   */
  _prepareFaceLayers(img) {
    const S = this.faceSize;
    const base = document.createElement("canvas");
    base.width = S;
    base.height = S;
    const bctx = base.getContext("2d");

    // Cover-fit image slightly zoomed to center Adel's face inside the circular frame
    const scale = Math.max(S / img.naturalWidth, S / img.naturalHeight) * 1.06;
    const dw = img.naturalWidth * scale;
    const dh = img.naturalHeight * scale;
    const dx = (S - dw) * 0.42;
    const dy = (S - dh) * 0.44;
    this.imgDrawRect = { x: dx, y: dy, w: dw, h: dh };

    bctx.imageSmoothingEnabled = true;
    bctx.imageSmoothingQuality = "high";
    bctx.drawImage(img, dx, dy, dw, dh);
    this.baseCanvas = base;

    // Convert normalized photo coordinate -> 512x512 face canvas coordinate
    const pt = (nx, ny) => ({
      x: dx + nx * dw,
      y: dy + ny * dh,
    });

    // Build feathered alpha mask covering the lower lip, chin, and lower jaw contour
    const mask = document.createElement("canvas");
    mask.width = S;
    mask.height = S;
    const mctx = mask.getContext("2d");

    const mL = pt(0.275, 0.706);
    const mC = pt(0.425, 0.680);
    const mR = pt(0.568, 0.646);
    const cheekR = pt(0.615, 0.742);
    const chinR = pt(0.548, 0.858);
    const chinB = pt(0.398, 0.892);
    const chinL = pt(0.268, 0.822);

    // Draw soft feathered jaw body
    mctx.save();
    mctx.filter = "blur(6px)";
    mctx.fillStyle = "#ffffff";
    mctx.beginPath();
    mctx.moveTo(mL.x, mL.y);
    mctx.quadraticCurveTo(mC.x, mC.y + 2, mR.x, mR.y);
    mctx.quadraticCurveTo(cheekR.x, cheekR.y, chinR.x, chinR.y);
    mctx.quadraticCurveTo(chinB.x, chinB.y + 8, chinL.x, chinL.y);
    mctx.closePath();
    mctx.fill();
    mctx.restore();

    // Reinforce crisp upper edge along the lower lip seam (so mouth opens sharply)
    mctx.save();
    mctx.filter = "blur(1.6px)";
    mctx.fillStyle = "#ffffff";
    mctx.beginPath();
    mctx.moveTo(mL.x + 8, mL.y + 1);
    mctx.quadraticCurveTo(mC.x, mC.y + 1, mR.x - 6, mR.y + 1);
    mctx.lineTo(mR.x - 10, mR.y + 26);
    mctx.quadraticCurveTo(mC.x, mC.y + 34, mL.x + 12, mL.y + 26);
    mctx.closePath();
    mctx.fill();
    mctx.restore();

    // Clip above the lip line cleanly so the upper lip stays anchored on the base face
    mctx.save();
    mctx.globalCompositeOperation = "destination-out";
    mctx.filter = "blur(1.4px)";
    mctx.fillStyle = "#000000";
    mctx.beginPath();
    mctx.moveTo(0, 0);
    mctx.lineTo(S, 0);
    mctx.lineTo(S, mR.y - 2);
    mctx.lineTo(mR.x + 12, mR.y - 2);
    mctx.quadraticCurveTo(mC.x, mC.y - 2, mL.x - 10, mL.y - 1);
    mctx.lineTo(0, mL.y + 4);
    mctx.closePath();
    mctx.fill();
    mctx.restore();

    // Composite base portrait through the jaw mask
    const jaw = document.createElement("canvas");
    jaw.width = S;
    jaw.height = S;
    const jctx = jaw.getContext("2d");
    jctx.drawImage(mask, 0, 0);
    jctx.globalCompositeOperation = "source-in";
    jctx.drawImage(base, 0, 0);
    this.jawCanvas = jaw;
  }

  _facePt(nx, ny) {
    const r = this.imgDrawRect;
    return { x: r.x + nx * r.w, y: r.y + ny * r.h };
  }

  setStage(stage) {
    this.stage = stage || "idle";
  }

  setEmotion(tag) {
    if (!tag) return;
    const key = String(tag).toLowerCase().trim();
    this.emotion = EMOTION_PALETTES[key] ? key : "friendly";
  }

  setMicLevel(level) {
    this.micLevel = Math.max(0, Math.min(1, level || 0));
  }

  setExpressiveness(val) {
    this.expressiveness = Math.max(0.4, Math.min(1.8, Number(val) || 1.1));
  }

  triggerPreview(durationMs = 2600) {
    this.previewUntil = performance.now() + durationMs;
  }

  start() {
    if (this._rafId !== null) return;
    const tick = (now) => {
      this._render(now);
      this._rafId = requestAnimationFrame(tick);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  stop() {
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }

  _activePalette() {
    if (this.stage === "listening") return EMOTION_PALETTES.listening;
    if (this.stage === "thinking" || this.stage === "transcribing") {
      return EMOTION_PALETTES.thinking;
    }
    return EMOTION_PALETTES[this.emotion] || EMOTION_PALETTES.friendly;
  }

  _updateBlink(now) {
    if (now >= this.nextBlinkAt) {
      const elapsed = now - this.nextBlinkAt;
      const blinkDuration = 150;
      if (elapsed < blinkDuration) {
        this.blinkProgress = Math.sin((elapsed / blinkDuration) * Math.PI);
      } else {
        this.blinkProgress = 0;
        this.nextBlinkAt = now + 2900 + Math.random() * 3400;
      }
    } else {
      this.blinkProgress = 0;
    }
  }

  _render(now) {
    const canvas = this.canvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = canvas.clientWidth || 248;
    const cssH = canvas.clientHeight || 248;
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);

    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, cssW, cssH);

    const cx = cssW / 2;
    const cy = cssH / 2;
    const portraitRadius = Math.min(cssW, cssH) * 0.355;
    const palette = this._activePalette();

    const metrics = this.getMetrics ? this.getMetrics() : { active: false, rms: 0, speechEnergy: 0, freqBins: null };
    const isPreview = now < this.previewUntil;
    const isSpeaking = metrics.active || isPreview;

    let targetMouth = 0;
    let targetWidth = 0;
    if (isPreview) {
      const t = now * 0.011;
      const syllable = Math.max(0, Math.sin(t) * 0.55 + Math.sin(t * 2.3 + 0.7) * 0.35 + 0.25);
      targetMouth = Math.min(1, syllable * 0.85 * this.expressiveness);
      targetWidth = Math.sin(t * 1.4) * 0.14;
    } else if (metrics.active) {
      // Combine RMS + mid-band speech formants for lively syllable-accurate mouth opening
      const raw = Math.min(1, metrics.speechEnergy * 1.75 + metrics.rms * 1.45);
      // Slight cadence flutter prevents static mouth hold during sustained vowels
      const cadence = 0.88 + 0.12 * Math.sin(now * 0.028);
      targetMouth = Math.min(1, Math.pow(raw, 0.78) * cadence * this.expressiveness);
      targetWidth = (metrics.highRatio - 0.35) * 0.28;
    }

    // Fast attack, natural organic release
    const attack = targetMouth > this.mouthOpen ? 0.44 : 0.22;
    this.mouthOpen += (targetMouth - this.mouthOpen) * attack;
    if (this.mouthOpen < 0.004) this.mouthOpen = 0;

    this.mouthWidthMod += (targetWidth - this.mouthWidthMod) * 0.22;

    const frameEnergy = isSpeaking
      ? Math.max(this.mouthOpen, metrics.rms || 0)
      : this.stage === "listening"
        ? this.micLevel
        : 0;
    this.smoothEnergy += (frameEnergy - this.smoothEnergy) * 0.16;

    this._updateBlink(now);

    // 1. Ambient outer glow
    const glowR = portraitRadius * (1.36 + this.smoothEnergy * 0.16);
    const glowGrad = ctx.createRadialGradient(cx, cy, portraitRadius * 0.65, cx, cy, glowR);
    glowGrad.addColorStop(0, palette.glow);
    glowGrad.addColorStop(0.65, "rgba(15, 23, 42, 0.15)");
    glowGrad.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = glowGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, glowR, 0, Math.PI * 2);
    ctx.fill();

    // 2. Radial 64-bar studio waveform ring
    const bars = 64;
    const innerRingR = portraitRadius + 7;
    const maxBarLen = Math.min(cssW, cssH) * 0.105;
    const rotOffset = now * (this.stage === "thinking" || this.stage === "transcribing" ? 0.0016 : 0.00025);

    ctx.lineCap = "round";
    for (let i = 0; i < bars; i++) {
      const angle = (i / bars) * Math.PI * 2 + rotOffset;
      let mag = 0.08 + 0.04 * Math.sin(now * 0.0025 + i * 0.45);

      if (isSpeaking && metrics.freqBins && metrics.freqBins.length) {
        const binIdx = Math.floor((i % (bars / 2)) * (metrics.freqBins.length / (bars / 2)) * 0.72);
        const val = (metrics.freqBins[binIdx] || 0) / 255;
        mag = Math.max(0.1, val * (0.85 + this.mouthOpen * 0.4));
      } else if (isPreview) {
        mag = 0.18 + 0.72 * Math.abs(Math.sin(now * 0.009 + i * 0.35)) * Math.max(0.25, this.mouthOpen);
      } else if (this.stage === "listening") {
        const wave = 0.55 + 0.45 * Math.sin(now * 0.012 + i * 0.55);
        mag = 0.12 + this.micLevel * 0.95 * wave;
      } else if (this.stage === "thinking" || this.stage === "transcribing") {
        const sweep = (Math.sin(i * 0.2 - now * 0.0065) + 1) * 0.5;
        mag = 0.14 + sweep * 0.52;
      }

      const barLen = Math.max(3, mag * maxBarLen);
      const x1 = cx + Math.cos(angle) * innerRingR;
      const y1 = cy + Math.sin(angle) * innerRingR;
      const x2 = cx + Math.cos(angle) * (innerRingR + barLen);
      const y2 = cy + Math.sin(angle) * (innerRingR + barLen);

      ctx.strokeStyle = i % 2 === 0 ? palette.primary : palette.secondary;
      ctx.globalAlpha = 0.25 + mag * 0.72;
      ctx.lineWidth = Math.max(1.8, cssW * 0.0095);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // 3. Circular portrait frame with live talking Adel Mesh Tamam
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, portraitRadius, 0, Math.PI * 2);
    ctx.clip();

    // Subtle dark backing inside frame
    ctx.fillStyle = "#111827";
    ctx.fillRect(cx - portraitRadius, cy - portraitRadius, portraitRadius * 2, portraitRadius * 2);

    if (this.imageLoaded && this.baseCanvas) {
      // Natural idle breathing + speech-driven head bob & tilt
      const idleBreath = Math.sin(now * 0.0021) * 0.007;
      const speechNod = isSpeaking ? Math.sin(now * 0.013) * this.mouthOpen * 2.8 : 0;
      const speechTilt = isSpeaking
        ? Math.sin(now * 0.0068) * (0.018 + this.mouthOpen * 0.032)
        : Math.sin(now * 0.0014) * 0.008;
      const pulseScale = 1.0 + idleBreath + this.mouthOpen * 0.022;

      const drawDim = portraitRadius * 2;
      const faceScale = drawDim / this.faceSize;

      ctx.save();
      ctx.translate(cx, cy + speechNod);
      ctx.rotate(speechTilt);
      ctx.scale(pulseScale, pulseScale);
      ctx.translate(-drawDim / 2, -drawDim / 2);

      // Layer A: Base portrait
      ctx.drawImage(this.baseCanvas, 0, 0, drawDim, drawDim);

      // Layer B: Animated talking mouth cavity + articulated lower jaw
      if (this.mouthOpen > 0.012 && this.jawCanvas) {
        const openAmt = Math.min(1.15, this.mouthOpen);
        const mCenter = this._facePt(LANDMARKS.mouthCenter.x, LANDMARKS.mouthCenter.y);
        const mcX = mCenter.x * faceScale;
        const mcY = mCenter.y * faceScale;
        const mW = LANDMARKS.mouthWidth * this.imgDrawRect.w * faceScale * (0.94 + this.mouthWidthMod);
        const jawDropPx = openAmt * (drawDim * 0.056);

        // Draw realistic dark shaded mouth interior aligned along Adel's lip angle
        ctx.save();
        ctx.translate(mcX, mcY + jawDropPx * 0.42);
        ctx.rotate(LANDMARKS.mouthAngle);

        const rx = mW * 0.47;
        const ry = Math.max(1.5, jawDropPx * 0.58);

        // Soft outer lip-corner shadow
        const outerGrad = ctx.createRadialGradient(0, 0, ry * 0.2, 0, 0, rx * 1.08);
        outerGrad.addColorStop(0, "#1c090d");
        outerGrad.addColorStop(0.72, "#2f0f15");
        outerGrad.addColorStop(1, "rgba(75, 32, 34, 0)");
        ctx.fillStyle = outerGrad;
        ctx.beginPath();
        ctx.ellipse(0, 0, rx * 1.05, ry * 1.18, 0, 0, Math.PI * 2);
        ctx.fill();

        // Crisp inner oral cavity
        const cavityGrad = ctx.createLinearGradient(0, -ry, 0, ry);
        cavityGrad.addColorStop(0, "#160609");
        cavityGrad.addColorStop(0.55, "#2b0d13");
        cavityGrad.addColorStop(1, "#4c1b23");
        ctx.fillStyle = cavityGrad;
        ctx.beginPath();
        ctx.ellipse(0, 0, rx * 0.9, ry * 0.92, 0, 0, Math.PI * 2);
        ctx.fill();

        // Subtle warm tongue hint on wider vowel openings
        if (openAmt > 0.35) {
          ctx.fillStyle = `rgba(148, 58, 66, ${Math.min(0.65, (openAmt - 0.3) * 0.9)})`;
          ctx.beginPath();
          ctx.ellipse(0, ry * 0.48, rx * 0.56, ry * 0.44, 0, Math.PI, Math.PI * 2);
          ctx.fill();
        }

        // Subtle upper-teeth glint tucked just below the upper lip
        if (openAmt > 0.22) {
          ctx.fillStyle = `rgba(236, 226, 218, ${Math.min(0.68, (openAmt - 0.18) * 0.85)})`;
          ctx.beginPath();
          ctx.ellipse(0, -ry * 0.58, rx * 0.54, Math.min(ry * 0.34, 3.2), 0, 0, Math.PI);
          ctx.fill();
        }
        ctx.restore();

        // Layer C: Displaced feathered lower-lip & chin patch moving down along the jaw axis
        const normalAngle = LANDMARKS.mouthAngle + Math.PI / 2;
        const shiftX = Math.cos(normalAngle) * jawDropPx;
        const shiftY = Math.sin(normalAngle) * jawDropPx;

        ctx.save();
        ctx.translate(shiftX, shiftY);
        ctx.drawImage(this.jawCanvas, 0, 0, drawDim, drawDim);
        ctx.restore();
      }

      // Layer D: Subtle periodic natural eye blink
      if (this.blinkProgress > 0.04) {
        const alpha = this.blinkProgress * 0.88;
        for (const eye of [LANDMARKS.leftEye, LANDMARKS.rightEye]) {
          const ep = this._facePt(eye.x, eye.y);
          ctx.save();
          ctx.translate(ep.x * faceScale, ep.y * faceScale);
          ctx.rotate(eye.angle);
          const rx = eye.rx * this.imgDrawRect.w * faceScale;
          const ry = eye.ry * this.imgDrawRect.h * faceScale * this.blinkProgress;
          const lidGrad = ctx.createRadialGradient(0, -ry * 0.2, 1, 0, 0, rx * 1.15);
          lidGrad.addColorStop(0, `rgba(176, 133, 122, ${alpha})`);
          lidGrad.addColorStop(0.75, `rgba(156, 113, 104, ${alpha * 0.85})`);
          lidGrad.addColorStop(1, "rgba(156, 113, 104, 0)");
          ctx.fillStyle = lidGrad;
          ctx.beginPath();
          ctx.ellipse(0, 0, rx, Math.max(1.5, ry * 1.15), 0, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }

      ctx.restore();
    } else {
      // Fallback monogram if image hasn't loaded yet
      ctx.fillStyle = "#e2e8f0";
      ctx.font = `700 ${Math.round(portraitRadius * 0.45)}px Inter, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("AMT", cx, cy);
    }

    // Subtle glass bezel inner vignette
    const bezelGrad = ctx.createRadialGradient(
      cx,
      cy - portraitRadius * 0.15,
      portraitRadius * 0.72,
      cx,
      cy,
      portraitRadius
    );
    bezelGrad.addColorStop(0, "rgba(0, 0, 0, 0)");
    bezelGrad.addColorStop(1, "rgba(7, 9, 16, 0.36)");
    ctx.fillStyle = bezelGrad;
    ctx.fillRect(cx - portraitRadius, cy - portraitRadius, portraitRadius * 2, portraitRadius * 2);
    ctx.restore();

    // 4. Crisp luminous ring around Adel's portrait
    const ringGrad = ctx.createLinearGradient(
      cx - portraitRadius,
      cy - portraitRadius,
      cx + portraitRadius,
      cy + portraitRadius
    );
    ringGrad.addColorStop(0, palette.primary);
    ringGrad.addColorStop(1, palette.secondary);

    ctx.strokeStyle = ringGrad;
    ctx.lineWidth = isSpeaking ? 3.2 : 2.2;
    ctx.beginPath();
    ctx.arc(cx, cy, portraitRadius + 1, 0, Math.PI * 2);
    ctx.stroke();

    ctx.restore();
  }
}
