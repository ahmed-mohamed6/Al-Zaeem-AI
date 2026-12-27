/**
 * Real-time Web Audio engine for Adel Mesh Tamam:
 *  - Gapless 24 kHz PCM_S16LE streaming playback through a shared AnalyserNode
 *  - Replay WAV/MP3 playback through the exact same AnalyserNode (so Adel talks on replay!)
 *  - Browser microphone capture to clean 16 kHz mono WAV (Push-to-Talk + Hands-Free VAD)
 */

const TARGET_MIC_SR = 16000;

function downsampleFloat32(buffer, inputRate, outputRate) {
  if (inputRate === outputRate) return buffer;
  const ratio = inputRate / outputRate;
  const outLength = Math.max(1, Math.round(buffer.length / ratio));
  const result = new Float32Array(outLength);
  let offsetResult = 0;
  let offsetBuffer = 0;
  while (offsetResult < outLength) {
    const nextOffsetBuffer = Math.min(
      buffer.length,
      Math.round((offsetResult + 1) * ratio)
    );
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer; i++) {
      accum += buffer[i];
      count++;
    }
    result[offsetResult] = count > 0 ? accum / count : 0;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }
  return result;
}

function encodeWav16k(floatChunks, inputRate) {
  let totalLen = 0;
  for (const chunk of floatChunks) totalLen += chunk.length;
  const merged = new Float32Array(totalLen);
  let pos = 0;
  for (const chunk of floatChunks) {
    merged.set(chunk, pos);
    pos += chunk.length;
  }

  const samples = downsampleFloat32(merged, inputRate, TARGET_MIC_SR);
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM header size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, TARGET_MIC_SR, true);
  view.setUint32(28, TARGET_MIC_SR * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let idx = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(idx, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    idx += 2;
  }
  return {
    wavBytes: new Uint8Array(buffer),
    durationSeconds: samples.length / TARGET_MIC_SR,
  };
}

export class StudioAudioEngine {
  constructor({ onPlaybackChange, onMicLevel, onVadUtterance, onVadStateChange } = {}) {
    this.onPlaybackChange = onPlaybackChange || (() => {});
    this.onMicLevel = onMicLevel || (() => {});
    this.onVadUtterance = onVadUtterance || (() => {});
    this.onVadStateChange = onVadStateChange || (() => {});

    this.ctx = null;
    this.gainNode = null;
    this.analyser = null;
    this._timeData = null;
    this._freqData = null;

    // Output stream scheduler
    this._streamSampleRate = 24000;
    this._nextPlayTime = 0;
    this._activeSources = new Set();
    this._isPlaying = false;
    this._lastPlaybackEndAt = 0;

    // Mic recording state (shared between Push-to-Talk & Hands-Free)
    this._micStream = null;
    this._micSource = null;
    this._micProcessor = null;
    this._micMuteGain = null;
    this._micMode = null; // null | "ptt" | "handsfree"
    this._pttChunks = [];
    this._pttStartedAt = 0;

    // Hands-Free VAD config & buffers
    this.vadThreshold = 0.015;
    this.vadSilenceDuration = 1.2;
    this._vadSpeaking = false;
    this._vadPreRoll = [];
    this._vadChunks = [];
    this._vadSpeechSec = 0;
    this._vadSilentSec = 0;
    this._vadPaused = false;
  }

  ensureContext() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx();
      this.gainNode = this.ctx.createGain();
      this.gainNode.gain.value = 1.0;

      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 256;
      this.analyser.smoothingTimeConstant = 0.68;

      this.gainNode.connect(this.analyser);
      this.analyser.connect(this.ctx.destination);

      this._timeData = new Uint8Array(this.analyser.fftSize);
      this._freqData = new Uint8Array(this.analyser.frequencyBinCount);
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  get isPlaying() {
    return this._isPlaying;
  }

  _setPlaying(val) {
    if (this._isPlaying !== val) {
      this._isPlaying = val;
      if (!val) {
        this._lastPlaybackEndAt = performance.now();
      }
      this.onPlaybackChange(val);
    }
  }

  beginPcmStream(sampleRate = 24000) {
    const ctx = this.ensureContext();
    this._streamSampleRate = sampleRate || 24000;
    this._nextPlayTime = Math.max(ctx.currentTime + 0.035, this._nextPlayTime);
  }

  pushPcmChunk(arrayBuffer) {
    if (!arrayBuffer || arrayBuffer.byteLength < 2) return;
    const ctx = this.ensureContext();
    const usableBytes = arrayBuffer.byteLength - (arrayBuffer.byteLength % 2);
    const int16 = new Int16Array(arrayBuffer, 0, usableBytes / 2);
    if (int16.length === 0) return;

    const float32 = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) {
      float32[i] = int16[i] / 32768.0;
    }

    const audioBuf = ctx.createBuffer(1, float32.length, this._streamSampleRate);
    audioBuf.copyToChannel(float32, 0);

    const src = ctx.createBufferSource();
    src.buffer = audioBuf;
    src.connect(this.gainNode);

    const now = ctx.currentTime;
    const startAt = Math.max(now + 0.015, this._nextPlayTime);
    this._nextPlayTime = startAt + audioBuf.duration;

    this._activeSources.add(src);
    this._setPlaying(true);

    src.onended = () => {
      this._activeSources.delete(src);
      if (this._activeSources.size === 0) {
        this._setPlaying(false);
      }
    };

    src.start(startAt);
  }

  async playAudioUrl(url) {
    this.stopPlayback();
    const ctx = this.ensureContext();
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`Audio fetch failed (${resp.status})`);
    }
    const raw = await resp.arrayBuffer();
    const decoded = await ctx.decodeAudioData(raw.slice(0));

    return new Promise((resolve) => {
      const src = ctx.createBufferSource();
      src.buffer = decoded;
      src.connect(this.gainNode);
      this._activeSources.add(src);
      this._setPlaying(true);

      src.onended = () => {
        this._activeSources.delete(src);
        if (this._activeSources.size === 0) {
          this._setPlaying(false);
        }
        resolve();
      };
      src.start(0);
    });
  }

  stopPlayback() {
    for (const src of this._activeSources) {
      try {
        src.onended = null;
        src.stop();
        src.disconnect();
      } catch {
        // ignore already-stopped sources
      }
    }
    this._activeSources.clear();
    if (this.ctx) {
      this._nextPlayTime = this.ctx.currentTime;
    }
    this._setPlaying(false);
  }

  /**
   * Real-time audio metrics sampled at 60 FPS for the Adel talking avatar.
   */
  getOutputMetrics() {
    if (!this.analyser || !this._isPlaying) {
      return { active: false, rms: 0, speechEnergy: 0, highRatio: 0.35, freqBins: null };
    }
    this.analyser.getByteTimeDomainData(this._timeData);
    this.analyser.getByteFrequencyData(this._freqData);

    let sumSq = 0;
    for (let i = 0; i < this._timeData.length; i++) {
      const v = (this._timeData[i] - 128) / 128;
      sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / this._timeData.length);

    // Vocal formant band (~200Hz - 3200Hz)
    let speechSum = 0;
    let highSum = 0;
    const len = this._freqData.length;
    const speechStart = 2;
    const speechEnd = Math.min(len, 28);
    for (let i = speechStart; i < speechEnd; i++) {
      speechSum += this._freqData[i];
    }
    for (let i = Math.min(len, 18); i < Math.min(len, 52); i++) {
      highSum += this._freqData[i];
    }
    const speechEnergy = speechSum / ((speechEnd - speechStart) * 255);
    const highEnergy = highSum / (Math.max(1, Math.min(len, 52) - Math.min(len, 18)) * 255);
    const highRatio = speechEnergy > 0.02 ? highEnergy / (speechEnergy + 0.05) : 0.35;

    return {
      active: true,
      rms,
      speechEnergy,
      highRatio,
      freqBins: this._freqData,
    };
  }

  // ==================== Microphone Capture ====================

  async _openMicGraph(mode) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Microphone API is unavailable in this browser context.");
    }
    const ctx = this.ensureContext();
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });

    const source = ctx.createMediaStreamSource(stream);
    const processor = ctx.createScriptProcessor(2048, 1, 1);
    // Connect through silent gain node so ScriptProcessor fires without mic feedback
    const muteGain = ctx.createGain();
    muteGain.gain.value = 0;

    source.connect(processor);
    processor.connect(muteGain);
    muteGain.connect(ctx.destination);

    this._micStream = stream;
    this._micSource = source;
    this._micProcessor = processor;
    this._micMuteGain = muteGain;
    this._micMode = mode;

    const frameSec = 2048 / ctx.sampleRate;

    processor.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0);
      let sumSq = 0;
      for (let i = 0; i < input.length; i++) {
        sumSq += input[i] * input[i];
      }
      const rms = Math.sqrt(sumSq / input.length);
      const normLevel = Math.min(1, rms * 10);
      this.onMicLevel(normLevel);

      if (this._micMode === "ptt") {
        this._pttChunks.push(new Float32Array(input));
        return;
      }

      if (this._micMode === "handsfree") {
        // Ignore speaker playback + 380ms post-speech echo cooldown
        const echoCooldown = performance.now() - this._lastPlaybackEndAt < 380;
        if (this._vadPaused || this._isPlaying || echoCooldown) {
          this._vadSpeaking = false;
          this._vadChunks = [];
          this._vadSpeechSec = 0;
          this._vadSilentSec = 0;
          return;
        }

        const copy = new Float32Array(input);
        const maxPreRollFrames = Math.max(2, Math.round(0.35 / frameSec));

        if (!this._vadSpeaking) {
          this._vadPreRoll.push(copy);
          if (this._vadPreRoll.length > maxPreRollFrames) {
            this._vadPreRoll.shift();
          }
          if (rms >= this.vadThreshold) {
            this._vadSpeaking = true;
            this._vadChunks = [...this._vadPreRoll];
            this._vadPreRoll = [];
            this._vadSpeechSec = frameSec;
            this._vadSilentSec = 0;
            this.onVadStateChange("speech");
          }
        } else {
          this._vadChunks.push(copy);
          if (rms >= this.vadThreshold * 0.78) {
            this._vadSpeechSec += frameSec;
            this._vadSilentSec = 0;
          } else {
            this._vadSilentSec += frameSec;
          }

          const totalCapturedSec = this._vadChunks.length * frameSec;
          const hitSilence =
            this._vadSilentSec >= this.vadSilenceDuration && this._vadSpeechSec >= 0.25;
          const hitMax = totalCapturedSec >= 35;

          if (hitSilence || hitMax) {
            const chunks = this._vadChunks;
            this._vadSpeaking = false;
            this._vadChunks = [];
            this._vadSpeechSec = 0;
            this._vadSilentSec = 0;
            this.onVadStateChange("listening");

            const { wavBytes, durationSeconds } = encodeWav16k(chunks, ctx.sampleRate);
            if (durationSeconds >= 0.3) {
              this.onVadUtterance(wavBytes, durationSeconds);
            }
          }
        }
      }
    };
  }

  _closeMicGraph() {
    this._micMode = null;
    if (this._micProcessor) {
      this._micProcessor.onaudioprocess = null;
      try {
        this._micProcessor.disconnect();
      } catch {
        // ignore
      }
      this._micProcessor = null;
    }
    if (this._micSource) {
      try {
        this._micSource.disconnect();
      } catch {
        // ignore
      }
      this._micSource = null;
    }
    if (this._micMuteGain) {
      try {
        this._micMuteGain.disconnect();
      } catch {
        // ignore
      }
      this._micMuteGain = null;
    }
    if (this._micStream) {
      for (const track of this._micStream.getTracks()) track.stop();
      this._micStream = null;
    }
    this.onMicLevel(0);
  }

  get isRecordingPtt() {
    return this._micMode === "ptt";
  }

  get isHandsFreeActive() {
    return this._micMode === "handsfree";
  }

  async startPushToTalk() {
    if (this._micMode === "handsfree") {
      this.stopHandsFree();
    }
    this._pttChunks = [];
    this._pttStartedAt = performance.now();
    await this._openMicGraph("ptt");
  }

  stopPushToTalk({ cancel = false } = {}) {
    if (this._micMode !== "ptt") return null;
    const sampleRate = this.ctx ? this.ctx.sampleRate : 48000;
    const chunks = this._pttChunks;
    this._pttChunks = [];
    this._closeMicGraph();

    if (cancel || chunks.length === 0) return null;
    const encoded = encodeWav16k(chunks, sampleRate);
    if (encoded.durationSeconds < 0.18) return null;
    return encoded;
  }

  async startHandsFree({ threshold, silenceDuration } = {}) {
    if (this._micMode === "ptt") {
      this.stopPushToTalk({ cancel: true });
    }
    if (threshold !== undefined) this.vadThreshold = threshold;
    if (silenceDuration !== undefined) this.vadSilenceDuration = silenceDuration;

    this._vadSpeaking = false;
    this._vadPreRoll = [];
    this._vadChunks = [];
    this._vadSpeechSec = 0;
    this._vadSilentSec = 0;
    this._vadPaused = false;

    await this._openMicGraph("handsfree");
    this.onVadStateChange("listening");
  }

  setHandsFreePaused(paused) {
    this._vadPaused = Boolean(paused);
  }

  stopHandsFree() {
    if (this._micMode !== "handsfree") return;
    this._vadSpeaking = false;
    this._vadPreRoll = [];
    this._vadChunks = [];
    this._closeMicGraph();
    this.onVadStateChange("off");
  }
}
