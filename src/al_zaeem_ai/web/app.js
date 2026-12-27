/**
 * Main client application controller for Adel Mesh Tamam Voice AI Studio.
 */

import { StudioAudioEngine } from "/static/audio-engine.js";
import { AdelTalkingAvatar } from "/static/avatar.js";

const ARABIC_RE = /[\u0600-\u06FF]/;

const state = {
  ws: null,
  wsConnected: false,
  reconnectTimer: null,
  pingTimer: null,

  threads: [],
  activeThreadId: "default",
  messages: [],

  config: {
    llm_provider: "openrouter",
    openrouter_model: "nvidia/nemotron-3.5-lightning:free",
    ollama_model: "qwen3.5:4b",
    openrouter_configured: false,
    voice_enabled: true,
    language: "auto",
    show_fish_tags: true,
    tts_speed: 1.0,
    tts_available: true,
    hands_free_silence_duration: 1.2,
    hands_free_silence_threshold: 0.015,
  },

  serverStage: "idle", // idle | transcribing | thinking | speaking
  turnInFlight: false,
  streamReceivedAudio: false,
  streamingAssistantEl: null,
  streamingTextBuf: "",
  streamingEmotion: null,

  pttTimerInterval: null,
  pttStartedAt: 0,
  spaceHeld: false,
};

// DOM References
const el = {
  sidebar: document.getElementById("sidebar"),
  openSidebarBtn: document.getElementById("openSidebarBtn"),
  closeSidebarBtn: document.getElementById("closeSidebarBtn"),
  wsDot: document.getElementById("wsDot"),
  connLabel: document.getElementById("connLabel"),

  newThreadBtn: document.getElementById("newThreadBtn"),
  threadList: document.getElementById("threadList"),
  threadCountPill: document.getElementById("threadCountPill"),
  activeThreadTitleBtn: document.getElementById("activeThreadTitleBtn"),
  activeThreadTitle: document.getElementById("activeThreadTitle"),

  quickBrainBtn: document.getElementById("quickBrainBtn"),
  quickBrainDot: document.getElementById("quickBrainDot"),
  quickBrainLabel: document.getElementById("quickBrainLabel"),
  quickVoiceToggle: document.getElementById("quickVoiceToggle"),
  quickVoiceLabel: document.getElementById("quickVoiceLabel"),
  quickHandsFreeToggle: document.getElementById("quickHandsFreeToggle"),
  stageSizeBtn: document.getElementById("stageSizeBtn"),

  avatarStage: document.getElementById("avatarStage"),
  adelCanvas: document.getElementById("adelCanvas"),
  liveEmotionPill: document.getElementById("liveEmotionPill"),
  liveStatusPill: document.getElementById("liveStatusPill"),
  liveStatusText: document.getElementById("liveStatusText"),
  stopLiveBtn: document.getElementById("stopLiveBtn"),
  micMeterWrap: document.getElementById("micMeterWrap"),
  micTimer: document.getElementById("micTimer"),
  micMeterFill: document.getElementById("micMeterFill"),
  micHint: document.getElementById("micHint"),

  chatFeed: document.getElementById("chatFeed"),
  emptyState: document.getElementById("emptyState"),
  messagesContainer: document.getElementById("messagesContainer"),

  pttMicBtn: document.getElementById("pttMicBtn"),
  messageInput: document.getElementById("messageInput"),
  sendBtn: document.getElementById("sendBtn"),

  healthStripBtn: document.getElementById("healthStripBtn"),
  openSettingsBtn: document.getElementById("openSettingsBtn"),
  closeSettingsBtn: document.getElementById("closeSettingsBtn"),
  settingsDrawer: document.getElementById("settingsDrawer"),
  drawerBackdrop: document.getElementById("drawerBackdrop"),

  dotBrain: document.getElementById("dotBrain"),
  dotBrainLabel: document.getElementById("dotBrainLabel"),
  dotTts: document.getElementById("dotTts"),
  dotStt: document.getElementById("dotStt"),
  drawerDotOpenRouter: document.getElementById("drawerDotOpenRouter"),
  drawerDotOllama: document.getElementById("drawerDotOllama"),
  drawerDotTts: document.getElementById("drawerDotTts"),
  drawerDotStt: document.getElementById("drawerDotStt"),
  healthOpenRouterDetail: document.getElementById("healthOpenRouterDetail"),
  healthOpenRouterBadge: document.getElementById("healthOpenRouterBadge"),
  healthOllamaDetail: document.getElementById("healthOllamaDetail"),
  healthOllamaBadge: document.getElementById("healthOllamaBadge"),
  healthTtsDetail: document.getElementById("healthTtsDetail"),
  healthTtsBadge: document.getElementById("healthTtsBadge"),
  healthSttDetail: document.getElementById("healthSttDetail"),
  refreshHealthBtn: document.getElementById("refreshHealthBtn"),
  warmupSttBtn: document.getElementById("warmupSttBtn"),

  settingProvider: document.getElementById("settingProvider"),
  openRouterModelBlock: document.getElementById("openRouterModelBlock"),
  settingOpenRouterModel: document.getElementById("settingOpenRouterModel"),
  settingVoice: document.getElementById("settingVoice"),
  settingShowTags: document.getElementById("settingShowTags"),
  settingLanguage: document.getElementById("settingLanguage"),
  settingSpeed: document.getElementById("settingSpeed"),
  speedValueLabel: document.getElementById("speedValueLabel"),
  settingSilenceDuration: document.getElementById("settingSilenceDuration"),
  silenceDurValueLabel: document.getElementById("silenceDurValueLabel"),
  settingSilenceThreshold: document.getElementById("settingSilenceThreshold"),
  silenceThreshValueLabel: document.getElementById("silenceThreshValueLabel"),
  settingJawSens: document.getElementById("settingJawSens"),
  jawSensValueLabel: document.getElementById("jawSensValueLabel"),
  testAvatarBtn: document.getElementById("testAvatarBtn"),

  toastStack: document.getElementById("toastStack"),
};

// ==================== Helpers ====================

function showToast(message, { error = false } = {}) {
  const div = document.createElement("div");
  div.className = `toast${error ? " error" : ""}`;
  div.textContent = message;
  el.toastStack.appendChild(div);
  setTimeout(() => {
    div.remove();
  }, 3600);
}

function detectDir(text) {
  return ARABIC_RE.test(text || "") ? "rtl" : "ltr";
}

function scrollToBottom() {
  el.chatFeed.scrollTop = el.chatFeed.scrollHeight;
}

function formatSec(val, digits = 2) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return null;
  return `${Number(val).toFixed(digits)}s`;
}

// ==================== Audio Engine & Talking Avatar ====================

const audioEngine = new StudioAudioEngine({
  onPlaybackChange: (playing) => {
    updateVisualStage();
    if (!playing && audioEngine.isHandsFreeActive && !state.turnInFlight) {
      audioEngine.setHandsFreePaused(false);
    }
  },
  onMicLevel: (level) => {
    avatar.setMicLevel(level);
    el.micMeterFill.style.width = `${Math.round(level * 100)}%`;
  },
  onVadStateChange: (vadState) => {
    if (vadState === "speech") {
      el.micMeterWrap.classList.remove("hidden");
      el.micHint.textContent = "Listening — pause to send";
      el.micTimer.textContent = "VAD";
      updateVisualStage();
    } else if (vadState === "listening") {
      el.micMeterWrap.classList.remove("hidden");
      el.micHint.textContent = "Hands-free ready — speak anytime";
      el.micTimer.textContent = "LIVE";
      updateVisualStage();
    } else {
      el.micMeterWrap.classList.add("hidden");
      updateVisualStage();
    }
  },
  onVadUtterance: (wavBytes, durationSec) => {
    sendVoiceTurn(wavBytes, durationSec);
  },
});

const avatar = new AdelTalkingAvatar(el.adelCanvas, () => audioEngine.getOutputMetrics());
avatar.start();

function updateVisualStage() {
  let effectiveStage = "idle";
  let statusText = "Ready to talk";

  if (audioEngine.isRecordingPtt) {
    effectiveStage = "listening";
    statusText = "Recording your voice...";
  } else if (state.serverStage === "transcribing") {
    effectiveStage = "transcribing";
    statusText = "Transcribing with Whisper...";
  } else if (state.serverStage === "thinking") {
    effectiveStage = "thinking";
    statusText = "Adel is thinking...";
  } else if (audioEngine.isPlaying || state.serverStage === "speaking") {
    effectiveStage = "speaking";
    statusText = "Adel is talking...";
  } else if (audioEngine.isHandsFreeActive) {
    effectiveStage = "listening";
    statusText = "Hands-Free listening...";
  }

  avatar.setStage(effectiveStage);
  el.liveStatusPill.dataset.stage = effectiveStage;
  el.liveStatusText.textContent = statusText;

  const showStop = state.turnInFlight || audioEngine.isPlaying;
  el.stopLiveBtn.classList.toggle("hidden", !showStop);
}

// ==================== REST API Calls ====================

async function apiJson(path, options = {}) {
  const resp = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!resp.ok) {
    let msg = `Request failed (${resp.status})`;
    try {
      const body = await resp.json();
      if (body.detail) msg = body.detail;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return resp.json();
}

async function loadHealth() {
  try {
    const h = await apiJson("/api/health");
    const ollamaOk = h.ollama.reachable && h.ollama.model_installed;
    const orData = h.openrouter || {};
    const openRouterOk = Boolean(orData.reachable && orData.key_valid);
    const ttsOk = h.tts.configured;
    const sttWarmed = h.stt.warmed;
    const activeProv = h.active_provider || state.config.llm_provider || "ollama";
    const activeBrainOk = activeProv === "openrouter" ? openRouterOk : ollamaOk;

    const setDot = (node, cls) => {
      if (node) node.className = `dot ${cls}`;
    };

    setDot(el.dotBrain, activeBrainOk ? "ok" : "err");
    setDot(el.quickBrainDot, activeBrainOk ? "ok" : "err");
    if (el.dotBrainLabel) {
      el.dotBrainLabel.textContent = activeProv === "openrouter" ? "OpenRouter" : "Ollama";
    }

    setDot(el.drawerDotOpenRouter, openRouterOk ? "ok" : orData.api_key_configured ? "err" : "warn");
    el.healthOpenRouterDetail.textContent = openRouterOk
      ? `${orData.model || state.config.openrouter_model}`
      : orData.error || "API key not set";
    el.healthOpenRouterBadge.textContent = openRouterOk ? "Online" : orData.api_key_configured ? "Error" : "Off";
    el.healthOpenRouterBadge.className = `health-badge ${openRouterOk ? "ok" : "err"}`;

    setDot(el.drawerDotOllama, ollamaOk ? "ok" : "warn");
    el.healthOllamaDetail.textContent = ollamaOk
      ? `${h.ollama.model} (reasoning=${h.ollama.reasoning})`
      : h.ollama.error || "Offline";
    el.healthOllamaBadge.textContent = ollamaOk ? "Online" : "Offline";
    el.healthOllamaBadge.className = `health-badge ${ollamaOk ? "ok" : "err"}`;

    setDot(el.dotTts, ttsOk ? "ok" : "warn");
    setDot(el.drawerDotTts, ttsOk ? "ok" : "warn");
    el.healthTtsDetail.textContent = ttsOk
      ? `${h.tts.model} · ${h.tts.latency_mode} · ${h.tts.sample_rate / 1000}kHz`
      : "FISH_API_KEY missing";
    el.healthTtsBadge.textContent = ttsOk ? "Ready" : "Off";
    el.healthTtsBadge.className = `health-badge ${ttsOk ? "ok" : "err"}`;

    setDot(el.dotStt, sttWarmed ? "ok" : "warn");
    setDot(el.drawerDotStt, sttWarmed ? "ok" : "warn");
    el.healthSttDetail.textContent = `${h.stt.model} · ${h.stt.device}/${h.stt.compute_type}`;
    el.warmupSttBtn.textContent = sttWarmed ? "Warmed" : "Warm Up";
  } catch (err) {
    showToast(`Health check failed: ${err.message}`, { error: true });
  }
}

async function loadConfig() {
  try {
    const cfg = await apiJson("/api/config");
    state.config = { ...state.config, ...cfg };
    syncConfigControls();
  } catch (err) {
    showToast(`Failed to load settings: ${err.message}`, { error: true });
  }
}

async function patchConfig(partial) {
  try {
    const updated = await apiJson("/api/config", {
      method: "PATCH",
      body: JSON.stringify(partial),
    });
    state.config = { ...state.config, ...updated };
    syncConfigControls();
  } catch (err) {
    showToast(err.message, { error: true });
    syncConfigControls();
  }
}

function syncConfigControls() {
  const c = state.config;
  const prov = c.llm_provider || "ollama";
  el.settingProvider.value = prov;
  el.openRouterModelBlock.classList.toggle("hidden", prov !== "openrouter");

  if (Array.isArray(c.recommended_openrouter_models) && c.recommended_openrouter_models.length) {
    const currentModel = c.openrouter_model || "";
    const existingIds = new Set(c.recommended_openrouter_models.map((m) => m.id));
    el.settingOpenRouterModel.innerHTML = "";
    for (const m of c.recommended_openrouter_models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.label;
      el.settingOpenRouterModel.appendChild(opt);
    }
    if (currentModel && !existingIds.has(currentModel)) {
      const custom = document.createElement("option");
      custom.value = currentModel;
      custom.textContent = currentModel;
      el.settingOpenRouterModel.appendChild(custom);
    }
  }
  el.settingOpenRouterModel.value = c.openrouter_model || "nvidia/nemotron-3.5-lightning:free";

  const shortModel = (prov === "openrouter" ? c.openrouter_model : c.ollama_model || "ollama")
    .split("/")
    .pop()
    .replace(/:free$/, "");
  el.quickBrainLabel.textContent = `${prov === "openrouter" ? "OpenRouter" : "Ollama"} · ${shortModel}`;
  if (el.dotBrainLabel) {
    el.dotBrainLabel.textContent = prov === "openrouter" ? "OpenRouter" : "Ollama";
  }

  el.settingVoice.checked = Boolean(c.voice_enabled);
  el.settingShowTags.checked = Boolean(c.show_fish_tags);
  el.settingLanguage.value = c.language || "auto";
  el.settingSpeed.value = String(c.tts_speed ?? 1.0);
  el.speedValueLabel.textContent = `${Number(c.tts_speed ?? 1.0).toFixed(2)}x`;

  el.settingSilenceDuration.value = String(c.hands_free_silence_duration ?? 1.2);
  el.silenceDurValueLabel.textContent = `${Number(c.hands_free_silence_duration ?? 1.2).toFixed(1)}s`;
  el.settingSilenceThreshold.value = String(c.hands_free_silence_threshold ?? 0.015);
  el.silenceThreshValueLabel.textContent = Number(c.hands_free_silence_threshold ?? 0.015).toFixed(3);

  audioEngine.vadSilenceDuration = Number(c.hands_free_silence_duration ?? 1.2);
  audioEngine.vadThreshold = Number(c.hands_free_silence_threshold ?? 0.015);

  el.quickVoiceToggle.classList.toggle("active", Boolean(c.voice_enabled));
  el.quickVoiceLabel.textContent = c.voice_enabled ? "Voice ON" : "Voice OFF";

  // Toggle visibility of Fish payload boxes in existing messages
  document.querySelectorAll(".msg-fish-payload").forEach((node) => {
    node.classList.toggle("hidden", !c.show_fish_tags);
  });
}

// ==================== Threads Management ====================

async function loadThreads({ selectFirstIfMissing = true } = {}) {
  try {
    const data = await apiJson("/api/threads");
    state.threads = data.threads || [];
    if (state.threads.length === 0) {
      const created = await apiJson("/api/threads", {
        method: "POST",
        body: JSON.stringify({ title: "Main Session" }),
      });
      state.threads = [created];
      state.activeThreadId = created.thread_id;
    } else if (
      selectFirstIfMissing &&
      !state.threads.some((t) => t.thread_id === state.activeThreadId)
    ) {
      state.activeThreadId = state.threads[0].thread_id;
    }
    renderThreadList();
  } catch (err) {
    showToast(`Failed to load threads: ${err.message}`, { error: true });
  }
}

function renderThreadList() {
  el.threadCountPill.textContent = String(state.threads.length);
  el.threadList.innerHTML = "";

  for (const t of state.threads) {
    const item = document.createElement("div");
    item.className = `thread-item${t.thread_id === state.activeThreadId ? " active" : ""}`;
    item.dataset.threadId = t.thread_id;

    const main = document.createElement("div");
    main.className = "thread-item-main";

    const title = document.createElement("div");
    title.className = "thread-item-title";
    title.dir = detectDir(t.title);
    title.textContent = t.title || t.thread_id;

    const preview = document.createElement("div");
    preview.className = "thread-item-preview";
    preview.dir = detectDir(t.last_message);
    preview.textContent = t.last_message || `${t.message_count} messages`;

    main.append(title, preview);

    const actions = document.createElement("div");
    actions.className = "thread-item-actions";

    const renameBtn = document.createElement("button");
    renameBtn.className = "thread-mini-btn";
    renameBtn.title = "Rename thread";
    renameBtn.innerHTML = `<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 20h9M16.5 3.5a2.121 2.121 0 1 1 3 3L7 19l-4 1 1-4 12.5-12.5z"/></svg>`;
    renameBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      promptRenameThread(t.thread_id, t.title);
    });

    const delBtn = document.createElement("button");
    delBtn.className = "thread-mini-btn danger";
    delBtn.title = "Delete thread";
    delBtn.innerHTML = `<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6M14 11v6"/></svg>`;
    delBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      deleteThread(t.thread_id);
    });

    actions.append(renameBtn, delBtn);
    item.append(main, actions);
    item.addEventListener("click", () => selectThread(t.thread_id));
    el.threadList.appendChild(item);
  }

  const active = state.threads.find((t) => t.thread_id === state.activeThreadId);
  if (active) {
    el.activeThreadTitle.textContent = active.title || active.thread_id;
    el.activeThreadTitle.dir = detectDir(active.title);
  }
}

async function selectThread(threadId) {
  if (state.turnInFlight) {
    cancelActiveTurn();
  }
  state.activeThreadId = threadId;
  renderThreadList();
  closeMobileSidebar();

  try {
    const data = await apiJson(`/api/threads/${encodeURIComponent(threadId)}/messages`);
    state.messages = data.messages || [];
    if (data.thread) {
      el.activeThreadTitle.textContent = data.thread.title || threadId;
    }
    renderMessages();
  } catch (err) {
    showToast(`Failed to load thread: ${err.message}`, { error: true });
  }
}

async function createNewThread() {
  if (state.turnInFlight) cancelActiveTurn();
  try {
    const created = await apiJson("/api/threads", {
      method: "POST",
      body: JSON.stringify({ title: "New Conversation" }),
    });
    state.threads.unshift(created);
    await selectThread(created.thread_id);
    el.messageInput.focus();
  } catch (err) {
    showToast(`Failed to create thread: ${err.message}`, { error: true });
  }
}

async function promptRenameThread(threadId, currentTitle) {
  const next = window.prompt("Rename conversation:", currentTitle || "");
  if (!next || !next.trim() || next.trim() === currentTitle) return;
  try {
    const updated = await apiJson(`/api/threads/${encodeURIComponent(threadId)}`, {
      method: "PATCH",
      body: JSON.stringify({ title: next.trim() }),
    });
    const idx = state.threads.findIndex((t) => t.thread_id === threadId);
    if (idx !== -1) state.threads[idx] = updated;
    renderThreadList();
  } catch (err) {
    showToast(`Rename failed: ${err.message}`, { error: true });
  }
}

async function deleteThread(threadId) {
  if (!window.confirm("Delete this conversation and its memory?")) return;
  try {
    await apiJson(`/api/threads/${encodeURIComponent(threadId)}`, { method: "DELETE" });
    state.threads = state.threads.filter((t) => t.thread_id !== threadId);
    if (state.threads.length === 0) {
      await createNewThread();
    } else if (state.activeThreadId === threadId) {
      await selectThread(state.threads[0].thread_id);
    } else {
      renderThreadList();
    }
  } catch (err) {
    showToast(`Delete failed: ${err.message}`, { error: true });
  }
}

// ==================== Message Rendering ====================

function renderMessages() {
  el.messagesContainer.innerHTML = "";
  const hasMsgs = state.messages.length > 0;
  el.emptyState.classList.toggle("hidden", hasMsgs);

  for (const msg of state.messages) {
    el.messagesContainer.appendChild(buildMessageElement(msg));
  }
  scrollToBottom();
}

function buildMessageElement(msg, { streaming = false } = {}) {
  const row = document.createElement("div");
  row.className = `msg-row ${msg.role}`;

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";

  if (msg.role === "assistant") {
    const header = document.createElement("div");
    header.className = "msg-header";

    const author = document.createElement("div");
    author.className = "msg-author";
    author.innerHTML = `<img src="/api/avatar" alt="Adel" class="msg-author-avatar" /><span>Adel Mesh Tamam</span>`;
    header.appendChild(author);

    const tagBadge = document.createElement("span");
    tagBadge.className = `msg-tag-badge${msg.emotion_tag ? "" : " hidden"}`;
    tagBadge.textContent = msg.emotion_tag ? `[${msg.emotion_tag}]` : "";
    header.appendChild(tagBadge);
    bubble.appendChild(header);
  }

  const textEl = document.createElement("div");
  textEl.className = `msg-text${streaming ? " streaming-cursor" : ""}`;
  textEl.dir = detectDir(msg.plain_text);
  textEl.textContent = msg.plain_text || "";
  bubble.appendChild(textEl);

  if (msg.role === "assistant") {
    const fishBox = document.createElement("div");
    fishBox.className = `msg-fish-payload${!msg.tts_text || !state.config.show_fish_tags ? " hidden" : ""}`;
    fishBox.dir = detectDir(msg.tts_text);
    fishBox.textContent = msg.tts_text || "";
    bubble.appendChild(fishBox);

    if (msg.tts_error) {
      const warn = document.createElement("div");
      warn.className = "msg-warning";
      warn.textContent = `Voice note: ${msg.tts_error}`;
      bubble.appendChild(warn);
    }

    const footer = document.createElement("div");
    footer.className = `msg-footer${streaming ? " hidden" : ""}`;
    populateAssistantFooter(footer, msg);
    bubble.appendChild(footer);
  }

  row.appendChild(bubble);
  return row;
}

function populateAssistantFooter(footerEl, msg) {
  footerEl.innerHTML = "";
  const pills = document.createElement("div");
  pills.className = "timing-pills";

  const t = msg.timings || {};
  const addPill = (label, value) => {
    if (!value) return;
    const span = document.createElement("span");
    span.className = "timing-pill";
    span.innerHTML = `${label} <strong>${value}</strong>`;
    pills.appendChild(span);
  };

  addPill("STT", formatSec(t.stt_seconds));
  addPill("TTFT", formatSec(t.ttft_seconds));
  addPill("TTFA", formatSec(t.ttfa_seconds));
  addPill("Clip", formatSec(msg.audio_duration, 1));

  const actions = document.createElement("div");
  actions.className = "msg-actions";

  // Replay button (re-animates Adel talking! Synthesizes on-demand for older SQLite messages)
  const replayBtn = document.createElement("button");
  replayBtn.className = "msg-action-btn";
  replayBtn.innerHTML = `<svg viewBox="0 0 24 24" width="12" height="12" fill="currentColor"><polygon points="5 3 19 12 5 21 5 3"/></svg><span>Replay</span>`;
  replayBtn.addEventListener("click", async () => {
    try {
      replayBtn.classList.add("playing");
      if (msg.emotion_tag) avatar.setEmotion(msg.emotion_tag);

      let audioUrl = msg.audio_url;
      if (!audioUrl) {
        replayBtn.querySelector("span").textContent = "Synthesizing...";
        const synth = await apiJson("/api/tts/synthesize", {
          method: "POST",
          body: JSON.stringify({
            text: msg.tts_text || msg.plain_text,
            speed: state.config.tts_speed,
          }),
        });
        msg.audio_id = synth.audio_id;
        msg.audio_url = synth.audio_url;
        msg.audio_duration = synth.audio_duration;
        audioUrl = synth.audio_url;
        populateAssistantFooter(footerEl, msg);
      }

      await audioEngine.playAudioUrl(audioUrl);
    } catch (err) {
      showToast(`Replay failed: ${err.message}`, { error: true });
    } finally {
      replayBtn.classList.remove("playing");
      const sp = replayBtn.querySelector("span");
      if (sp) sp.textContent = "Replay";
    }
  });
  actions.appendChild(replayBtn);

  // Download WAV link when audio is cached
  if (msg.audio_url) {
    const dlLink = document.createElement("a");
    dlLink.className = "msg-action-btn";
    dlLink.href = `${msg.audio_url}?download=1`;
    dlLink.download = `adel_mesh_tamam_${msg.audio_id || "clip"}.wav`;
    dlLink.innerHTML = `<svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg><span>WAV</span>`;
    actions.appendChild(dlLink);
  }

  // Copy text button
  const copyBtn = document.createElement("button");
  copyBtn.className = "msg-action-btn";
  copyBtn.innerHTML = `<svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg><span>Copy</span>`;
  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(msg.plain_text || "");
      copyBtn.querySelector("span").textContent = "Copied";
      setTimeout(() => {
        const sp = copyBtn.querySelector("span");
        if (sp) sp.textContent = "Copy";
      }, 1400);
    } catch {
      showToast("Could not copy text.", { error: true });
    }
  });
  actions.appendChild(copyBtn);

  footerEl.append(pills, actions);
}

function appendUserBubble(text) {
  el.emptyState.classList.add("hidden");
  const msg = { role: "user", plain_text: text };
  state.messages.push(msg);
  el.messagesContainer.appendChild(buildMessageElement(msg));
  scrollToBottom();
}

function startAssistantBubble() {
  el.emptyState.classList.add("hidden");
  state.streamingTextBuf = "";
  state.streamingEmotion = null;
  state.streamReceivedAudio = false;

  const placeholder = {
    role: "assistant",
    plain_text: "",
    tts_text: "",
    emotion_tag: null,
  };
  const rowEl = buildMessageElement(placeholder, { streaming: true });
  el.messagesContainer.appendChild(rowEl);
  state.streamingAssistantEl = rowEl;
  scrollToBottom();
}

// ==================== WebSocket Connection ====================

function connectWebSocket() {
  if (state.reconnectTimer) {
    clearTimeout(state.reconnectTimer);
    state.reconnectTimer = null;
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${window.location.host}/ws/chat`;

  const ws = new WebSocket(wsUrl);
  ws.binaryType = "arraybuffer";
  state.ws = ws;

  ws.onopen = () => {
    state.wsConnected = true;
    el.wsDot.className = "brand-live-dot connected";
    el.connLabel.textContent = "WebSocket Live";
    if (state.pingTimer) clearInterval(state.pingTimer);
    state.pingTimer = setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "ping" }));
      }
    }, 25000);
  };

  ws.onclose = () => {
    state.wsConnected = false;
    el.wsDot.className = "brand-live-dot error";
    el.connLabel.textContent = "Reconnecting...";
    if (state.pingTimer) {
      clearInterval(state.pingTimer);
      state.pingTimer = null;
    }
    state.turnInFlight = false;
    state.serverStage = "idle";
    updateVisualStage();
    state.reconnectTimer = setTimeout(connectWebSocket, 1800);
  };

  ws.onerror = () => {
    el.wsDot.className = "brand-live-dot error";
  };

  ws.onmessage = (event) => {
    if (event.data instanceof ArrayBuffer) {
      audioEngine.pushPcmChunk(event.data);
      return;
    }
    let msg;
    try {
      msg = JSON.parse(event.data);
    } catch {
      return;
    }
    handleServerMessage(msg);
  };
}

function handleServerMessage(msg) {
  switch (msg.type) {
    case "pong":
      return;

    case "status": {
      state.serverStage = msg.stage || "idle";
      updateVisualStage();
      return;
    }

    case "transcript": {
      if (msg.text) {
        appendUserBubble(msg.text);
        startAssistantBubble();
      }
      return;
    }

    case "emotion": {
      if (msg.tag) {
        state.streamingEmotion = msg.tag;
        avatar.setEmotion(msg.tag);
        el.liveEmotionPill.textContent = `[${msg.tag}]`;
        el.liveEmotionPill.classList.remove("hidden");
        if (state.streamingAssistantEl) {
          const badge = state.streamingAssistantEl.querySelector(".msg-tag-badge");
          if (badge) {
            badge.textContent = `[${msg.tag}]`;
            badge.classList.remove("hidden");
          }
        }
      }
      return;
    }

    case "token": {
      if (!state.streamingAssistantEl) {
        startAssistantBubble();
      }
      state.streamingTextBuf += msg.text || "";
      const textEl = state.streamingAssistantEl.querySelector(".msg-text");
      if (textEl) {
        textEl.textContent = state.streamingTextBuf;
        textEl.dir = detectDir(state.streamingTextBuf);
      }
      scrollToBottom();
      return;
    }

    case "audio_start": {
      state.streamReceivedAudio = true;
      audioEngine.beginPcmStream(msg.sample_rate || 24000);
      return;
    }

    case "audio_end": {
      return;
    }

    case "done": {
      state.turnInFlight = false;
      state.serverStage = "idle";

      const finalMsg = {
        role: "assistant",
        plain_text: msg.plain_text || state.streamingTextBuf,
        tts_text: msg.tts_text || "",
        emotion_tag: msg.emotion_tag || state.streamingEmotion,
        audio_id: msg.audio_id || null,
        audio_url: msg.audio_url || null,
        audio_duration: msg.audio_duration ?? null,
        timings: msg.timings || null,
        tts_error: msg.tts_error || null,
      };

      if (finalMsg.emotion_tag) {
        avatar.setEmotion(finalMsg.emotion_tag);
        el.liveEmotionPill.textContent = `[${finalMsg.emotion_tag}]`;
        el.liveEmotionPill.classList.remove("hidden");
      }

      if (state.streamingAssistantEl) {
        const finalized = buildMessageElement(finalMsg, { streaming: false });
        state.streamingAssistantEl.replaceWith(finalized);
        state.streamingAssistantEl = null;
      } else if (finalMsg.plain_text) {
        el.messagesContainer.appendChild(buildMessageElement(finalMsg));
      }

      state.messages.push(finalMsg);
      scrollToBottom();

      // If non-streaming TTS fallback returned audio without PCM chunks, play it now
      if (!state.streamReceivedAudio && finalMsg.audio_url && state.config.voice_enabled && !msg.cancelled) {
        audioEngine.playAudioUrl(finalMsg.audio_url).catch(() => {});
      }

      if (audioEngine.isHandsFreeActive && !audioEngine.isPlaying) {
        audioEngine.setHandsFreePaused(false);
      }

      // Refresh sidebar preview & auto-derived thread title
      loadThreads({ selectFirstIfMissing: false });
      updateVisualStage();
      return;
    }

    case "cancelled": {
      state.turnInFlight = false;
      state.serverStage = "idle";
      if (state.streamingAssistantEl) {
        const textEl = state.streamingAssistantEl.querySelector(".msg-text");
        if (textEl) textEl.classList.remove("streaming-cursor");
        state.streamingAssistantEl = null;
      }
      if (audioEngine.isHandsFreeActive) {
        audioEngine.setHandsFreePaused(false);
      }
      updateVisualStage();
      return;
    }

    case "error": {
      state.turnInFlight = false;
      state.serverStage = "idle";
      if (state.streamingAssistantEl && !state.streamingTextBuf) {
        state.streamingAssistantEl.remove();
        state.streamingAssistantEl = null;
      }
      if (audioEngine.isHandsFreeActive) {
        audioEngine.setHandsFreePaused(false);
      }
      showToast(msg.message || "Unexpected error", { error: true });
      updateVisualStage();
      return;
    }
  }
}

// ==================== Sending Turns ====================

function sendTextTurn(rawText) {
  const text = (rawText || "").trim();
  if (!text) return;
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
    showToast("WebSocket is still connecting — try again in a moment.", { error: true });
    return;
  }

  audioEngine.ensureContext();
  audioEngine.stopPlayback();
  if (audioEngine.isHandsFreeActive) {
    audioEngine.setHandsFreePaused(true);
  }

  state.turnInFlight = true;
  appendUserBubble(text);
  startAssistantBubble();

  state.ws.send(
    JSON.stringify({
      type: "text",
      thread_id: state.activeThreadId,
      text,
      voice: state.config.voice_enabled,
      language: state.config.language,
      speed: state.config.tts_speed,
    })
  );
  updateVisualStage();
}

function sendVoiceTurn(wavBytes) {
  if (!wavBytes || wavBytes.byteLength === 0) return;
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
    showToast("WebSocket is disconnected.", { error: true });
    return;
  }

  audioEngine.ensureContext();
  audioEngine.stopPlayback();
  if (audioEngine.isHandsFreeActive) {
    audioEngine.setHandsFreePaused(true);
  }

  state.turnInFlight = true;
  state.serverStage = "transcribing";
  updateVisualStage();

  state.ws.send(
    JSON.stringify({
      type: "voice_start",
      thread_id: state.activeThreadId,
      voice: state.config.voice_enabled,
      language: state.config.language,
      speed: state.config.tts_speed,
      sample_rate: 16000,
      mime_type: "audio/wav",
    })
  );
  state.ws.send(wavBytes);
  state.ws.send(JSON.stringify({ type: "voice_end" }));
}

function cancelActiveTurn() {
  audioEngine.stopPlayback();
  if (audioEngine.isRecordingPtt) {
    finishPushToTalk({ cancel: true });
  }
  if (state.ws && state.ws.readyState === WebSocket.OPEN && state.turnInFlight) {
    state.ws.send(JSON.stringify({ type: "cancel" }));
  }
  state.turnInFlight = false;
  state.serverStage = "idle";
  updateVisualStage();
}

// ==================== Microphone UI Controls ====================

async function startPushToTalk() {
  if (audioEngine.isRecordingPtt) return;
  audioEngine.stopPlayback();
  if (state.turnInFlight) cancelActiveTurn();

  try {
    await audioEngine.startPushToTalk();
    el.pttMicBtn.classList.add("recording");
    el.micMeterWrap.classList.remove("hidden");
    el.micHint.textContent = "Recording — release or click mic to send";
    state.pttStartedAt = performance.now();
    el.micTimer.textContent = "0.0s";
    state.pttTimerInterval = setInterval(() => {
      const sec = (performance.now() - state.pttStartedAt) / 1000;
      el.micTimer.textContent = `${sec.toFixed(1)}s`;
    }, 100);
    updateVisualStage();
  } catch (err) {
    showToast(`Mic error: ${err.message}`, { error: true });
  }
}

function finishPushToTalk({ cancel = false } = {}) {
  if (state.pttTimerInterval) {
    clearInterval(state.pttTimerInterval);
    state.pttTimerInterval = null;
  }
  el.pttMicBtn.classList.remove("recording");
  el.micMeterWrap.classList.add("hidden");

  const recorded = audioEngine.stopPushToTalk({ cancel });
  updateVisualStage();
  if (!cancel && recorded && recorded.wavBytes) {
    sendVoiceTurn(recorded.wavBytes);
  } else if (!cancel) {
    showToast("Recording was too short — hold slightly longer.");
  }
}

async function toggleHandsFree() {
  if (audioEngine.isHandsFreeActive) {
    audioEngine.stopHandsFree();
    el.quickHandsFreeToggle.classList.remove("handsfree-active");
    showToast("Hands-Free mode stopped.");
    updateVisualStage();
    return;
  }

  try {
    await audioEngine.startHandsFree({
      threshold: state.config.hands_free_silence_threshold,
      silenceDuration: state.config.hands_free_silence_duration,
    });
    el.quickHandsFreeToggle.classList.add("handsfree-active");
    showToast("Hands-Free active — just speak!");
    updateVisualStage();
  } catch (err) {
    showToast(`Could not start Hands-Free mic: ${err.message}`, { error: true });
  }
}

// ==================== Drawer & Sidebar Helpers ====================

function openSettingsDrawer() {
  el.settingsDrawer.classList.add("open");
  el.drawerBackdrop.classList.remove("hidden");
  loadHealth();
}

function closeSettingsDrawer() {
  el.settingsDrawer.classList.remove("open");
  el.drawerBackdrop.classList.add("hidden");
}

function openMobileSidebar() {
  el.sidebar.classList.add("open");
  el.drawerBackdrop.classList.remove("hidden");
}

function closeMobileSidebar() {
  el.sidebar.classList.remove("open");
  if (!el.settingsDrawer.classList.contains("open")) {
    el.drawerBackdrop.classList.add("hidden");
  }
}

// ==================== Event Bindings ====================

function bindEvents() {
  // Sidebar & Drawer
  el.newThreadBtn.addEventListener("click", createNewThread);
  el.openSidebarBtn.addEventListener("click", openMobileSidebar);
  el.closeSidebarBtn.addEventListener("click", closeMobileSidebar);
  el.openSettingsBtn.addEventListener("click", openSettingsDrawer);
  el.healthStripBtn.addEventListener("click", openSettingsDrawer);
  el.closeSettingsBtn.addEventListener("click", closeSettingsDrawer);
  el.drawerBackdrop.addEventListener("click", () => {
    closeSettingsDrawer();
    closeMobileSidebar();
  });

  el.activeThreadTitleBtn.addEventListener("click", () => {
    const current = state.threads.find((t) => t.thread_id === state.activeThreadId);
    promptRenameThread(state.activeThreadId, current ? current.title : el.activeThreadTitle.textContent);
  });

  // Topbar quick toggles
  el.quickBrainBtn.addEventListener("click", openSettingsDrawer);
  el.quickVoiceToggle.addEventListener("click", () => {
    patchConfig({ voice_enabled: !state.config.voice_enabled });
  });
  el.quickHandsFreeToggle.addEventListener("click", toggleHandsFree);
  el.stageSizeBtn.addEventListener("click", () => {
    el.avatarStage.classList.toggle("compact");
  });
  el.stopLiveBtn.addEventListener("click", cancelActiveTurn);

  // Starter prompt chips
  document.querySelectorAll(".starter-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const prompt = btn.dataset.prompt;
      if (prompt) sendTextTurn(prompt);
    });
  });

  // Composer input
  el.messageInput.addEventListener("input", () => {
    el.messageInput.style.height = "auto";
    el.messageInput.style.height = `${Math.min(el.messageInput.scrollHeight, 140)}px`;
  });

  el.messageInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      const val = el.messageInput.value;
      if (val.trim()) {
        el.messageInput.value = "";
        el.messageInput.style.height = "auto";
        sendTextTurn(val);
      }
    }
  });

  el.sendBtn.addEventListener("click", () => {
    const val = el.messageInput.value;
    if (val.trim()) {
      el.messageInput.value = "";
      el.messageInput.style.height = "auto";
      sendTextTurn(val);
    }
  });

  // Push-to-Talk click toggle
  el.pttMicBtn.addEventListener("click", () => {
    if (audioEngine.isRecordingPtt) {
      finishPushToTalk({ cancel: false });
    } else {
      startPushToTalk();
    }
  });

  // Global keyboard shortcuts: Space hold-to-talk & Esc cancel
  window.addEventListener("keydown", (e) => {
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    const typing = tag === "textarea" || tag === "input" || tag === "select";

    if (e.key === "Escape") {
      if (el.settingsDrawer.classList.contains("open")) {
        closeSettingsDrawer();
      } else {
        cancelActiveTurn();
      }
      return;
    }

    if (e.code === "Space" && !typing && !e.repeat && !state.spaceHeld) {
      e.preventDefault();
      state.spaceHeld = true;
      startPushToTalk();
    }
  });

  window.addEventListener("keyup", (e) => {
    if (e.code === "Space" && state.spaceHeld) {
      e.preventDefault();
      state.spaceHeld = false;
      if (audioEngine.isRecordingPtt) {
        finishPushToTalk({ cancel: false });
      }
    }
  });

  // Settings drawer controls
  el.refreshHealthBtn.addEventListener("click", loadHealth);
  el.warmupSttBtn.addEventListener("click", async () => {
    el.warmupSttBtn.disabled = true;
    el.warmupSttBtn.textContent = "Loading...";
    try {
      const res = await apiJson("/api/stt/warmup", { method: "POST" });
      showToast(`Whisper warmed on ${res.device}/${res.compute_type} in ${res.elapsed_seconds}s`);
      await loadHealth();
    } catch (err) {
      showToast(`Whisper warmup failed: ${err.message}`, { error: true });
    } finally {
      el.warmupSttBtn.disabled = false;
    }
  });

  el.settingProvider.addEventListener("change", async () => {
    await patchConfig({ llm_provider: el.settingProvider.value });
    await loadHealth();
    showToast(
      `Switched brain to ${state.config.llm_provider === "openrouter" ? "OpenRouter (Free Cloud)" : "Ollama (Local)"}`
    );
  });

  el.settingOpenRouterModel.addEventListener("change", async () => {
    await patchConfig({ openrouter_model: el.settingOpenRouterModel.value });
    await loadHealth();
    showToast(`OpenRouter model -> ${state.config.openrouter_model}`);
  });

  el.settingVoice.addEventListener("change", () => {
    patchConfig({ voice_enabled: el.settingVoice.checked });
  });
  el.settingShowTags.addEventListener("change", () => {
    patchConfig({ show_fish_tags: el.settingShowTags.checked });
  });
  el.settingLanguage.addEventListener("change", () => {
    patchConfig({ language: el.settingLanguage.value });
  });
  el.settingSpeed.addEventListener("input", () => {
    el.speedValueLabel.textContent = `${Number(el.settingSpeed.value).toFixed(2)}x`;
  });
  el.settingSpeed.addEventListener("change", () => {
    patchConfig({ tts_speed: Number(el.settingSpeed.value) });
  });

  el.settingSilenceDuration.addEventListener("input", () => {
    el.silenceDurValueLabel.textContent = `${Number(el.settingSilenceDuration.value).toFixed(1)}s`;
  });
  el.settingSilenceDuration.addEventListener("change", () => {
    patchConfig({ hands_free_silence_duration: Number(el.settingSilenceDuration.value) });
  });

  el.settingSilenceThreshold.addEventListener("input", () => {
    el.silenceThreshValueLabel.textContent = Number(el.settingSilenceThreshold.value).toFixed(3);
  });
  el.settingSilenceThreshold.addEventListener("change", () => {
    patchConfig({ hands_free_silence_threshold: Number(el.settingSilenceThreshold.value) });
  });

  el.settingJawSens.addEventListener("input", () => {
    const val = Number(el.settingJawSens.value);
    el.jawSensValueLabel.textContent = `${val.toFixed(2)}x`;
    avatar.setExpressiveness(val);
  });

  el.testAvatarBtn.addEventListener("click", () => {
    avatar.setEmotion("excited");
    avatar.triggerPreview(2800);
    closeSettingsDrawer();
  });
}

// ==================== Bootstrap ====================

async function init() {
  bindEvents();
  connectWebSocket();
  await Promise.all([loadConfig(), loadHealth(), loadThreads()]);
  await selectThread(state.activeThreadId);
}

init();
