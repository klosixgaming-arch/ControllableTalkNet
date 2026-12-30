/* ControllableTalkNet 2.0 Web Studio (Piano Roll F0 Editor + Singing Autotune + RVC v2 + Easy Train Wizard) */

const state = {
  voices: [],
  rvcModels: [],
  references: [],
  refPath: null,
  f0FrameRate: 22050 / 256,
  origF0: [],
  editedF0: [],
  previewF0: [],
  pitchEditedByUser: false,
  preloadTimer: null,
  autotuneTimer: null,
  mediaRecorder: null,
  micChunks: [],
  trainPollTimer: null,
  trainClips: [],
  lastTrainedResult: null,
  lastLossHistory: [],
  lastLossMetrics: null,
  accelerators: [],
  rvcPretrains: [],
  historyArchived: false,
  historyItems: [],
  trainProjects: [],
};

const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const systemLightQuery = window.matchMedia ? window.matchMedia("(prefers-color-scheme: light)") : null;

function isLightTheme() {
  const explicit = document.documentElement.dataset.theme;
  if (explicit === "light") return true;
  if (explicit === "dark") return false;
  return !!(systemLightQuery && systemLightQuery.matches);
}

function applyTheme(mode) {
  const m = (mode === "light" || mode === "dark") ? mode : "system";
  if (m === "system") {
    delete document.documentElement.dataset.theme;
  } else {
    document.documentElement.dataset.theme = m;
  }
  try { localStorage.setItem("ctn2_theme", m); } catch (_) {}
  const sel = $("#theme-select");
  if (sel) sel.value = m;
  if (typeof drawPianoRoll === "function" && $("#pitch-canvas")) drawPianoRoll();
  if (typeof drawLossChart === "function" && state.lastLossHistory.length) {
    drawLossChart(state.lastLossHistory, state.lastLossMetrics);
  }
}

function initTheme() {
  let saved = "system";
  try { saved = localStorage.getItem("ctn2_theme") || "system"; } catch (_) {}
  applyTheme(saved);
  const sel = $("#theme-select");
  if (sel) {
    sel.addEventListener("change", () => applyTheme(sel.value));
  }
  if (systemLightQuery) {
    const onSysChange = () => {
      if (!document.documentElement.dataset.theme) {
        if (typeof drawPianoRoll === "function" && $("#pitch-canvas")) drawPianoRoll();
        if (typeof drawLossChart === "function" && state.lastLossHistory.length) {
          drawLossChart(state.lastLossHistory, state.lastLossMetrics);
        }
      }
    };
    if (systemLightQuery.addEventListener) systemLightQuery.addEventListener("change", onSysChange);
    else if (systemLightQuery.addListener) systemLightQuery.addListener(onSysChange);
  }
}

function hzToMidi(hz) {
  return hz > 1 ? 69 + 12 * Math.log2(hz / 440) : 0;
}
function midiToHz(m) {
  return m > 1 ? 440 * Math.pow(2, (m - 69) / 12) : 0;
}
function midiToName(m) {
  if (m < 12) return "--";
  const r = Math.round(m);
  return `${NOTE_NAMES[((r % 12) + 12) % 12]}${Math.floor(r / 12) - 1}`;
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const j = await res.json();
      if (j.detail) msg = j.detail;
    } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

// ---------------- Tabs ----------------
$$("#main-tabs .tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$("#main-tabs .tab").forEach((b) => b.classList.remove("active"));
    $$(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`#tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "history") loadHistory();
    if (btn.dataset.tab === "train") {
      loadTrainProjects();
      syncActiveTrainJob();
    }
    if (btn.dataset.tab === "models") {
      loadTrainProjects();
      renderModelsTable();
      renderRvcModelsTable();
    }
  });
});

// ---------------- System Init ----------------
function populateGpuSelectors(sys, cfg) {
  const accels = sys.accelerators || [];
  state.accelerators = accels;
  const gpuAccels = accels.filter((a) => a.backend !== "cpu");
  const bestGpu = gpuAccels.slice().sort((a, b) => (b.total_memory_gb || 0) - (a.total_memory_gb || 0))[0] || accels[0];
  const autoLabel = bestGpu ? `Auto (Best: ${bestGpu.name})` : "Auto (Best Available)";

  const appOpts =
    `<option value="auto">${autoLabel}</option>` +
    accels.map((a) => `<option value="${a.device_id}">${a.label}</option>`).join("");
  const trainOpts =
    `<option value="same">Same as App GPU (${sys.active_device} - ${sys.active_name})</option>` +
    accels.map((a) => `<option value="${a.device_id}">${a.label}</option>`).join("");

  const setValSafe = (el, desired, fallback) => {
    if (!el) return;
    const has = Array.from(el.options).some((o) => o.value === desired);
    el.value = has ? desired : fallback;
  };

  if ($("#topbar-gpu-select")) {
    $("#topbar-gpu-select").innerHTML = appOpts;
    setValSafe($("#topbar-gpu-select"), cfg.device || "auto", "auto");
  }
  if ($("#cfg-device")) {
    $("#cfg-device").innerHTML = appOpts;
    setValSafe($("#cfg-device"), cfg.device || "auto", "auto");
  }
  if ($("#cfg-train-device")) {
    $("#cfg-train-device").innerHTML = trainOpts;
    setValSafe($("#cfg-train-device"), cfg.train_device || "same", "same");
  }
  if ($("#train-device")) {
    $("#train-device").innerHTML = trainOpts;
    setValSafe($("#train-device"), cfg.train_device || "same", "same");
  }
}

async function initSystem() {
  const data = await api("/api/system");
  const sys = data.system;
  const cfg = data.config;

  populateGpuSelectors(sys, cfg);

  const wb = $("#hw-warnings");
  if (sys.warnings && sys.warnings.length) {
    wb.textContent = sys.warnings.join(" | ");
    wb.classList.remove("hidden");
  } else {
    wb.classList.add("hidden");
  }

  // Populate keys & scales
  $("#at-key").innerHTML = data.keys.map((k) => `<option value="${k}">${k === "auto" ? "Auto Detect" : k}</option>`).join("");
  $("#at-scale").innerHTML = data.scales
    .map((s) => `<option value="${s}">${s.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())}</option>`)
    .join("");

  // System config tab
  $("#sys-info-pre").textContent = JSON.stringify(sys, null, 2);
  $("#cfg-whisper").value = cfg.whisper_model || "openai/whisper-large-v3-turbo";
  $("#cfg-extra-dirs").value = (cfg.extra_model_dirs || []).join("\n");
  $("#cfg-onnx").checked = !!cfg.use_onnx_inference;

  state.rvcPretrains = data.rvc_pretrains || [];
  if ($("#train-rvc-pretrain") && state.rvcPretrains.length) {
    const prev = $("#train-rvc-pretrain").value || "titan";
    $("#train-rvc-pretrain").innerHTML = state.rvcPretrains
      .map((p) => `<option value="${p.id}" title="${p.description}">${p.label}</option>`)
      .join("");
    $("#train-rvc-pretrain").value = state.rvcPretrains.some((p) => p.id === prev) ? prev : "titan";
  }
}

if ($("#topbar-gpu-select")) {
  $("#topbar-gpu-select").addEventListener("change", async () => {
    const dev = $("#topbar-gpu-select").value;
    $("#topbar-gpu-select").disabled = true;
    try {
      await api("/api/system/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ device: dev }),
      });
      await initSystem();
      await loadVoices();
    } catch (err) {
      alert(`Failed to switch GPU: ${err.message}`);
    } finally {
      $("#topbar-gpu-select").disabled = false;
    }
  });
}

async function loadVoices() {
  const data = await api("/api/voices");
  state.voices = data.voices || [];

  const opts = state.voices.length
    ? state.voices
        .map((v) => {
          const srTag = (v.sample_rate || 22050) >= 44100 ? "48kHz" : "22kHz";
          const tags = [
            srTag,
            v.has_voxcpm2_lora ? "VoxCPM2" : "",
            v.has_seedvc_v1_f0 ? "SeedVC-F0" : "",
            v.is_singing ? "Singing" : "Speech",
            v.rvc_model ? "+RVC" : "",
          ].filter(Boolean).join(" ");
          return `<option value="${v.id}">${v.name} [${tags}]</option>`;
        })
        .join("")
    : `<option value="">No local voices found (add models dir or train one!)</option>`;

  $("#voice-select").innerHTML = opts;
  $("#batch-voice").innerHTML = opts;
  $("#train-warmstart").innerHTML =
    `<option value="">Auto (Pretrained / First Local Voice)</option>` +
    state.voices
      .map((v) => `<option value="${v.id}">${v.name} [${(v.sample_rate || 22050) >= 44100 ? "48kHz" : "22kHz"}]</option>`)
      .join("");

  onVoiceSelected();
  renderModelsTable();
}

async function loadRvcModels() {
  const data = await api("/api/rvc/models");
  state.rvcModels = data.models || [];
  $("#rvc-select").innerHTML =
    `<option value="">(Use Voice's Paired RVC Model)</option>` +
    state.rvcModels.map((m) => `<option value="${m.path}">${m.name} (${m.size_mb} MB)</option>`).join("");
  renderRvcModelsTable();
}

async function loadReferences() {
  const data = await api("/api/references");
  state.references = data.files || [];
  $("#ref-select").innerHTML =
    `<option value="">-- Select uploaded / recorded reference --</option>` +
    state.references.map((f) => `<option value="${f.path}">${f.name} (${f.size_kb} KB)</option>`).join("");
}

function onVoiceSelected() {
  const vid = $("#voice-select").value;
  const v = state.voices.find((x) => x.id === vid);
  if (!v) return;

  const is48k = (v.sample_rate || 22050) >= 44100;
  const badges = [];
  badges.push(is48k ? `<span class="badge badge-48k">48 kHz Native</span>` : `<span class="badge badge-22k">22.05 kHz</span>`);
  if (v.has_voxcpm2_lora) badges.push(`<span class="badge badge-vox">VoxCPM2 LoRA</span>`);
  if (v.has_seedvc_v1_f0) badges.push(`<span class="badge badge-seedvc">Seed-VC F0</span>`);
  if (v.is_singing) badges.push(`<span class="badge badge-sing">Singing</span>`);
  if (v.has_pitch_pred) badges.push(`<span class="badge badge-dra">Pitch Pred</span>`);
  if (v.rvc_model) badges.push(`<span class="badge badge-rvc">RVC Paired</span>`);
  $("#voice-badges").innerHTML = badges.join("");
  $("#voice-notes").textContent = v.notes || `Loaded from: ${v.path}`;

  // If this voice lacks TalkNet .nemo weights, automatically select an available champion engine
  if ($("#synth-engine") && v.has_talknet === false) {
    if (v.has_voxcpm2_lora) $("#synth-engine").value = "voxcpm2";
    else if (v.has_seedvc_v1_f0) $("#synth-engine").value = "seedvc_v1_f0";
  }
  updateEnginePanels(v);

  // Automatically enable RVC by default whenever the selected voice has a paired RVC model
  if (v.rvc_model) {
    $("#rvc-select").value = "";
    $("#chk-rvc").checked = true;
  } else if (!$("#rvc-select").value) {
    $("#chk-rvc").checked = false;
  }

  $("#superres-mode").disabled = is48k;
  $("#chk-srec").disabled = is48k;
  $("#superres-note").textContent = is48k
    ? "Native 48 kHz BigVGAN active (upscaling and srec not needed)."
    : "Applies to 22.05 kHz voices when RVC is off.";

  if (v.default_pitch_shift) {
    setPitchShiftUI(v.default_pitch_shift, { autoCheck: true });
  }

  // Debounced warm-preload on dropdown change (only for TalkNet .nemo voices)
  clearTimeout(state.preloadTimer);
  if (v.has_talknet !== false) {
    state.preloadTimer = setTimeout(() => {
      fetch(`/api/voices/${encodeURIComponent(vid)}/preload`, { method: "POST" }).catch(() => {});
    }, 250);
  }
}

function updateEnginePanels(voiceObj = null) {
  const engSel = $("#synth-engine");
  if (!engSel) return;
  const eng = engSel.value || "talknet";
  const v = voiceObj || state.voices.find((x) => x.id === $("#voice-select").value);
  if ($("#voxcpm2-panel")) $("#voxcpm2-panel").classList.toggle("hidden", eng !== "voxcpm2");
  if ($("#seedvc-panel")) $("#seedvc-panel").classList.toggle("hidden", eng !== "seedvc_v1_f0");
  if ($("#chk-direct-rvc")) $("#chk-direct-rvc").checked = eng === "direct_rvc";
  if ($("#ref-card")) {
    const dimRef = (eng === "talknet" && $("#chk-dra").checked) || (eng === "voxcpm2" && $("#vox-mode")?.value !== "ref_clone" && $("#vox-mode")?.value !== "zero_shot");
    $("#ref-card").style.opacity = dimRef ? "0.55" : "1";
  }
  if ($("#vox-status-hint")) {
    $("#vox-status-hint").textContent = v && v.has_voxcpm2_lora
      ? "Fine-tuned VoxCPM2 LoRA detected on this voice. Pair with RVC v2 ON for exact voice texture lock."
      : "No trained VoxCPM2 LoRA on this voice yet (will run zero-shot or train one in the Train Voice tab).";
  }
  if ($("#seedvc-status-hint")) {
    $("#seedvc-status-hint").textContent = v && v.has_seedvc_v1_f0
      ? "Fine-tuned Seed-VC V1 44 kHz F0 + 22s super-prompt ready. Select Reference Audio in Panel 2 to convert singing or speech."
      : "No fine-tuned Seed-VC V1 F0 model on this voice yet (train one in the Train Voice tab for best results).";
  }
}

$("#voice-select").addEventListener("change", onVoiceSelected);
if ($("#synth-engine")) {
  $("#synth-engine").addEventListener("change", () => {
    const eng = $("#synth-engine").value;
    if (eng === "direct_rvc") {
      $("#chk-rvc").checked = true;
      $("#chk-dra").checked = false;
    }
    updateEnginePanels();
  });
}
if ($("#vox-mode")) {
  $("#vox-mode").addEventListener("change", () => updateEnginePanels());
}
if ($("#vox-style-presets")) {
  $("#vox-style-presets").addEventListener("click", (e) => {
    const btn = e.target.closest(".preset-pill");
    if (!btn) return;
    const style = btn.dataset.style || "";
    if ($("#vox-style")) $("#vox-style").value = style;
    if (style.includes("singing") && $("#vox-mode")) {
      $("#vox-mode").value = "singing_prompt";
    } else if (style && $("#vox-mode") && $("#vox-mode").value === "pure_lora") {
      $("#vox-mode").value = "style_lora";
    }
    updateEnginePanels();
  });
}
if ($("#batch-voice")) {
  $("#batch-voice").addEventListener("change", () => {
    const bv = state.voices.find((x) => x.id === $("#batch-voice").value);
    if ($("#batch-rvc")) $("#batch-rvc").checked = !!(bv && bv.rvc_model);
  });
}
$("#btn-refresh-voices").addEventListener("click", () => { loadVoices(); loadRvcModels(); });
$("#chk-dra").addEventListener("change", (e) => {
  if (e.target.checked && $("#chk-direct-rvc")) $("#chk-direct-rvc").checked = false;
  if (e.target.checked && $("#synth-engine") && $("#synth-engine").value === "direct_rvc") {
    $("#synth-engine").value = "talknet";
  }
  updateEnginePanels();
});
if ($("#chk-direct-rvc")) {
  $("#chk-direct-rvc").addEventListener("change", (e) => {
    if (e.target.checked) {
      $("#chk-rvc").checked = true;
      $("#chk-dra").checked = false;
      if ($("#synth-engine")) $("#synth-engine").value = "direct_rvc";
    } else if ($("#synth-engine") && $("#synth-engine").value === "direct_rvc") {
      $("#synth-engine").value = "talknet";
    }
    updateEnginePanels();
  });
}
if ($("#chk-rvc")) {
  $("#chk-rvc").addEventListener("change", (e) => {
    if (!e.target.checked && $("#chk-direct-rvc")) {
      $("#chk-direct-rvc").checked = false;
      if ($("#synth-engine") && $("#synth-engine").value === "direct_rvc") {
        $("#synth-engine").value = "talknet";
        updateEnginePanels();
      }
    }
  });
}

if ($("#btn-toggle-pianoroll")) {
  $("#btn-toggle-pianoroll").addEventListener("click", () => {
    const drawer = $("#piano-roll-drawer");
    const isHidden = drawer.classList.toggle("hidden");
    $("#btn-toggle-pianoroll").innerHTML = isHidden ? "Piano Roll &amp; Tune &#9662;" : "Hide Piano Roll &#9652;";
    $("#btn-toggle-pianoroll").setAttribute("aria-expanded", String(!isHidden));
    if (!isHidden) drawPianoRoll();
  });
}

// ---------------- Reference Upload, Mic Recording & Analysis ----------------
const refDrop = $("#ref-dropzone");
const refInput = $("#ref-file-input");
if ($("#btn-upload-ref")) $("#btn-upload-ref").addEventListener("click", () => refInput.click());
refDrop.addEventListener("click", () => refInput.click());
refDrop.addEventListener("dragover", (e) => { e.preventDefault(); refDrop.classList.add("dragover"); });
refDrop.addEventListener("dragleave", () => refDrop.classList.remove("dragover"));
refDrop.addEventListener("drop", (e) => {
  e.preventDefault();
  refDrop.classList.remove("dragover");
  if (e.dataTransfer.files[0]) uploadReferenceFile(e.dataTransfer.files[0]);
});
refInput.addEventListener("change", () => {
  if (refInput.files[0]) uploadReferenceFile(refInput.files[0]);
});

async function uploadReferenceFile(file) {
  const fd = new FormData();
  fd.append("file", file, file.name);
  $("#ref-status").textContent = `Uploading ${file.name}...`;
  const res = await api("/api/references/upload", { method: "POST", body: fd });
  await loadReferences();
  $("#ref-select").value = res.path;
  await selectAndAnalyzeRef(res.path, res.name);
}

$("#ref-select").addEventListener("change", async (e) => {
  const p = e.target.value;
  if (!p) return;
  const f = state.references.find((x) => x.path === p);
  await selectAndAnalyzeRef(p, f ? f.name : "ref.wav");
});

$("#btn-analyze-ref").addEventListener("click", async () => {
  if (state.refPath) await selectAndAnalyzeRef(state.refPath, "");
});

async function selectAndAnalyzeRef(path, name) {
  state.refPath = path;
  const cachedRef = state.references.find((x) => x.path === path);
  if (cachedRef && cachedRef.transcript) {
    $("#transcript").value = cachedRef.transcript;
  }
  if (name) {
    const player = $("#ref-audio-player");
    player.src = `/api/references/file/${encodeURIComponent(name)}`;
    player.classList.remove("hidden");
  }
  $("#ref-status").textContent = "Extracting vocal pitch (RMVPE/GPU)...";
  try {
    const res = await api("/api/references/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        path,
        pitch_extractor: $("#pitch-extractor").value,
        voice_id: $("#voice-select").value || null,
      }),
    });
    state.f0FrameRate = res.frame_rate_hz || (22050 / 256);
    state.origF0 = res.f0_hz;
    state.editedF0 = [...res.f0_hz];
    state.previewF0 = [...res.f0_hz];
    state.pitchEditedByUser = false;
    $("#detected-key-pill").textContent = `Detected Key: ${res.detected_key} ${res.detected_scale}`;
    let restoredMsg = "";
    if (res.saved_transcript) {
      $("#transcript").value = res.saved_transcript;
      if (cachedRef) cachedRef.transcript = res.saved_transcript;
      restoredMsg = " | Loaded saved transcript";
    }
    $("#ref-status").textContent = `Analyzed ${res.duration_sec}s in ${res.elapsed_ms} ms (${res.extractor})${restoredMsg}`;
    updateAutotunePreview();
  } catch (err) {
    $("#ref-status").textContent = `Error: ${err.message}`;
  }
}

// In-browser Mic Recording
$("#btn-mic").addEventListener("click", async () => {
  const btn = $("#btn-mic");
  if (state.mediaRecorder && state.mediaRecorder.state === "recording") {
    state.mediaRecorder.stop();
    btn.textContent = "Record Mic";
    btn.classList.remove("btn-danger");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.micChunks = [];
    const mr = new MediaRecorder(stream);
    mr.ondataavailable = (ev) => { if (ev.data.size > 0) state.micChunks.push(ev.data); };
    mr.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      const blob = new Blob(state.micChunks, { type: "audio/webm" });
      const file = new File([blob], `mic_${Date.now()}.webm`, { type: "audio/webm" });
      await uploadReferenceFile(file);
    };
    state.mediaRecorder = mr;
    mr.start();
    btn.textContent = "Stop Recording";
    btn.classList.add("btn-danger");
  } catch (err) {
    alert(`Microphone access failed: ${err.message}`);
  }
});

// Whisper Auto-Transcribe Reference
$("#btn-whisper").addEventListener("click", async () => {
  if (!state.refPath) return alert("Select or record a reference audio clip first.");
  const btn = $("#btn-whisper");
  btn.disabled = true;
  btn.textContent = "Transcribing...";
  try {
    const res = await api("/api/references/transcribe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: state.refPath }),
    });
    $("#transcript").value = res.transcript;
    const refEntry = state.references.find((x) => x.path === state.refPath);
    if (refEntry) refEntry.transcript = res.transcript;
    const oovMsg = res.oov_words.length ? ` | OOV: ${res.oov_words.join(", ")}` : "";
    $("#ref-status").textContent = `Whisper (${res.elapsed_ms} ms)${oovMsg}`;
  } catch (err) {
    alert(`Whisper error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Whisper Transcribe";
  }
});

if ($("#transcript")) {
  $("#transcript").addEventListener("change", async () => {
    const tr = $("#transcript").value.trim();
    if (!state.refPath || !tr) return;
    const refEntry = state.references.find((x) => x.path === state.refPath);
    if (refEntry) refEntry.transcript = tr;
    try {
      await api("/api/references/transcript", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: state.refPath, transcript: tr }),
      });
    } catch (_) {}
  });
}

// ---------------- Interactive Piano-Roll Pitch Editor ----------------
const pitchCanvas = $("#pitch-canvas");
const pctx = pitchCanvas.getContext("2d");
const MIDI_MIN = 38; // D2
const MIDI_MAX = 84; // C6
const KEY_W = 42;
let isDrawingPitch = false;

function drawPianoRoll() {
  const w = pitchCanvas.width;
  const h = pitchCanvas.height;
  pctx.clearRect(0, 0, w, h);

  const midiSpan = MIDI_MAX - MIDI_MIN;
  const midiToY = (m) => h - ((m - MIDI_MIN) / midiSpan) * h;

  const light = isLightTheme();
  // Piano grid background
  const blackKeys = new Set([1, 3, 6, 8, 10]);
  for (let m = MIDI_MIN; m <= MIDI_MAX; m++) {
    const yTop = midiToY(m + 0.5);
    const yBot = midiToY(m - 0.5);
    const pc = m % 12;
    pctx.fillStyle = light
      ? (blackKeys.has(pc) ? "#e8eef7" : "#f8fafc")
      : (blackKeys.has(pc) ? "#0b0d14" : "#111521");
    pctx.fillRect(KEY_W, yTop, w - KEY_W, yBot - yTop);
    pctx.fillStyle = light
      ? (blackKeys.has(pc) ? "#cbd5e1" : "#e2e8f0")
      : (blackKeys.has(pc) ? "#1b2030" : "#262d40");
    pctx.fillRect(0, yTop, KEY_W - 2, Math.max(1, yBot - yTop - 1));
    if (pc === 0) {
      pctx.strokeStyle = light ? "rgba(99,68,245,0.22)" : "rgba(124,92,255,0.28)";
      pctx.beginPath();
      pctx.moveTo(KEY_W, midiToY(m));
      pctx.lineTo(w, midiToY(m));
      pctx.stroke();
      pctx.fillStyle = light ? "#475569" : "#94a3b8";
      pctx.font = "10px monospace";
      pctx.fillText(midiToName(m), 5, midiToY(m) + 3);
    }
  }

  const plotCurve = (arr, color, width, dash = []) => {
    if (!arr || !arr.length) return;
    pctx.save();
    pctx.strokeStyle = color;
    pctx.lineWidth = width;
    pctx.setLineDash(dash);
    pctx.beginPath();
    let penDown = false;
    const n = arr.length;
    for (let i = 0; i < n; i++) {
      const m = hzToMidi(arr[i]);
      if (m >= MIDI_MIN && m <= MIDI_MAX) {
        const x = KEY_W + (i / Math.max(n - 1, 1)) * (w - KEY_W);
        const y = midiToY(m);
        if (!penDown) {
          pctx.moveTo(x, y);
          penDown = true;
        } else {
          pctx.lineTo(x, y);
        }
      } else {
        penDown = false;
      }
    }
    pctx.stroke();
    pctx.restore();
  };

  plotCurve(state.origF0, light ? "rgba(71, 85, 105, 0.45)" : "rgba(148, 163, 184, 0.45)", 1.5, [4, 3]);
  plotCurve(state.previewF0.length ? state.previewF0 : state.editedF0, light ? "#0284c7" : "#22d3ee", 2.4);
}

function editPitchAtEvent(ev) {
  if (!state.editedF0.length) return;
  const rect = pitchCanvas.getBoundingClientRect();
  const scaleX = pitchCanvas.width / rect.width;
  const scaleY = pitchCanvas.height / rect.height;
  const x = (ev.clientX - rect.left) * scaleX;
  const y = (ev.clientY - rect.top) * scaleY;
  const midi = MIDI_MIN + ((pitchCanvas.height - y) / pitchCanvas.height) * (MIDI_MAX - MIDI_MIN);
  $("#pitch-cursor-note").textContent = `${midiToName(midi)} (${midiToHz(midi).toFixed(1)} Hz)`;

  if (!isDrawingPitch || x < KEY_W) return;
  const idx = Math.round(((x - KEY_W) / (pitchCanvas.width - KEY_W)) * (state.editedF0.length - 1));
  const hz = ev.altKey ? 0.0 : midiToHz(Math.max(MIDI_MIN, Math.min(MIDI_MAX, midi)));
  const brush = 2;
  for (let d = -brush; d <= brush; d++) {
    const k = idx + d;
    if (k >= 0 && k < state.editedF0.length) {
      state.editedF0[k] = hz;
    }
  }
  state.pitchEditedByUser = true;
  state.previewF0 = [...state.editedF0];
  drawPianoRoll();
}

pitchCanvas.addEventListener("mousedown", (e) => { isDrawingPitch = true; editPitchAtEvent(e); });
pitchCanvas.addEventListener("mousemove", editPitchAtEvent);
window.addEventListener("mouseup", () => {
  if (isDrawingPitch) {
    isDrawingPitch = false;
    updateAutotunePreview();
  }
});

$("#btn-pitch-reset").addEventListener("click", () => {
  state.editedF0 = [...state.origF0];
  state.pitchEditedByUser = false;
  updateAutotunePreview();
});

$("#btn-pitch-smooth").addEventListener("click", () => {
  if (state.editedF0.length < 5) return;
  const src = [...state.editedF0];
  for (let i = 2; i < src.length - 2; i++) {
    if (src[i] > 1) {
      const win = src.slice(i - 2, i + 3).filter((x) => x > 1);
      if (win.length) state.editedF0[i] = win.reduce((a, b) => a + b, 0) / win.length;
    }
  }
  state.pitchEditedByUser = true;
  updateAutotunePreview();
});

$("#btn-pitch-preview").addEventListener("click", async () => {
  const f0 = state.previewF0.length ? state.previewF0 : state.editedF0;
  if (!f0.length) return alert("Analyze a reference clip first.");
  const res = await fetch("/api/pitch/debug-audio", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ f0_hz: f0, frame_rate_hz: state.f0FrameRate }),
  });
  const blob = await res.blob();
  const player = $("#pitch-preview-player");
  player.src = URL.createObjectURL(blob);
  player.classList.remove("hidden");
  player.play();
});

function updateAutotunePreview() {
  if (!state.editedF0.length) { drawPianoRoll(); return; }
  const shift = getEffectivePitchShift();
  const enabled = $("#chk-autotune").checked;

  if (!enabled) {
    const fac = Math.pow(2, shift / 12);
    state.previewF0 = state.editedF0.map((x) => (x > 0 ? x * fac : 0));
    drawPianoRoll();
    return;
  }

  clearTimeout(state.autotuneTimer);
  state.autotuneTimer = setTimeout(async () => {
    try {
      const res = await api("/api/pitch/autotune-preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          f0_hz: state.editedF0,
          pitch_shift_semitones: shift,
          key: $("#at-key").value,
          scale: $("#at-scale").value,
          strength: parseFloat($("#rng-at-strength").value) / 100,
          retune_speed_ms: parseFloat($("#rng-at-speed").value),
          preserve_vibrato: parseFloat($("#rng-at-vib").value) / 100,
          frame_rate_hz: state.f0FrameRate,
        }),
      });
      state.previewF0 = res.f0_tuned_hz;
      $("#detected-key-pill").textContent = `Active Scale: ${res.key} ${res.scale}`;
      drawPianoRoll();
    } catch (_) {}
  }, 120);
}

// Classic TalkNet "Change input pitch" toggle + synced slider/number dial/reset
function clampPitchShift(val) {
  const n = parseFloat(val);
  if (!Number.isFinite(n)) return 0;
  return Math.max(-12, Math.min(12, Math.round(n)));
}

function syncPitchShiftMuted() {
  const wrap = $("#pitch-shift-controls");
  const chk = $("#chk-pitch-shift");
  if (!wrap || !chk) return;
  wrap.classList.toggle("is-muted", !chk.checked);
}

function getEffectivePitchShift() {
  const chk = $("#chk-pitch-shift");
  if (chk && !chk.checked) return 0;
  const raw = $("#num-shift")?.value ?? $("#rng-shift")?.value ?? "0";
  return clampPitchShift(raw);
}

function setPitchShiftUI(val, { autoCheck = true, refresh = true } = {}) {
  const clamped = clampPitchShift(val);
  const rng = $("#rng-shift");
  const num = $("#num-shift");
  const chk = $("#chk-pitch-shift");
  if (rng) rng.value = String(clamped);
  if (num) num.value = String(clamped);
  if (autoCheck && chk) chk.checked = clamped !== 0;
  syncPitchShiftMuted();
  if (refresh) updateAutotunePreview();
}

$("#chk-pitch-shift")?.addEventListener("change", () => {
  syncPitchShiftMuted();
  updateAutotunePreview();
});

$("#rng-shift")?.addEventListener("input", (e) => {
  const clamped = clampPitchShift(e.target.value);
  const num = $("#num-shift");
  const chk = $("#chk-pitch-shift");
  if (num) num.value = String(clamped);
  if (chk && clamped !== 0) chk.checked = true;
  syncPitchShiftMuted();
  updateAutotunePreview();
});

$("#num-shift")?.addEventListener("input", (e) => {
  const raw = parseFloat(e.target.value);
  if (!Number.isFinite(raw)) return;
  const clamped = Math.max(-12, Math.min(12, Math.round(raw)));
  const rng = $("#rng-shift");
  const chk = $("#chk-pitch-shift");
  if (rng) rng.value = String(clamped);
  if (chk && clamped !== 0) chk.checked = true;
  syncPitchShiftMuted();
  updateAutotunePreview();
});

$("#num-shift")?.addEventListener("change", (e) => {
  const clamped = clampPitchShift(e.target.value);
  e.target.value = String(clamped);
  const rng = $("#rng-shift");
  const chk = $("#chk-pitch-shift");
  if (rng) rng.value = String(clamped);
  if (chk && clamped !== 0) chk.checked = true;
  syncPitchShiftMuted();
  updateAutotunePreview();
});

$("#btn-shift-reset")?.addEventListener("click", () => {
  setPitchShiftUI(0, { autoCheck: true });
});

syncPitchShiftMuted();

// Wire sliders & autotune inputs
[
  ["#rng-at-strength", "#lbl-at-strength", -1],
  ["#rng-at-speed", "#lbl-at-speed", -1],
  ["#rng-at-vib", "#lbl-at-vib", -1],
  ["#rng-rvc-idx", "#lbl-rvc-idx", -1],
  ["#rng-rvc-prot", "#lbl-rvc-prot", -1],
  ["#rng-rvc-key", "#lbl-rvc-key", -1],
  ["#rng-rvc-cons", "#lbl-rvc-cons", 2],
  ["#rng-rvc-refblend", "#lbl-rvc-refblend", 2],
  ["#rng-vox-steps", "#lbl-vox-steps", -1],
  ["#rng-vox-cfg", "#lbl-vox-cfg", 1],
  ["#rng-seedvc-steps", "#lbl-seedvc-steps", -1],
  ["#rng-seedvc-cfg", "#lbl-seedvc-cfg", 2],
  ["#rng-seedvc-len", "#lbl-seedvc-len", 2],
].forEach(([rng, lbl, dec]) => {
  const el = $(rng);
  if (!el) return;
  el.addEventListener("input", () => {
    $(lbl).textContent = dec > 0 ? parseFloat(el.value).toFixed(dec) : el.value;
    if (rng.startsWith("#rng-at")) updateAutotunePreview();
  });
});
["#chk-autotune", "#at-key", "#at-scale"].forEach((s) => $(s).addEventListener("change", updateAutotunePreview));

// ---------------- Generate ----------------
async function doGenerate() {
  const voice_id = $("#voice-select").value;
  const transcript = $("#transcript").value.trim();
  const disable_reference = $("#chk-dra").checked;
  const engine = $("#synth-engine")?.value || ($("#chk-direct-rvc")?.checked ? "direct_rvc" : "talknet");
  const direct_rvc = engine === "direct_rvc" || !!($("#chk-direct-rvc") && $("#chk-direct-rvc").checked);

  if (engine === "direct_rvc") {
    if (!voice_id && !$("#rvc-select").value) return alert("Select a voice with paired RVC or choose an RVC .pth model.");
    if (!state.refPath) return alert("Direct RVC requires selecting or uploading Reference Audio first.");
  } else if (engine === "voxcpm2") {
    if (!transcript) return alert("Enter a transcript or lyrics for VoxCPM2.");
  } else if (engine === "seedvc_v1_f0") {
    if (!voice_id) return alert("Select a voice first.");
    if (!state.refPath) return alert("Seed-VC V1 44 kHz F0 requires selecting or uploading Reference Audio first.");
  } else {
    if (!voice_id) return alert("Select a voice first.");
    if (!transcript) return alert("Enter a transcript.");
    if (!disable_reference && !state.refPath) return alert("Select/upload reference audio, or enable Text-Only (DRA).");
  }

  const btn = $("#btn-generate");
  btn.disabled = true;
  if (engine === "direct_rvc") btn.textContent = "Converting via Direct RVC...";
  else if (engine === "voxcpm2") btn.textContent = "Synthesizing with VoxCPM2 (48 kHz)...";
  else if (engine === "seedvc_v1_f0") btn.textContent = "Converting with Seed-VC V1 44 kHz F0...";
  else btn.textContent = "Generating...";
  try {
    const payload = {
      voice_id: voice_id || "",
      transcript,
      reference_audio_path: (engine === "talknet" && disable_reference) ? null : state.refPath,
      disable_reference: engine === "talknet" ? disable_reference : false,
      direct_rvc,
      engine,
      pitch_shift_semitones: getEffectivePitchShift(),
      speed: parseFloat($("#num-speed").value || "1.0"),
      pitch_extractor: $("#pitch-extractor").value,
      custom_f0_hz: state.pitchEditedByUser ? state.editedF0 : null,
      custom_f0_frame_rate: state.f0FrameRate,
      autotune: {
        enabled: $("#chk-autotune").checked,
        mode: $("#at-mode").value,
        key: $("#at-key").value,
        scale: $("#at-scale").value,
        strength: parseFloat($("#rng-at-strength").value) / 100,
        retune_speed_ms: parseFloat($("#rng-at-speed").value),
        preserve_vibrato: parseFloat($("#rng-at-vib").value) / 100,
      },
      use_srec: $("#chk-srec").checked,
      use_superres: $("#superres-mode").value !== "off",
      superres_mode: $("#superres-mode").value,
      fix_ay_diphthongs: $("#chk-fix-ay").checked,
      normalize_output: $("#chk-norm").checked,
      rvc: {
        enabled: $("#chk-rvc").checked,
        model_path: $("#rvc-select").value || null,
        f0_up_key: parseFloat($("#rng-rvc-key").value),
        index_rate: parseFloat($("#rng-rvc-idx").value),
        protect: parseFloat($("#rng-rvc-prot").value),
        f0_lock: $("#chk-rvc-f0lock").checked,
        consonant_clarity: parseFloat($("#rng-rvc-cons")?.value || "0"),
        ref_blend: parseFloat($("#rng-rvc-refblend")?.value || "0"),
      },
      voxcpm2: {
        mode: $("#vox-mode")?.value || "prompt_lora",
        style_prompt: ($("#vox-style")?.value || "").trim(),
        cfg_value: parseFloat($("#rng-vox-cfg")?.value || "2.0"),
        inference_timesteps: parseInt($("#rng-vox-steps")?.value || "25", 10),
        seed: parseInt($("#num-vox-seed")?.value || "-1", 10),
      },
      seedvc: {
        auto_f0_adjust: $("#chk-seedvc-autof0") ? $("#chk-seedvc-autof0").checked : true,
        diffusion_steps: parseInt($("#rng-seedvc-steps")?.value || "45", 10),
        inference_cfg_rate: parseFloat($("#rng-seedvc-cfg")?.value || "0.7"),
        length_adjust: parseFloat($("#rng-seedvc-len")?.value || "1.0"),
        semi_tone_shift: Math.round(getEffectivePitchShift()),
      },
      output_format: $("#out-format").value,
      output_sample_rate: $("#out-sr").value ? parseInt($("#out-sr").value, 10) : null,
    };

    const res = await api("/api/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    $("#arpa-box").textContent = res.arpa;
    $("#output-box").classList.remove("hidden");
    const aud = $("#output-audio");
    aud.src = res.audio_url;
    aud.play().catch(() => {});
    const dl = $("#btn-download");
    dl.href = res.audio_url;
    dl.download = res.filename;

    const tm = Object.entries(res.timings_ms)
      .map(([k, v]) => `<span>${k}: <b>${v}ms</b></span>`)
      .join(" · ");
    const rvcTag = res.used_rvc ? " · RVC ON" : "";
    $("#output-timings").innerHTML = `${tm} · ${res.sample_rate} Hz${rvcTag}`;

    loadHistory();
  } catch (err) {
    alert(`Synthesis error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate Voice";
  }
}

$("#btn-generate").addEventListener("click", doGenerate);
window.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && $("#tab-synth").classList.contains("active")) {
    e.preventDefault();
    doGenerate();
  }
});

// ---------------- Dedicated History & Archive Tab ----------------
async function loadHistory() {
  const data = await api(`/api/history?limit=150&archived=${state.historyArchived ? "true" : "false"}`);
  state.historyItems = data.items || [];
  renderHistoryList();
}

function formatHistoryTime(ts) {
  if (!ts) return "--";
  const d = new Date(Number(ts) * 1000);
  if (Number.isNaN(d.getTime())) return "--";
  return d.toLocaleString([], {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

function renderHistoryList() {
  const list = $("#history-list");
  if (!list) return;
  const q = ($("#history-search")?.value || "").trim().toLowerCase();
  const filtered = q
    ? state.historyItems.filter(
        (it) =>
          (it.voice_name || "").toLowerCase().includes(q) ||
          (it.transcript || "").toLowerCase().includes(q) ||
          (it.filename || "").toLowerCase().includes(q)
      )
    : state.historyItems;

  if ($("#history-count")) {
    $("#history-count").textContent = `${filtered.length} ${state.historyArchived ? "archived" : "active"} clip(s)`;
  }
  if (!filtered.length) {
    list.innerHTML = `<p class="hint">${
      state.historyArchived ? "No clips in the archive folder yet." : "Generated clips appear here automatically."
    }</p>`;
    return;
  }

  list.innerHTML = filtered
    .map((it) => {
      const audioSrc = it.audio_url || `${state.historyArchived ? "/api/outputs/archived" : "/api/outputs"}/${encodeURIComponent(it.filename)}`;
      const dateStr = formatHistoryTime(it.timestamp);
      const dur = it.duration_sec != null ? `${it.duration_sec}s` : "";
      const sr = it.sample_rate ? `${Math.round(it.sample_rate / 1000)}k` : "";
      const meta = [dur, sr].filter(Boolean).join(" · ");
      return `
    <div class="history-item">
      <span class="h-date" title="${(it.filename || "").replace(/"/g, "&quot;")}">${dateStr}</span>
      <span class="h-voice" title="${(it.voice_name || "").replace(/"/g, "&quot;")}">${it.voice_name}${it.used_rvc ? " +RVC" : ""}</span>
      <span class="h-meta">${meta}</span>
      <span class="h-text" title="${(it.transcript || "").replace(/"/g, "&quot;")}">${it.transcript || ""}</span>
      <audio controls preload="none" src="${audioSrc}"></audio>
      <div class="h-actions">
        <button class="btn btn-secondary btn-sm" data-reload='${encodeURIComponent(JSON.stringify(it.settings || {}))}'>Reload</button>
        <a class="btn btn-ghost btn-sm" href="${audioSrc}" download="${it.filename}">Save</a>
        <button class="btn btn-ghost btn-sm" data-arch-id="${it.id}">${state.historyArchived ? "Restore" : "Archive"}</button>
        <button class="btn btn-danger btn-sm" data-del-id="${it.id}" data-del-name="${(it.filename || it.id).replace(/"/g, "&quot;")}">Delete</button>
      </div>
    </div>`;
    })
    .join("");

  list.querySelectorAll("[data-reload]").forEach((b) => {
    b.addEventListener("click", () => {
      const s = JSON.parse(decodeURIComponent(b.dataset.reload));
      if (s.voice_id) $("#voice-select").value = s.voice_id;
      $("#transcript").value = s.transcript || "";
      $("#chk-dra").checked = !!s.disable_reference;
      $("#ref-card").style.opacity = $("#chk-dra").checked ? "0.45" : "1";
      setPitchShiftUI(s.pitch_shift_semitones || 0, { autoCheck: true });
      $("#chk-srec").checked = !!s.use_srec;
      if (s.superres_mode) {
        $("#superres-mode").value = s.superres_mode;
      } else {
        $("#superres-mode").value = s.use_superres === false ? "off" : "novasr";
      }
      $("#chk-fix-ay").checked = s.fix_ay_diphthongs !== false;
      onVoiceSelected();
      if ($("#chk-direct-rvc")) $("#chk-direct-rvc").checked = !!s.direct_rvc;
      if (s.autotune) {
        $("#chk-autotune").checked = !!s.autotune.enabled;
        $("#at-mode").value = s.autotune.mode || "pre";
        $("#at-key").value = s.autotune.key || "auto";
        $("#at-scale").value = s.autotune.scale || "chromatic";
      }
      if (s.rvc) {
        $("#chk-rvc").checked = !!s.rvc.enabled;
        $("#chk-rvc-f0lock").checked = s.rvc.f0_lock !== false;
        if ($("#rng-rvc-cons")) {
          const cc = Number(s.rvc.consonant_clarity || 0);
          $("#rng-rvc-cons").value = cc;
          if ($("#lbl-rvc-cons")) $("#lbl-rvc-cons").textContent = cc.toFixed(2);
        }
        if ($("#rng-rvc-refblend")) {
          const rb = Number(s.rvc.ref_blend || 0);
          $("#rng-rvc-refblend").value = rb;
          if ($("#lbl-rvc-refblend")) $("#lbl-rvc-refblend").textContent = rb.toFixed(2);
        }
      }
      const synthTab = $(`#main-tabs .tab[data-tab="synth"]`);
      if (synthTab) synthTab.click();
    });
  });

  list.querySelectorAll("[data-arch-id]").forEach((b) => {
    b.addEventListener("click", async () => {
      const id = b.dataset.archId;
      const ep = state.historyArchived ? `/api/history/${encodeURIComponent(id)}/unarchive` : `/api/history/${encodeURIComponent(id)}/archive`;
      await api(ep, { method: "POST" });
      await loadHistory();
    });
  });

  list.querySelectorAll("[data-del-id]").forEach((b) => {
    b.addEventListener("click", () => {
      const id = b.dataset.delId;
      const fn = b.dataset.delName;
      askConfirm(
        "Delete Audio Clip",
        `Permanently delete audio clip '${fn}' from disk? You can cancel and use Archive instead.`,
        async () => {
          await api(`/api/history/${encodeURIComponent(id)}?archived=${state.historyArchived ? "true" : "false"}`, {
            method: "DELETE",
          });
          await loadHistory();
        },
        false
      );
    });
  });
}

if ($("#history-filter-active")) {
  $("#history-filter-active").addEventListener("click", () => {
    state.historyArchived = false;
    $("#history-filter-active").className = "btn btn-primary btn-sm";
    $("#history-filter-archived").className = "btn btn-ghost btn-sm";
    loadHistory();
  });
}
if ($("#history-filter-archived")) {
  $("#history-filter-archived").addEventListener("click", () => {
    state.historyArchived = true;
    $("#history-filter-archived").className = "btn btn-primary btn-sm";
    $("#history-filter-active").className = "btn btn-ghost btn-sm";
    loadHistory();
  });
}
if ($("#history-search")) $("#history-search").addEventListener("input", renderHistoryList);
$("#btn-refresh-history").addEventListener("click", loadHistory);

// ---------------- Double-Confirmation Modal & Fullscreen Train Animation ----------------
let _confirmState = { fn: null, doubleStep: true, step: 1, title: "", msg: "" };

function askConfirm(title, message, onConfirm, doubleStep = true) {
  _confirmState = { fn: onConfirm, doubleStep, step: 1, title, msg: message };
  $("#confirm-title").textContent = title;
  $("#confirm-body").textContent = message;
  if (doubleStep) {
    $("#confirm-step-badge").textContent = "Step 1 of 2";
    $("#confirm-step-badge").classList.remove("hidden");
    $("#confirm-next").classList.remove("hidden");
    $("#confirm-final").classList.add("hidden");
  } else {
    $("#confirm-step-badge").classList.add("hidden");
    $("#confirm-next").classList.add("hidden");
    $("#confirm-final").classList.remove("hidden");
  }
  $("#confirm-modal").classList.remove("hidden");
}

if ($("#confirm-cancel")) {
  $("#confirm-cancel").addEventListener("click", () => {
    $("#confirm-modal").classList.add("hidden");
    _confirmState.fn = null;
  });
}
if ($("#confirm-next")) {
  $("#confirm-next").addEventListener("click", () => {
    _confirmState.step = 2;
    $("#confirm-step-badge").textContent = "Step 2 of 2 (Final)";
    $("#confirm-body").textContent = `FINAL WARNING: ${_confirmState.msg} This cannot be undone.`;
    $("#confirm-next").classList.add("hidden");
    $("#confirm-final").classList.remove("hidden");
  });
}
if ($("#confirm-final")) {
  $("#confirm-final").addEventListener("click", async () => {
    const fn = _confirmState.fn;
    $("#confirm-modal").classList.add("hidden");
    _confirmState.fn = null;
    if (fn) {
      try {
        await fn();
      } catch (err) {
        alert(`Delete error: ${err.message}`);
      }
    }
  });
}

let _launchOverlayTimer = null;
function playTrainLaunchAnimation(title = "TRAINING LAUNCHED", subtitle = "Preparing 48 kHz studio pipeline...") {
  const el = $("#train-launch-overlay");
  if (!el) return;
  $("#train-launch-title").textContent = title;
  $("#train-launch-sub").textContent = subtitle;
  el.classList.add("hidden");
  void el.offsetWidth;
  el.classList.remove("hidden");
  clearTimeout(_launchOverlayTimer);
  _launchOverlayTimer = setTimeout(() => {
    el.classList.add("hidden");
  }, 1550);
}

// ---------------- Easy Train Wizard ----------------
const trainDrop = $("#train-dropzone");
const trainFileIn = $("#train-file-input");
trainDrop.addEventListener("click", () => trainFileIn.click());
trainDrop.addEventListener("dragover", (e) => { e.preventDefault(); trainDrop.classList.add("dragover"); });
trainDrop.addEventListener("dragleave", () => trainDrop.classList.remove("dragover"));
trainDrop.addEventListener("drop", (e) => {
  e.preventDefault();
  trainDrop.classList.remove("dragover");
  if (e.dataTransfer.files.length) uploadTrainFiles(e.dataTransfer.files);
});
trainFileIn.addEventListener("change", () => {
  if (trainFileIn.files.length) uploadTrainFiles(trainFileIn.files);
});

function getProjectName() {
  const n = $("#train-project-name").value.trim();
  if (!n) {
    alert("Enter a Voice / Project name in Step 1 first.");
    return null;
  }
  return n;
}

async function loadTrainProjects() {
  const data = await api("/api/train/projects");
  state.trainProjects = data.projects || [];
  const curName = $("#train-project-name")?.value.trim() || "";
  const sel = $("#train-existing-projects");
  if (sel) {
    sel.innerHTML =
      `<option value="">Load existing project...</option>` +
      state.trainProjects
        .map((p) => {
          const tag = p.resume_info?.has_rvc_resume ? ` · Resume RVC ep ${p.resume_info.rvc_resume_epoch || "?"}` : (p.resume_info?.has_talknet ? " · Saved" : "");
          return `<option value="${p.project}">${p.project} (${p.enabled_clips} clips, ${p.total_minutes}m${tag})</option>`;
        })
        .join("");
    if (curName && state.trainProjects.some((p) => p.project === curName)) {
      sel.value = curName;
    }
  }
  const matched = state.trainProjects.find((p) => p.project.toLowerCase() === curName.toLowerCase());
  if (matched) renderResumeUi(matched);
  else renderResumeUi(null);
  renderSessionsTable();
}

$("#train-existing-projects").addEventListener("change", async (e) => {
  if (!e.target.value) return;
  $("#train-project-name").value = e.target.value;
  await loadTrainClips();
});
if ($("#train-project-name")) {
  $("#train-project-name").addEventListener("input", () => {
    const val = $("#train-project-name").value.trim().toLowerCase();
    const matched = state.trainProjects.find((p) => p.project.toLowerCase() === val);
    renderResumeUi(matched || null);
  });
}

async function uploadTrainFiles(fileList) {
  let name = $("#train-project-name").value.trim();
  if (!name && fileList.length) {
    const stem = fileList[0].name
      .replace(/\.[^/.]+$/, "")
      .replace(/[^A-Za-z0-9_-]+/g, "_")
      .replace(/^_+|_+$/g, "");
    name = stem || "MyVoice";
    $("#train-project-name").value = name;
  }
  if (!name) return;
  const fd = new FormData();
  for (const f of fileList) fd.append("files", f, f.name);
  $("#train-stats-bar").textContent = `Uploading ${fileList.length} file(s)...`;
  try {
    const res = await api(`/api/train/projects/${encodeURIComponent(name)}/upload`, { method: "POST", body: fd });
    renderTrainStats(res.stats);
    loadTrainProjects();
  } finally {
    if (trainFileIn) trainFileIn.value = "";
  }
}

if ($("#btn-toggle-advanced")) {
  $("#btn-toggle-advanced").addEventListener("click", () => {
    const drawer = $("#advanced-train-drawer");
    const isHidden = drawer.classList.toggle("hidden");
    $("#btn-toggle-advanced").innerHTML = isHidden ? "Advanced Train &#9662;" : "Hide Advanced &#9652;";
    $("#btn-toggle-advanced").setAttribute("aria-expanded", String(!isHidden));
  });
}

if ($("#train-device")) {
  $("#train-device").addEventListener("change", async () => {
    const td = $("#train-device").value;
    if ($("#cfg-train-device")) $("#cfg-train-device").value = td;
    try {
      await api("/api/system/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ train_device: td }),
      });
    } catch (_) {}
  });
}

function updateTrainStepper(stats) {
  const s1 = $("#step-chip-1"), s2 = $("#step-chip-2"), s3 = $("#step-chip-3"), s4 = $("#step-chip-4");
  if (!s1 || !stats) return;
  const rCount = (stats.raw_files || []).length;
  s1.classList.toggle("done", rCount > 0 || stats.total_clips > 0);
  s1.lastElementChild.textContent = rCount > 0 ? `${rCount} file(s)` : (stats.total_clips > 0 ? "Clips present" : "Upload audio");

  s2.classList.toggle("done", !!stats.ready_for_rvc || stats.enabled_clips > 0);
  s2.lastElementChild.textContent = stats.enabled_clips > 0 ? `${stats.enabled_clips} (${stats.total_minutes}m)` : "Not sliced";

  const tMode = $("#train-mode")?.value || "talknet_and_rvc";
  const needsTxt = tMode !== "rvc_only" && tMode !== "seedvc_v1_f0";
  s3.classList.toggle("done", !needsTxt || !!stats.ready_for_talknet);
  s3.lastElementChild.textContent = !needsTxt ? "Skipped (Audio-Only)" : (stats.transcribed_clips > 0 ? `${stats.transcribed_clips}/${stats.enabled_clips}` : "Not transcribed");

  s4.classList.toggle("done", stats.total_seconds >= 60);
  s4.lastElementChild.textContent = stats.quality_tier || "--";
}

function renderResumeUi(stats) {
  const btn = $("#btn-train-resume");
  const delBtn = $("#btn-train-delete-project");
  const hint = $("#train-resume-hint");
  const ri = stats?.resume_info;
  if (btn) {
    btn.disabled = !(ri && ri.can_resume);
    btn.title = ri ? ri.summary : "Pick an existing project with saved TalkNet or RVC progress to continue training.";
  }
  if (delBtn) {
    delBtn.classList.toggle("hidden", !(stats && stats.project));
  }
  if (hint) {
    hint.textContent = ri && ri.can_resume
      ? `Checkpoint detected (${ri.summary}): click Resume Training to continue without losing progress.`
      : "Auto-slices 48 kHz clips, transcribes with Whisper, cleans bad takes, and stops automatically at peak quality.";
  }
}

function renderTrainStats(stats) {
  if (!stats) return;
  $("#train-stats-bar").textContent =
    `Project: ${stats.project} | Raw files: ${stats.raw_files.length} | Clips: ${stats.enabled_clips}/${stats.total_clips} | Transcribed: ${stats.transcribed_clips} | Total: ${stats.total_minutes} min (${stats.quality_tier || "Ready"})`;
  const wb = $("#train-warnings");
  if (stats.warnings && stats.warnings.length) {
    wb.textContent = stats.warnings.join(" | ");
    wb.classList.remove("hidden");
  } else {
    wb.classList.add("hidden");
  }
  renderResumeUi(stats);
  updateTrainStepper(stats);
}

async function loadTrainClips() {
  const name = $("#train-project-name").value.trim();
  if (!name) return;
  const data = await api(`/api/train/projects/${encodeURIComponent(name)}/clips`);
  renderTrainStats(data.stats);
  state.trainClips = data.clips || [];
  const tbody = $("#train-clips-tbody");
  if (!state.trainClips.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="muted center">No sliced clips yet. Click Auto-Slice in Step 2 or use 1-Click Auto-Prepare above.</td></tr>`;
    return;
  }
  tbody.innerHTML = state.trainClips
    .map(
      (c, i) => `
    <tr>
      <td class="col-use"><input type="checkbox" class="clip-en" data-i="${i}" ${c.enabled ? "checked" : ""} /></td>
      <td class="col-clip"><audio controls preload="none" class="clip-audio" src="/api/train/projects/${encodeURIComponent(name)}/clip/${encodeURIComponent(c.filename)}"></audio></td>
      <td class="col-dur">${c.duration_sec}s</td>
      <td class="col-text"><input type="text" class="input clip-txt" data-i="${i}" value="${(c.text || "").replace(/"/g, "&quot;")}" /></td>
      <td class="col-align">${c.align_score != null ? c.align_score : "--"}</td>
      <td class="col-flags">${(c.flags || []).map((f) => `<span class="badge badge-flag">${f}</span>`).join(" ")}${c.oov_words && c.oov_words.length ? ` <span class="hint">(${c.oov_words.join(", ")})</span>` : ""}</td>
    </tr>`
    )
    .join("");
}

$("#btn-train-reload-clips").addEventListener("click", loadTrainClips);
$("#btn-train-autoclean").addEventListener("click", async () => {
  const name = getProjectName();
  if (!name) return;
  const res = await api(`/api/train/projects/${encodeURIComponent(name)}/auto-clean`, { method: "POST" });
  renderTrainStats(res.stats);
  await loadTrainClips();
});
$("#btn-train-save-clips").addEventListener("click", async () => {
  const name = getProjectName();
  if (!name) return;
  const clips = state.trainClips.map((c, i) => ({
    id: c.id,
    text: $(`.clip-txt[data-i="${i}"]`).value,
    enabled: $(`.clip-en[data-i="${i}"]`).checked,
  }));
  const res = await api(`/api/train/projects/${encodeURIComponent(name)}/clips`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clips }),
  });
  renderTrainStats(res.stats);
  await loadTrainClips();
});

$("#btn-train-slice").addEventListener("click", async () => {
  const name = getProjectName();
  if (!name) return;
  await api(`/api/train/projects/${encodeURIComponent(name)}/slice`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ min_sec: 1.5, max_sec: 9.5, silence_db: -38.0 }),
  });
  startPollingTrainJob();
});

$("#btn-train-transcribe").addEventListener("click", async () => {
  const name = getProjectName();
  if (!name) return;
  await api(`/api/train/projects/${encodeURIComponent(name)}/transcribe`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      language: "en",
      score_alignment: true,
      train_device: $("#train-device")?.value || "same",
    }),
  });
  startPollingTrainJob();
});

function buildTrainRequestBody(name) {
  return {
    voice_name: name,
    mode: $("#train-mode").value,
    preset: $("#train-preset").value,
    talknet_sample_rate: parseInt($("#train-talknet-sr").value || "22050", 10),
    warmstart_voice_id: $("#train-warmstart").value || null,
    freeze_lower_blocks: parseInt($("#train-freeze-blocks")?.value || "0", 10),
    spect_epochs: parseInt($("#train-spect-epochs")?.value || "0", 10),
    rvc_epochs: parseInt($("#train-rvc-epochs")?.value || "0", 10),
    early_stop_patience: parseInt($("#train-patience")?.value || "0", 10),
    auto_stop: $("#train-auto-stop") ? $("#train-auto-stop").checked : true,
    batch_size: parseInt($("#train-batch").value || "0", 10),
    rvc_sample_rate: parseInt($("#train-rvc-sr").value || "48000", 10),
    rvc_batch_size: parseInt($("#train-rvc-batch").value || "0", 10),
    rvc_pretrain: $("#train-rvc-pretrain")?.value || "titan",
    voxcpm2_rank: parseInt($("#train-vox-rank")?.value || "64", 10),
    voxcpm2_steps: parseInt($("#train-vox-steps")?.value || "0", 10),
    voxcpm2_auto_tags: $("#train-vox-autotags") ? $("#train-vox-autotags").checked : true,
    seedvc_steps: parseInt($("#train-seedvc-steps")?.value || "0", 10),
    train_device: $("#train-device")?.value || "same",
  };
}

$("#btn-train-auto").addEventListener("click", async () => {
  const name = getProjectName();
  if (!name) return;
  try {
    await api(`/api/train/projects/${encodeURIComponent(name)}/auto-train`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildTrainRequestBody(name)),
    });
    playTrainLaunchAnimation("TRAINING LAUNCHED", `Auto-preparing & training '${name}' (48 kHz output)...`);
    startPollingTrainJob();
  } catch (err) {
    alert(err.message);
  }
});

if ($("#btn-train-resume")) {
  $("#btn-train-resume").addEventListener("click", async () => {
    const name = getProjectName();
    if (!name) return;
    try {
      await api(`/api/train/projects/${encodeURIComponent(name)}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildTrainRequestBody(name)),
      });
      playTrainLaunchAnimation("RESUMING TRAINING", `Continuing '${name}' from saved checkpoint...`);
      startPollingTrainJob();
    } catch (err) {
      alert(err.message);
    }
  });
}

if ($("#btn-train-delete-project")) {
  $("#btn-train-delete-project").addEventListener("click", () => {
    const name = getProjectName();
    if (!name) return;
    askConfirm(
      "Delete Training Session",
      `Delete training session '${name}' (all uploaded raw audio, sliced 48k clips, and resume checkpoints)?`,
      async () => {
        await api(`/api/train/projects/${encodeURIComponent(name)}`, { method: "DELETE" });
        $("#train-project-name").value = "";
        $("#train-clips-tbody").innerHTML = `<tr><td colspan="6" class="muted center">No sliced clips yet.</td></tr>`;
        $("#train-stats-bar").textContent = "Training session deleted.";
        await loadTrainProjects();
      },
      true
    );
  });
}

$("#btn-train-start").addEventListener("click", async () => {
  const name = getProjectName();
  if (!name) return;
  try {
    await api(`/api/train/projects/${encodeURIComponent(name)}/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildTrainRequestBody(name)),
    });
    playTrainLaunchAnimation("TRAINING LAUNCHED", `Training '${name}' on clips at 48 kHz...`);
    startPollingTrainJob();
  } catch (err) {
    alert(err.message);
  }
});

if ($("#btn-train-stop-early")) {
  $("#btn-train-stop-early").addEventListener("click", async () => {
    $("#btn-train-stop-early").disabled = true;
    $("#btn-train-stop-early").textContent = "Stopping Early...";
    try {
      await api("/api/train/stop-early", { method: "POST" });
      $("#train-job-msg").textContent = "Finishing current epoch cleanly and restoring best checkpoint...";
    } catch (_) {}
  });
}

$("#btn-train-cancel").addEventListener("click", async () => {
  await api("/api/train/cancel", { method: "POST" });
});

$("#btn-test-trained").addEventListener("click", () => {
  const r = state.lastTrainedResult;
  if (r && r.voice_id) {
    $("#voice-select").value = r.voice_id;
    $("#chk-rvc").checked = !!r.rvc_model;
    onVoiceSelected();
  } else if (r && r.rvc_model) {
    $("#rvc-select").value = r.rvc_model;
    $("#chk-rvc").checked = true;
  }
  const synthTab = $(`#main-tabs .tab[data-tab="synth"]`);
  if (synthTab) synthTab.click();
});

function drawLossChart(history, metrics = null) {
  const c = $("#loss-canvas");
  if (!c) return;
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  const sumEl = $("#loss-summary");
  if (!history || !history.length) {
    if (sumEl) sumEl.textContent = "";
    return;
  }

  // Scope chart to the active stage so warmup spikes don't flatten fine-tune curves
  const curStage = history[history.length - 1].stage;
  const pts = history.filter((h) => h.stage === curStage);
  if (pts.length < 1) return;

  const last = pts[pts.length - 1];
  const m = metrics || last;
  if (sumEl) {
    const valPts = pts.filter((p) => p.val_loss != null);
    const latestVal = m.val_loss ?? (valPts.length ? valPts[valPts.length - 1].val_loss : null);
    const parts = [
      `Stage: ${curStage}`,
      `Ep ${m.epoch ?? last.epoch}/${m.total_epochs ?? last.total_epochs ?? "?"}`,
      `Train: ${Number(last.loss).toFixed(4)}`,
    ];
    if (latestVal != null) parts.push(`${curStage === "rvc_train" ? "Smooth" : "Val"}: ${Number(latestVal).toFixed(4)}`);
    if (m.best_loss != null && m.best_epoch != null) parts.push(`Best: ${Number(m.best_loss).toFixed(4)}@${m.best_epoch}`);
    if (m.max_patience && m.patience != null) parts.push(`Wait: ${m.patience}/${m.max_patience}`);
    if (m.lr != null) parts.push(`LR: ${Number(m.lr).toExponential(1)}`);
    sumEl.textContent = parts.join(" | ");
  }

  if (pts.length < 2) return;

  const light = isLightTheme();
  const trainVals = pts.map((h) => h.loss);
  const valPts = pts.map((h, i) => ({ i, v: h.val_loss, ep: h.epoch })).filter((p) => p.v != null);
  const allVals = trainVals.concat(valPts.map((p) => p.v));
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals, minV + 1e-4);

  const padL = 52, padR = 14, padT = 22, padB = 18;
  const plotW = c.width - padL - padR;
  const plotH = c.height - padT - padB;
  const xAt = (i) => padL + (i / Math.max(1, pts.length - 1)) * plotW;
  const yAt = (v) => padT + (1 - (v - minV) / (maxV - minV)) * plotH;

  // Subtle horizontal gridlines + Y labels
  ctx.strokeStyle = light ? "rgba(15,23,42,0.08)" : "rgba(255,255,255,0.07)";
  ctx.fillStyle = light ? "#64748b" : "#94a3b8";
  ctx.font = "10px monospace";
  ctx.lineWidth = 1;
  [0, 0.5, 1].forEach((frac) => {
    const v = minV + frac * (maxV - minV);
    const y = yAt(v);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(c.width - padR, y);
    ctx.stroke();
    ctx.fillText(v.toFixed(3), 6, y + 3);
  });

  // Train Loss (cyan)
  const trainColor = light ? "#0284c7" : "#22d3ee";
  ctx.strokeStyle = trainColor;
  ctx.lineWidth = 2;
  ctx.beginPath();
  pts.forEach((p, i) => {
    const x = xAt(i), y = yAt(p.loss);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Validation Loss (green)
  const valColor = light ? "#16a34a" : "#4ade80";
  if (valPts.length >= 2) {
    ctx.strokeStyle = valColor;
    ctx.lineWidth = 2;
    ctx.beginPath();
    valPts.forEach((p, idx) => {
      const x = xAt(p.i), y = yAt(p.v);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  // Highlight Best Saved Epoch marker
  const bestEp = m.best_epoch;
  if (bestEp != null) {
    const bi = pts.findIndex((p) => p.epoch === bestEp);
    if (bi >= 0) {
      const bv = pts[bi].val_loss ?? pts[bi].loss;
      const bx = xAt(bi), by = yAt(bv);
      ctx.fillStyle = light ? "#d97706" : "#fbbf24";
      ctx.beginPath();
      ctx.arc(bx, by, 4, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Compact top legend
  ctx.font = "11px sans-serif";
  let lx = padL;
  ctx.fillStyle = trainColor;
  ctx.fillText("Train Loss", lx, 13);
  lx += 74;
  if (valPts.length >= 2) {
    ctx.fillStyle = valColor;
    ctx.fillText("Val Loss", lx, 13);
    lx += 64;
  }
  if (bestEp != null) {
    ctx.fillStyle = light ? "#d97706" : "#fbbf24";
    ctx.fillText(`Best @ Ep ${bestEp}`, lx, 13);
  }
}

function renderTrainJobSnapshot(j) {
  $("#train-progress-box").classList.remove("hidden");
  $("#train-job-stage").textContent = `${j.kind.toUpperCase()} · ${j.stage} (${j.status}) · ${j.elapsed_sec}s`;
  const pct = Math.round((j.progress || 0) * 100);
  $("#train-job-pct").textContent = `${pct}%`;
  $("#train-job-bar").style.width = `${pct}%`;
  $("#train-job-msg").textContent = j.message || "";
  $("#train-logs").textContent = (j.logs || []).join("\n");
  state.lastLossHistory = j.loss_history || [];
  state.lastLossMetrics = j.metrics || null;
  drawLossChart(state.lastLossHistory, state.lastLossMetrics);

  const running = j.status === "running";
  $("#train-progress-box").classList.toggle("training-active", running);
  if ($("#btn-train-cancel")) $("#btn-train-cancel").classList.toggle("hidden", !running);
  if ($("#btn-train-stop-early")) {
    $("#btn-train-stop-early").classList.toggle("hidden", !(running && j.kind === "train"));
  }
}

async function syncActiveTrainJob() {
  try {
    const data = await api("/api/train/status");
    const j = data.job;
    if (!j) return;
    renderTrainJobSnapshot(j);
    if (j.status === "running") {
      startPollingTrainJob();
    }
  } catch (_) {}
}

function startPollingTrainJob() {
  $("#train-progress-box").classList.remove("hidden");
  if ($("#btn-train-cancel")) $("#btn-train-cancel").classList.remove("hidden");
  if ($("#btn-train-stop-early")) {
    $("#btn-train-stop-early").disabled = false;
    $("#btn-train-stop-early").textContent = "Stop Early & Save Best";
    $("#btn-train-stop-early").classList.remove("hidden");
  }
  $("#train-complete-banner").classList.add("hidden");
  clearInterval(state.trainPollTimer);
  state.trainPollTimer = setInterval(async () => {
    try {
      const data = await api("/api/train/status");
      const j = data.job;
      if (!j) return;
      renderTrainJobSnapshot(j);

      if (j.status !== "running") {
        clearInterval(state.trainPollTimer);
        if (j.kind === "slice" || j.kind === "transcribe") await loadTrainClips();
        if (j.kind === "train" && j.status === "completed") {
          state.lastTrainedResult = j.result || null;
          await Promise.all([loadVoices(), loadRvcModels(), loadTrainClips()]);
          const banner = $("#train-complete-banner");
          if (banner) {
            const srKhz = ((j.result && j.result.sample_rate) || 48000) / 1000;
            $("#train-complete-msg").textContent = `Training complete! Voice '${(j.result && j.result.voice_name) || j.project}' is ready at ${srKhz} kHz.`;
            banner.classList.remove("hidden");
          }
        }
      }
    } catch (_) {}
  }, 1000);
}

// ---------------- Batch Mode ----------------
$("#btn-batch-run").addEventListener("click", async () => {
  const voice_id = $("#batch-voice").value;
  const lines = $("#batch-lines").value.split("\n").map((s) => s.trim()).filter(Boolean);
  if (!voice_id || !lines.length) return alert("Select a voice and enter at least one line.");
  const btn = $("#btn-batch-run");
  btn.disabled = true;
  btn.textContent = "Rendering...";
  try {
    const res = await api("/api/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        voice_id,
        lines,
        use_superres: $("#superres-mode").value !== "off",
        superres_mode: $("#superres-mode").value,
        fix_ay_diphthongs: $("#chk-fix-ay").checked,
        rvc: { enabled: $("#batch-rvc").checked },
      }),
    });
    $("#batch-results").innerHTML =
      `<a class="btn btn-primary btn-sm" href="${res.zip_url}" download>Download All (.zip)</a>` +
      res.items
        .map(
          (it, idx) =>
            `<div class="history-item mt-sm"><div class="h-top"><span>#${idx + 1} ${it.line}</span><span>${it.timings_ms.total}ms</span></div><audio controls src="${it.audio_url}"></audio></div>`
        )
        .join("");
    loadHistory();
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Render All Lines";
  }
});

// ---------------- Models, Config & Dictionary ----------------
$("#btn-save-cfg").addEventListener("click", async () => {
  const dirs = $("#cfg-extra-dirs").value.split("\n").map((s) => s.trim()).filter(Boolean);
  await api("/api/system/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      device: $("#cfg-device").value,
      train_device: $("#cfg-train-device")?.value || "same",
      whisper_model: $("#cfg-whisper").value,
      extra_model_dirs: dirs,
      use_onnx_inference: $("#cfg-onnx").checked,
    }),
  });
  await initSystem();
  await loadVoices();
  await loadRvcModels();
  alert("Settings saved.");
});

$("#btn-import-zip").addEventListener("click", async () => {
  const f = $("#import-voice-zip").files[0];
  const name = $("#import-voice-name").value.trim() || (f ? f.name.replace(/\.zip$/i, "") : "");
  if (!f) return alert("Choose a .zip file first.");
  const fd = new FormData();
  fd.append("name", name);
  fd.append("file", f, f.name);
  await api("/api/voices/import", { method: "POST", body: fd });
  await loadVoices();
  alert("Voice imported!");
});

$("#btn-upload-rvc").addEventListener("click", async () => {
  const f = $("#upload-rvc-file").files[0];
  if (!f) return alert("Choose a .pth or .index file.");
  const fd = new FormData();
  fd.append("file", f, f.name);
  await api("/api/rvc/upload", { method: "POST", body: fd });
  await loadRvcModels();
  alert("RVC file uploaded!");
});

$("#btn-dict-add").addEventListener("click", async () => {
  const word = $("#dict-word").value.trim();
  const phonemes = $("#dict-arpa").value.trim();
  if (!word || !phonemes) return;
  try {
    const res = await api("/api/dictionary", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ word, phonemes }),
    });
    $("#dict-status").textContent = `Added ${res.word} -> ${res.phonemes} to horsewords.clean`;
    $("#dict-word").value = "";
    $("#dict-arpa").value = "";
  } catch (err) {
    $("#dict-status").textContent = `Error: ${err.message}`;
  }
});

function renderModelsTable() {
  const tbody = $("#models-tbody");
  if (!tbody) return;
  tbody.innerHTML = state.voices
    .map(
      (v) => `
    <tr>
      <td><input type="text" class="input m-name" data-id="${v.id}" value="${v.name.replace(/"/g, "&quot;")}" /></td>
      <td>${(v.sample_rate || 22050) >= 44100 ? '<span class="badge badge-48k">48 kHz</span> ' : '<span class="badge badge-22k">22.05 kHz</span> '}${v.has_voxcpm2_lora ? '<span class="badge badge-vox">VoxCPM2</span> ' : ""}${v.has_seedvc_v1_f0 ? '<span class="badge badge-seedvc">Seed-VC F0</span> ' : ""}${v.is_singing ? '<span class="badge badge-sing">Singing</span> ' : ""}${v.has_pitch_pred ? '<span class="badge badge-dra">DRA</span> ' : ""}${v.rvc_model ? '<span class="badge badge-rvc">RVC</span>' : ""}</td>
      <td>
        <select class="input m-rvc" data-id="${v.id}">
          <option value="">None</option>
          ${state.rvcModels.map((m) => `<option value="${m.path}" ${v.rvc_model === m.path ? "selected" : ""}>${m.name}</option>`).join("")}
        </select>
      </td>
      <td><input type="number" class="input input-sm m-shift" data-id="${v.id}" value="${v.default_pitch_shift || 0}" min="-12" max="12" /></td>
      <td class="btn-group">
        <button class="btn btn-secondary btn-sm m-save" data-id="${v.id}">Save</button>
        ${v.deletable ? `<button class="btn btn-danger btn-sm m-del" data-id="${v.id}" data-name="${v.name.replace(/"/g, "&quot;")}">Delete</button>` : `<span class="hint">External</span>`}
      </td>
    </tr>`
    )
    .join("");

  tbody.querySelectorAll(".m-save").forEach((b) => {
    b.addEventListener("click", async () => {
      const id = b.dataset.id;
      const rvcVal = tbody.querySelector(`.m-rvc[data-id="${id}"]`).value;
      const matched = state.rvcModels.find((m) => m.path === rvcVal);
      await api(`/api/voices/${encodeURIComponent(id)}/meta`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: tbody.querySelector(`.m-name[data-id="${id}"]`).value,
          rvc_model: rvcVal || "",
          rvc_index: matched?.index_path || "",
          default_pitch_shift: parseInt(tbody.querySelector(`.m-shift[data-id="${id}"]`).value || "0", 10),
        }),
      });
      await loadVoices();
    });
  });

  tbody.querySelectorAll(".m-del").forEach((b) => {
    b.addEventListener("click", () => {
      const id = b.dataset.id;
      const vname = b.dataset.name;
      askConfirm(
        "Delete Voice Model",
        `Permanently delete voice model folder '${vname}' (.nemo weights and any RVC inside that folder)?`,
        async () => {
          await api(`/api/voices/${encodeURIComponent(id)}`, { method: "DELETE" });
          await Promise.all([loadVoices(), loadRvcModels(), loadTrainProjects()]);
        },
        true
      );
    });
  });
}

function renderRvcModelsTable() {
  const tbody = $("#rvc-models-tbody");
  if (!tbody) return;
  if (!state.rvcModels.length) {
    tbody.innerHTML = `<tr><td colspan="3" class="muted center">No RVC models found.</td></tr>`;
    return;
  }
  tbody.innerHTML = state.rvcModels
    .map(
      (m) => `
    <tr>
      <td>${m.name}</td>
      <td>${m.size_mb} MB</td>
      <td>${
        m.deletable
          ? `<button class="btn btn-danger btn-sm rvc-del" data-path="${m.path.replace(/"/g, "&quot;")}" data-name="${m.name.replace(/"/g, "&quot;")}">Delete</button>`
          : `<span class="hint">External</span>`
      }</td>
    </tr>`
    )
    .join("");

  tbody.querySelectorAll(".rvc-del").forEach((b) => {
    b.addEventListener("click", () => {
      const p = b.dataset.path;
      const mname = b.dataset.name;
      askConfirm(
        "Delete RVC Model",
        `Permanently delete RVC model '${mname}.pth' (and its matching FAISS .index)?`,
        async () => {
          await api(`/api/rvc/models?path=${encodeURIComponent(p)}`, { method: "DELETE" });
          await Promise.all([loadRvcModels(), loadVoices()]);
        },
        true
      );
    });
  });
}

function renderSessionsTable() {
  const tbody = $("#sessions-tbody");
  if (!tbody) return;
  if (!state.trainProjects.length) {
    tbody.innerHTML = `<tr><td colspan="3" class="muted center">No training sessions yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = state.trainProjects
    .map(
      (p) => `
    <tr>
      <td><strong>${p.project}</strong></td>
      <td>${p.enabled_clips} clips (${p.total_minutes}m) · ${p.resume_info?.summary || "No ckpt"}</td>
      <td class="btn-group">
        <button class="btn btn-secondary btn-sm sess-load" data-name="${p.project.replace(/"/g, "&quot;")}">Load</button>
        <button class="btn btn-danger btn-sm sess-del" data-name="${p.project.replace(/"/g, "&quot;")}">Delete</button>
      </td>
    </tr>`
    )
    .join("");

  tbody.querySelectorAll(".sess-load").forEach((b) => {
    b.addEventListener("click", async () => {
      $("#train-project-name").value = b.dataset.name;
      const t = $(`#main-tabs .tab[data-tab="train"]`);
      if (t) t.click();
      await loadTrainClips();
    });
  });

  tbody.querySelectorAll(".sess-del").forEach((b) => {
    b.addEventListener("click", () => {
      const name = b.dataset.name;
      askConfirm(
        "Delete Training Session",
        `Permanently delete training session '${name}' (raw audio, 48k slices, and RVC resume checkpoint)?`,
        async () => {
          await api(`/api/train/projects/${encodeURIComponent(name)}`, { method: "DELETE" });
          if ($("#train-project-name").value.trim() === name) $("#train-project-name").value = "";
          await loadTrainProjects();
        },
        true
      );
    });
  });
}

// ---------------- Boot ----------------
(async () => {
  initTheme();
  await initSystem();
  await Promise.all([loadVoices(), loadRvcModels(), loadReferences(), loadHistory(), loadTrainProjects()]);
  drawPianoRoll();
})();
