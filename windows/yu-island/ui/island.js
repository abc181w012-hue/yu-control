(() => {
  const tauriCore = window.__TAURI__ && window.__TAURI__.core;
  const tauriEvent = window.__TAURI__ && window.__TAURI__.event;
  const invoke = tauriCore ? tauriCore.invoke : async () => ({});
  const listen = tauriEvent ? tauriEvent.listen : async () => () => {};

  const islandEl = document.getElementById("island");
  const phaseBadge = document.getElementById("phaseBadge");
  const liveTicker = document.getElementById("liveTicker");
  const waveformEl = document.getElementById("waveform");
  const waveBars = Array.from(waveformEl.querySelectorAll("span"));
  const quickStopBtn = document.getElementById("quickStopBtn");
  const stopTaskBtn = document.getElementById("stopTaskBtn");
  const micToggleBtn = document.getElementById("micToggleBtn");
  const micIconOn = document.getElementById("micIconOn");
  const micIconOff = document.getElementById("micIconOff");
  const clearInkBtn = document.getElementById("clearInkBtn");
  const historyTabBtn = document.getElementById("historyTabBtn");
  const settingsTabBtn = document.getElementById("settingsTabBtn");
  const quitBtn = document.getElementById("quitBtn");
  const cmdForm = document.getElementById("cmdForm");
  const cmdInput = document.getElementById("cmdInput");
  const bubbleCard = document.getElementById("bubbleCard");
  const bubbleText = document.getElementById("bubbleText");
  const dismissBubbleBtn = document.getElementById("dismissBubbleBtn");
  const historyDrawer = document.getElementById("historyDrawer");
  const settingsDrawer = document.getElementById("settingsDrawer");
  const taskListEl = document.getElementById("taskList");
  const sessionTag = document.getElementById("sessionTag");
  const adminBadge = document.getElementById("adminBadge");
  const cfgBaseUrl = document.getElementById("cfgBaseUrl");
  const cfgModel = document.getElementById("cfgModel");
  const cfgApiKey = document.getElementById("cfgApiKey");
  const cfgAsrMode = document.getElementById("cfgAsrMode");
  const cfgAsrLang = document.getElementById("cfgAsrLang");
  const cfgCaptureMode = document.getElementById("cfgCaptureMode");
  const vramBtn = document.getElementById("vramBtn");
  const vramBtnLabel = document.getElementById("vramBtnLabel");
  const stealthBtn = document.getElementById("stealthBtn");
  const stealthBtnLabel = document.getElementById("stealthBtnLabel");
  const ttsBtn = document.getElementById("ttsBtn");
  const ttsBtnLabel = document.getElementById("ttsBtnLabel");
  const elevateBtn = document.getElementById("elevateBtn");
  const saveCfgBtn = document.getElementById("saveCfgBtn");
  const cfgSaveHint = document.getElementById("cfgSaveHint");

  const PHASE_LABELS = {
    connecting: "启动中",
    offline: "重连中",
    idle: "监听中",
    paused: "已暂停",
    hearing: "聆听中",
    thinking: "思考中",
    working: "执行中",
  };

  const uiState = {
    phase: "connecting",
    connected: false,
    liveMic: true,
    transcript: "",
    activeTask: "",
    bubble: "",
    bubbleKind: "reply",
    hoverInside: false,
    hotkeyPinned: false,
    inputFocused: false,
    drawer: "none", // "none" | "history" | "settings"
    captureStealth: true,
    ttsEnabled: false,
    micLevel: 0.0,
    captureBackend: "dxgi",
    isAdmin: false,
    aispeechLoaded: false,
    tasks: [],
  };

  // Second-order damped Hooke spring preserving velocity across mid-flight target changes
  const spring = {
    w: 196, vw: 0, tw: 196,
    h: 36,  vh: 0, th: 36,
    r: 18,  vr: 0, tr: 18,
    stiffness: 380,
    damping: 27,
  };

  let lastSentW = 0;
  let lastSentH = 0;
  let lastSentPin = false;
  let collapseTimer = null;

  function isExpanded() {
    return (
      uiState.hoverInside ||
      uiState.hotkeyPinned ||
      uiState.inputFocused ||
      uiState.drawer !== "none"
    );
  }

  function isPinnedOpen() {
    return uiState.hotkeyPinned || uiState.inputFocused || uiState.drawer !== "none";
  }

  function computeTargetGeometry() {
    if (isExpanded()) {
      const hasBubble = !bubbleCard.classList.contains("hidden");
      if (uiState.drawer === "settings") {
        return { w: 540, h: hasBubble ? 458 : 404, r: 28 };
      }
      if (uiState.drawer === "history") {
        return { w: 528, h: hasBubble ? 344 : 292, r: 28 };
      }
      return { w: 520, h: hasBubble ? 166 : 108, r: 26 };
    }
    if (uiState.phase === "hearing") {
      return { w: 356, h: 42, r: 21 };
    }
    if (uiState.phase === "working" || uiState.phase === "thinking") {
      return { w: 388, h: 44, r: 22 };
    }
    return { w: 196, h: 36, r: 18 };
  }

  function syncVisualClasses() {
    const expanded = isExpanded();
    islandEl.className = `island-capsule phase-${uiState.phase}${expanded ? " is-expanded" : ""}`;
    phaseBadge.textContent = PHASE_LABELS[uiState.phase] || "就绪";

    const busy = uiState.phase === "working" || uiState.phase === "thinking";
    quickStopBtn.classList.toggle("hidden", !busy || expanded);
    stopTaskBtn.classList.toggle("hidden", !busy);

    micToggleBtn.classList.toggle("active", uiState.liveMic);
    micIconOn.classList.toggle("hidden", !uiState.liveMic);
    micIconOff.classList.toggle("hidden", uiState.liveMic);

    historyTabBtn.classList.toggle("tab-open", uiState.drawer === "history");
    settingsTabBtn.classList.toggle("tab-open", uiState.drawer === "settings");
    historyDrawer.classList.toggle("hidden", uiState.drawer !== "history");
    settingsDrawer.classList.toggle("hidden", uiState.drawer !== "settings");

    if (uiState.phase === "hearing" && uiState.transcript) {
      liveTicker.textContent = uiState.transcript;
    } else if (busy && uiState.activeTask) {
      liveTicker.textContent = uiState.activeTask;
    } else if (expanded && uiState.transcript) {
      liveTicker.textContent = uiState.transcript;
    } else {
      liveTicker.textContent = "";
    }

    const tgt = computeTargetGeometry();
    spring.tw = tgt.w;
    spring.th = tgt.h;
    spring.tr = tgt.r;
  }

  function applySnapshot(snap) {
    if (!snap) return;
    uiState.connected = Boolean(snap.connected);
    uiState.phase = snap.phase || "idle";
    uiState.liveMic = Boolean(snap.live_mic);
    if (typeof snap.transcript === "string") {
      uiState.transcript = snap.transcript;
    }
    uiState.activeTask = snap.active_task || "";
    uiState.isAdmin = Boolean(snap.is_admin);
    uiState.captureStealth = snap.capture_stealth !== false;
    uiState.ttsEnabled = Boolean(snap.tts_enabled);
    if (snap.capture_backend) {
      uiState.captureBackend = snap.capture_backend;
    }
    if (Array.isArray(snap.tasks)) {
      uiState.tasks = snap.tasks;
      renderTasks();
    }
    sessionTag.textContent = snap.session_id
      ? `${uiState.captureBackend.toUpperCase()} · ${snap.session_id.slice(0, 8)}`
      : "离线";
    adminBadge.textContent = uiState.isAdmin ? "管理员 UIAccess" : "标准权限";
    adminBadge.classList.toggle("elevated", uiState.isAdmin);
    elevateBtn.classList.toggle("hidden", uiState.isAdmin);
    stealthBtn.classList.toggle("active", uiState.captureStealth);
    stealthBtnLabel.textContent = uiState.captureStealth ? "截屏隐身: 开" : "截屏隐身: 关";
    ttsBtn.classList.toggle("active", uiState.ttsEnabled);
    ttsBtnLabel.textContent = uiState.ttsEnabled ? "语音播报: 开" : "语音播报: 关";
    syncVisualClasses();
  }

  function showBubble(text, kind = "reply") {
    const clean = (text || "").trim();
    if (!clean) return;
    bubbleText.textContent = clean;
    bubbleCard.classList.remove("hidden");
    bubbleCard.classList.toggle("error", kind === "error");
    syncVisualClasses();
  }

  function renderTasks() {
    if (!uiState.tasks.length) {
      taskListEl.innerHTML = '<div class="empty-hint">暂无执行中的桌面任务</div>';
      return;
    }
    taskListEl.innerHTML = "";
    for (const item of uiState.tasks.slice(0, 16)) {
      const row = document.createElement("div");
      row.className = "task-item";
      const main = document.createElement("div");
      main.className = "task-main";
      const t = document.createElement("div");
      t.className = "task-title";
      t.textContent = item.title || `任务 #${item.task_id}`;
      main.appendChild(t);
      if (item.note || item.outcome) {
        const sub = document.createElement("div");
        sub.className = "task-sub";
        sub.textContent = item.note || item.outcome;
        main.appendChild(sub);
      }
      const tag = document.createElement("span");
      const isAct = item.state === "active";
      const isDone = item.state === "done" || item.outcome === "completed";
      tag.className = `task-tag${isAct ? " active" : isDone ? " done" : ""}`;
      tag.textContent = isAct ? "进行中" : isDone ? "已完成" : (item.outcome || item.state);
      row.appendChild(main);
      row.appendChild(tag);
      taskListEl.appendChild(row);
    }
  }

  async function refreshBrainConfig() {
    try {
      const cfg = await invoke("fetch_brain_config");
      if (cfg && cfg.llm) {
        cfgBaseUrl.value = cfg.llm.base_url || cfg.url || "";
        cfgModel.value = cfg.llm.model || cfg.model || "";
        cfgApiKey.placeholder = cfg.llm.has_api_key ? "已加密配置 (留空保持不变)" : "输入 API Key";
      }
      if (cfg && cfg.asr) {
        cfgAsrMode.value = cfg.asr.mode || "dual";
        cfgAsrLang.value = cfg.asr.language || "";
        uiState.aispeechLoaded = Boolean(cfg.asr.aispeech_loaded);
        updateVramLabel();
      }
      if (cfg && cfg.capture) {
        cfgCaptureMode.value = cfg.capture.mode || "primary";
      }
    } catch (err) {
      cfgSaveHint.textContent = "等待 Brain 就绪...";
    }
  }

  function updateVramLabel() {
    if (uiState.aispeechLoaded) {
      vramBtnLabel.textContent = "释放 AISpeech 显存 (~4.5GB)";
      vramBtn.classList.add("active");
    } else {
      vramBtnLabel.textContent = "GPU 显存空闲 (按需加载)";
      vramBtn.classList.remove("active");
    }
  }

  // Event bindings
  cmdInput.addEventListener("focus", () => {
    uiState.inputFocused = true;
    syncVisualClasses();
  });

  cmdInput.addEventListener("blur", () => {
    uiState.inputFocused = false;
    syncVisualClasses();
  });

  cmdInput.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      cmdInput.blur();
      uiState.hotkeyPinned = false;
      uiState.drawer = "none";
      syncVisualClasses();
    }
  });

  cmdForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const val = cmdInput.value.trim();
    if (!val) return;
    cmdInput.value = "";
    try {
      await invoke("send_user_text", { text: val });
      uiState.hotkeyPinned = false;
      cmdInput.blur();
      syncVisualClasses();
    } catch (err) {
      showBubble(String(err), "error");
    }
  });

  quickStopBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    invoke("stop_active_task");
  });

  stopTaskBtn.addEventListener("click", () => {
    invoke("stop_active_task");
  });

  micToggleBtn.addEventListener("click", async () => {
    const next = !uiState.liveMic;
    uiState.liveMic = next;
    syncVisualClasses();
    try {
      await invoke("toggle_live_mic", { enabled: next });
    } catch (_) {}
  });

  clearInkBtn.addEventListener("click", () => {
    invoke("clear_screen_ink");
  });

  dismissBubbleBtn.addEventListener("click", () => {
    bubbleCard.classList.add("hidden");
    syncVisualClasses();
  });

  historyTabBtn.addEventListener("click", () => {
    uiState.drawer = uiState.drawer === "history" ? "none" : "history";
    syncVisualClasses();
  });

  settingsTabBtn.addEventListener("click", () => {
    const opening = uiState.drawer !== "settings";
    uiState.drawer = opening ? "settings" : "none";
    if (opening) {
      cfgSaveHint.textContent = "";
      refreshBrainConfig();
    }
    syncVisualClasses();
  });

  vramBtn.addEventListener("click", async () => {
    try {
      const cfg = await invoke("unload_aispeech_vram");
      uiState.aispeechLoaded = Boolean(cfg && cfg.asr && cfg.asr.aispeech_loaded);
      updateVramLabel();
      cfgSaveHint.textContent = "已释放 GPU 显存";
    } catch (err) {
      cfgSaveHint.textContent = "释放失败";
    }
  });

  stealthBtn.addEventListener("click", async () => {
    const next = !uiState.captureStealth;
    const res = await invoke("set_capture_stealth", { enabled: next });
    uiState.captureStealth = Boolean(res);
    stealthBtn.classList.toggle("active", uiState.captureStealth);
    stealthBtnLabel.textContent = uiState.captureStealth ? "截屏隐身: 开" : "截屏隐身: 关";
  });

  ttsBtn.addEventListener("click", async () => {
    const next = !uiState.ttsEnabled;
    const res = await invoke("set_tts_voice", { enabled: next });
    uiState.ttsEnabled = Boolean(res);
    ttsBtn.classList.toggle("active", uiState.ttsEnabled);
    ttsBtnLabel.textContent = uiState.ttsEnabled ? "语音播报: 开" : "语音播报: 关";
  });

  elevateBtn.addEventListener("click", async () => {
    try {
      await invoke("restart_as_admin");
    } catch (err) {
      cfgSaveHint.textContent = "提权已取消";
    }
  });

  saveCfgBtn.addEventListener("click", async () => {
    const payload = {
      llm: {
        base_url: cfgBaseUrl.value.trim(),
        model: cfgModel.value.trim(),
      },
      asr: {
        mode: cfgAsrMode.value,
        language: cfgAsrLang.value,
      },
      capture: {
        mode: cfgCaptureMode.value,
      },
    };
    if (cfgApiKey.value.trim()) {
      payload.llm.api_key = cfgApiKey.value.trim();
    }
    try {
      cfgSaveHint.textContent = "保存中...";
      const updated = await invoke("save_brain_config", { payload });
      cfgApiKey.value = "";
      if (updated && updated.asr) {
        uiState.aispeechLoaded = Boolean(updated.asr.aispeech_loaded);
        updateVramLabel();
      }
      cfgSaveHint.textContent = "已同步至 Brain";
    } catch (err) {
      cfgSaveHint.textContent = "保存失败";
    }
  });

  quitBtn.addEventListener("click", () => {
    invoke("quit_island");
  });

  // Tauri native events from Win32 hit-test & SessionBridge
  listen("island://hover", (ev) => {
    const inside = Boolean(ev.payload && ev.payload.inside);
    if (collapseTimer) {
      clearTimeout(collapseTimer);
      collapseTimer = null;
    }
    if (inside) {
      uiState.hoverInside = true;
      syncVisualClasses();
    } else {
      // Slight 110ms grace delay prevents accidental edge flicker while moving across capsule rim
      collapseTimer = setTimeout(() => {
        uiState.hoverInside = false;
        syncVisualClasses();
      }, 110);
    }
  });

  listen("island://outside-click", () => {
    uiState.hotkeyPinned = false;
    uiState.drawer = "none";
    uiState.hoverInside = false;
    cmdInput.blur();
    syncVisualClasses();
  });

  listen("island://toggle-command", () => {
    const nextPin = !uiState.hotkeyPinned;
    uiState.hotkeyPinned = nextPin;
    if (!nextPin) {
      uiState.drawer = "none";
      cmdInput.blur();
    }
    syncVisualClasses();
    if (nextPin) {
      setTimeout(() => cmdInput.focus(), 40);
    }
  });

  listen("island://state", (ev) => {
    applySnapshot(ev.payload);
  });

  listen("island://bubble", (ev) => {
    if (ev.payload && ev.payload.text) {
      showBubble(ev.payload.text, ev.payload.kind || "reply");
    }
  });

  listen("island://mic-level", (ev) => {
    if (ev.payload && typeof ev.payload.level === "number") {
      uiState.micLevel = Math.max(0, Math.min(1, ev.payload.level));
    }
  });

  // 60/120fps physics & waveform animation loop
  let prevTs = performance.now();
  function tick(now) {
    const dt = Math.min(0.032, Math.max(0.001, (now - prevTs) / 1000));
    prevTs = now;

    const k = spring.stiffness;
    const c = spring.damping;

    const aw = k * (spring.tw - spring.w) - c * spring.vw;
    spring.vw += aw * dt;
    spring.w += spring.vw * dt;

    const ah = k * (spring.th - spring.h) - c * spring.vh;
    spring.vh += ah * dt;
    spring.h += spring.vh * dt;

    const ar = k * (spring.tr - spring.r) - c * spring.vr;
    spring.vr += ar * dt;
    spring.r += spring.vr * dt;

    islandEl.style.width = `${spring.w.toFixed(2)}px`;
    islandEl.style.height = `${spring.h.toFixed(2)}px`;
    islandEl.style.borderRadius = `${Math.max(14, spring.r).toFixed(2)}px`;

    // Real-time WASAPI microphone envelope blended with subtle ambient breathing
    uiState.micLevel *= 0.92;
    const t = now * 0.0085;
    const baseAmp =
      uiState.phase === "hearing"
        ? Math.max(0.55, uiState.micLevel)
        : uiState.phase === "working" || uiState.phase === "thinking"
        ? 0.62
        : uiState.liveMic && uiState.connected
        ? Math.max(0.14, uiState.micLevel * 0.95)
        : 0.0;
    for (let i = 0; i < waveBars.length; i++) {
      if (baseAmp <= 0.01) {
        waveBars[i].style.height = "3.5px";
      } else {
        const wave =
          Math.sin(t * (1.15 + i * 0.36) + i * 1.25) * 0.5 +
          Math.cos(t * (1.75 - i * 0.2)) * 0.5;
        const h = 3.8 + Math.abs(wave) * 13.0 * baseAmp;
        waveBars[i].style.height = `${h.toFixed(1)}px`;
      }
    }

    // Push live spring geometry to Rust Win32 60Hz hit-box when changed by >=2px
    const rw = Math.round(spring.w);
    const rh = Math.round(spring.h);
    const pin = isPinnedOpen();
    if (Math.abs(rw - lastSentW) >= 2 || Math.abs(rh - lastSentH) >= 2 || pin !== lastSentPin) {
      lastSentW = rw;
      lastSentH = rh;
      lastSentPin = pin;
      invoke("update_capsule_bounds", {
        width: rw,
        height: rh,
        top: 8,
        pinnedOpen: pin,
      }).catch(() => {});
    }

    requestAnimationFrame(tick);
  }

  invoke("get_island_snapshot")
    .then((snap) => applySnapshot(snap))
    .catch(() => {});
  syncVisualClasses();
  requestAnimationFrame(tick);
})();
