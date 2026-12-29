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
  const quickActionBtn = document.getElementById("quickActionBtn");
  const quickIconPlay = document.getElementById("quickIconPlay");
  const quickIconPause = document.getElementById("quickIconPause");
  const quickIconStop = document.getElementById("quickIconStop");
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
  const modeButtons = Array.from(document.querySelectorAll(".mode-seg"));
  const confirmCard = document.getElementById("confirmCard");
  const confirmTitle = document.getElementById("confirmTitle");
  const confirmCountdown = document.getElementById("confirmCountdown");
  const confirmDetail = document.getElementById("confirmDetail");
  const confirmCmd = document.getElementById("confirmCmd");
  const confirmRejectBtn = document.getElementById("confirmRejectBtn");
  const confirmApproveBtn = document.getElementById("confirmApproveBtn");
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
  const confirmRiskBtn = document.getElementById("confirmRiskBtn");
  const confirmRiskBtnLabel = document.getElementById("confirmRiskBtnLabel");
  const hudToggleBtn = document.getElementById("hudToggleBtn");
  const hudToggleBtnLabel = document.getElementById("hudToggleBtnLabel");
  const telemetryHud = document.getElementById("telemetryHud");
  const hudBackend = document.getElementById("hudBackend");
  const hudUia = document.getElementById("hudUia");
  const hudOcr = document.getElementById("hudOcr");
  const hudPerc = document.getElementById("hudPerc");
  const hudJepa = document.getElementById("hudJepa");
  const quickChipButtons = Array.from(document.querySelectorAll(".quick-chip"));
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

  const MODE_LABELS = {
    guide: "指引",
    drive: "接管",
    watch: "盯屏",
  };

  const uiState = {
    phase: "connecting",
    connected: false,
    liveMic: true,
    interactionMode: "drive",
    transcript: "",
    activeTask: "",
    bubble: "",
    bubbleKind: "reply",
    bubblePeek: false,
    hoverInside: false,
    hotkeyPinned: false,
    inputFocused: false,
    drawer: "none", // "none" | "history" | "settings"
    captureStealth: true,
    ttsEnabled: false,
    confirmHighRisk: true,
    showHud: true,
    hudUiaCount: 0,
    hudOcrCount: 0,
    hudPercMs: 0,
    pendingConfirm: null,
    micLevel: 0.0,
    captureBackend: "dxgi",
    isAdmin: false,
    aispeechLoaded: false,
    tasks: [],
  };

  // Second-order damped Hooke spring preserving velocity across mid-flight target changes
  const spring = {
    w: 216, vw: 0, tw: 216,
    h: 36,  vh: 0, th: 36,
    r: 18,  vr: 0, tr: 18,
    stiffness: 380,
    damping: 27,
  };

  let lastSentW = 0;
  let lastSentH = 0;
  let lastSentPin = false;
  let collapseTimer = null;
  let bubbleTimer = null;
  let confirmTickTimer = null;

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

  function estimateBubbleHeight() {
    if (bubbleCard.classList.contains("hidden")) return 0;
    const measured = bubbleCard.offsetHeight;
    if (measured > 24) {
      return Math.min(measured, 168);
    }
    const len = (bubbleText.textContent || "").length;
    const lines = Math.max(1, Math.min(6, Math.ceil(len / 28)));
    return 22 + lines * 19;
  }

  function computeTargetGeometry() {
    const hasConfirm = Boolean(uiState.pendingConfirm) && !confirmCard.classList.contains("hidden");
    const confirmExtra = hasConfirm ? 132 : 0;
    const hasBubble = !bubbleCard.classList.contains("hidden");
    const bubbleExtra = hasBubble ? estimateBubbleHeight() + 10 : 0;

    if (isExpanded()) {
      const hudExtra = uiState.showHud ? 26 : 0;
      const chipExtra = 32;
      if (uiState.drawer === "settings") {
        return { w: 540, h: Math.min(584, 476 + chipExtra + hudExtra + bubbleExtra + confirmExtra), r: 26 };
      }
      if (uiState.drawer === "history") {
        return { w: 528, h: Math.min(584, 344 + chipExtra + hudExtra + bubbleExtra + confirmExtra), r: 26 };
      }
      return { w: 520, h: Math.min(490, 146 + chipExtra + hudExtra + bubbleExtra + confirmExtra), r: 24 };
    }
    if (hasConfirm) {
      return { w: 452, h: Math.min(340, 56 + confirmExtra + bubbleExtra), r: 22 };
    }
    if (uiState.bubblePeek && hasBubble) {
      return { w: 440, h: Math.min(230, 56 + bubbleExtra), r: 22 };
    }
    if (uiState.phase === "hearing") {
      return { w: 360, h: 40, r: 20 };
    }
    if (uiState.phase === "working" || uiState.phase === "thinking") {
      return { w: 392, h: 42, r: 21 };
    }
    return { w: 216, h: 36, r: 18 };
  }

  function syncVisualClasses() {
    const expanded = isExpanded();
    const confirming = Boolean(uiState.pendingConfirm) && !confirmCard.classList.contains("hidden");
    const peeking = !expanded && !confirming && uiState.bubblePeek && !bubbleCard.classList.contains("hidden");
    islandEl.className = `island-capsule phase-${uiState.phase}${expanded ? " is-expanded" : ""}${confirming ? " is-confirming" : ""}${peeking ? " is-peeking" : ""}`;
    const baseLabel = PHASE_LABELS[uiState.phase] || "就绪";
    phaseBadge.textContent =
      uiState.interactionMode === "drive"
        ? baseLabel
        : `${MODE_LABELS[uiState.interactionMode] || "指引"} · ${baseLabel}`;
    for (const btn of modeButtons) {
      btn.classList.toggle("active", btn.dataset.mode === uiState.interactionMode);
    }

    const busy = uiState.phase === "working" || uiState.phase === "thinking";
    stopTaskBtn.classList.toggle("hidden", !busy);

    // 收起态一键启停按钮：执行中显示急停，空闲监听显示暂停，已暂停显示启动
    quickActionBtn.classList.toggle("is-stop", busy);
    quickActionBtn.classList.toggle("is-paused", !busy && !uiState.liveMic);
    quickIconStop.classList.toggle("hidden", !busy);
    quickIconPause.classList.toggle("hidden", busy || !uiState.liveMic);
    quickIconPlay.classList.toggle("hidden", busy || uiState.liveMic);
    quickActionBtn.title = busy
      ? "停止当前任务 (双击 Esc)"
      : uiState.liveMic
      ? "暂停语音监听"
      : "恢复语音监听";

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
    if (snap.interaction_mode) {
      uiState.interactionMode = snap.interaction_mode;
    }
    if (typeof snap.transcript === "string") {
      uiState.transcript = snap.transcript;
    }
    uiState.activeTask = snap.active_task || "";
    uiState.isAdmin = Boolean(snap.is_admin);
    uiState.captureStealth = snap.capture_stealth !== false;
    uiState.ttsEnabled = Boolean(snap.tts_enabled);
    uiState.confirmHighRisk = snap.confirm_high_risk !== false;
    uiState.showHud = snap.show_hud !== false;
    if (typeof snap.hud_uia_count === "number") {
      uiState.hudUiaCount = snap.hud_uia_count;
    }
    if (typeof snap.hud_ocr_count === "number") {
      uiState.hudOcrCount = snap.hud_ocr_count;
    }
    if (typeof snap.hud_perc_ms === "number") {
      uiState.hudPercMs = snap.hud_perc_ms;
    }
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
    confirmRiskBtn.classList.toggle("active", uiState.confirmHighRisk);
    confirmRiskBtnLabel.textContent = uiState.confirmHighRisk ? "高危确认: 开" : "高危确认: 关";
    hudToggleBtn.classList.toggle("active", uiState.showHud);
    hudToggleBtnLabel.textContent = uiState.showHud ? "遥测 HUD: 开" : "遥测 HUD: 关";
    telemetryHud.classList.toggle("hidden", !uiState.showHud);
    hudBackend.textContent = uiState.captureBackend.toUpperCase();
    hudUia.textContent = `UIA ${uiState.hudUiaCount}`;
    hudOcr.textContent = `OCR ${uiState.hudOcrCount}`;
    hudPerc.textContent = uiState.hudPercMs > 0 ? `PERC ${uiState.hudPercMs}ms` : "PERC --";
    if (hudJepa && typeof snap.hud_jepa_label === "string" && snap.hud_jepa_label) {
      hudJepa.textContent = snap.hud_jepa_label;
    }
    if (typeof snap.bubble_text === "string") {
      const incoming = snap.bubble_text.trim();
      if (incoming && incoming !== uiState.bubble) {
        showBubble(incoming, uiState.phase === "offline" ? "error" : "reply");
        return;
      }
    }
    syncVisualClasses();
  }

  function scheduleBubbleAutoHide(ms) {
    if (bubbleTimer) {
      clearTimeout(bubbleTimer);
      bubbleTimer = null;
    }
    bubbleTimer = setTimeout(() => {
      bubbleTimer = null;
      if (uiState.hoverInside) return;
      uiState.bubblePeek = false;
      syncVisualClasses();
    }, ms);
  }

  function showBubble(text, kind = "reply") {
    const clean = (text || "").trim();
    if (!clean) return;
    uiState.bubble = clean;
    uiState.bubbleKind = kind;
    uiState.bubblePeek = true;
    bubbleText.textContent = clean;
    bubbleCard.classList.remove("hidden");
    bubbleCard.classList.toggle("error", kind === "error");
    syncVisualClasses();
    // 文本渲染后下一帧再校正一次高度，避免长回复被截断
    requestAnimationFrame(() => syncVisualClasses());
    if (!uiState.hoverInside) {
      scheduleBubbleAutoHide(kind === "error" ? 10000 : 8000);
    }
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

  quickChipButtons.forEach((btn) => {
    btn.addEventListener("click", async () => {
      const prompt = (btn.dataset.prompt || "").trim();
      if (!prompt) return;
      try {
        await invoke("send_user_text", { text: prompt });
        uiState.hotkeyPinned = false;
        syncVisualClasses();
      } catch (err) {
        showBubble(String(err), "error");
      }
    });
  });

  quickActionBtn.addEventListener("click", async (e) => {
    e.stopPropagation();
    const busy = uiState.phase === "working" || uiState.phase === "thinking";
    if (busy) {
      invoke("stop_active_task");
      return;
    }
    const next = !uiState.liveMic;
    uiState.liveMic = next;
    syncVisualClasses();
    try {
      await invoke("toggle_live_mic", { enabled: next });
    } catch (_) {}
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
    if (bubbleTimer) {
      clearTimeout(bubbleTimer);
      bubbleTimer = null;
    }
    uiState.bubblePeek = false;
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

  function clearConfirmCard() {
    if (confirmTickTimer) {
      clearInterval(confirmTickTimer);
      confirmTickTimer = null;
    }
    uiState.pendingConfirm = null;
    confirmCard.classList.add("hidden");
    syncVisualClasses();
  }

  function showConfirmCard(req) {
    if (!req || !req.confirm_id) return;
    if (confirmTickTimer) {
      clearInterval(confirmTickTimer);
      confirmTickTimer = null;
    }
    const timeoutSecs = Math.max(3, Number(req.timeout_secs) || 15);
    const deadline = Date.now() + timeoutSecs * 1000;
    uiState.pendingConfirm = { id: req.confirm_id, deadline };
    confirmTitle.textContent = req.title || "待确认高危操作";
    confirmDetail.textContent = req.detail || "";
    confirmCmd.textContent = req.command || "";
    confirmCountdown.textContent = `${timeoutSecs}s`;
    confirmCard.classList.remove("hidden");
    syncVisualClasses();
    confirmTickTimer = setInterval(() => {
      const rem = Math.max(0, Math.ceil((deadline - Date.now()) / 1000));
      confirmCountdown.textContent = `${rem}s`;
      if (rem <= 0) {
        clearConfirmCard();
      }
    }, 250);
  }

  async function submitConfirmDecision(approved) {
    const cur = uiState.pendingConfirm;
    if (!cur) return;
    const cid = cur.id;
    clearConfirmCard();
    try {
      await invoke("resolve_high_risk_confirm", { confirmId: cid, approved });
    } catch (_) {}
  }

  confirmApproveBtn.addEventListener("click", () => submitConfirmDecision(true));
  confirmRejectBtn.addEventListener("click", () => submitConfirmDecision(false));

  ttsBtn.addEventListener("click", async () => {
    const next = !uiState.ttsEnabled;
    const res = await invoke("set_tts_voice", { enabled: next });
    uiState.ttsEnabled = Boolean(res);
    ttsBtn.classList.toggle("active", uiState.ttsEnabled);
    ttsBtnLabel.textContent = uiState.ttsEnabled ? "语音播报: 开" : "语音播报: 关";
  });

  confirmRiskBtn.addEventListener("click", async () => {
    const next = !uiState.confirmHighRisk;
    const res = await invoke("set_high_risk_confirm", { enabled: next });
    uiState.confirmHighRisk = Boolean(res);
    confirmRiskBtn.classList.toggle("active", uiState.confirmHighRisk);
    confirmRiskBtnLabel.textContent = uiState.confirmHighRisk ? "高危确认: 开" : "高危确认: 关";
  });

  hudToggleBtn.addEventListener("click", async () => {
    const next = !uiState.showHud;
    const res = await invoke("set_hud_visible", { enabled: next });
    uiState.showHud = Boolean(res);
    hudToggleBtn.classList.toggle("active", uiState.showHud);
    hudToggleBtnLabel.textContent = uiState.showHud ? "遥测 HUD: 开" : "遥测 HUD: 关";
    telemetryHud.classList.toggle("hidden", !uiState.showHud);
    syncVisualClasses();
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

  for (const btn of modeButtons) {
    btn.addEventListener("click", async () => {
      const nextMode = btn.dataset.mode || "drive";
      uiState.interactionMode = nextMode;
      syncVisualClasses();
      try {
        await invoke("set_interaction_mode", { mode: nextMode });
      } catch (_) {}
    });
  }

  // Tauri native events from Win32 hit-test & SessionBridge
  listen("island://hover", (ev) => {
    const inside = Boolean(ev.payload && ev.payload.inside);
    if (collapseTimer) {
      clearTimeout(collapseTimer);
      collapseTimer = null;
    }
    if (inside) {
      if (bubbleTimer) {
        clearTimeout(bubbleTimer);
        bubbleTimer = null;
      }
      uiState.hoverInside = true;
      syncVisualClasses();
    } else {
      // Slight 110ms grace delay prevents accidental edge flicker while moving across capsule rim
      collapseTimer = setTimeout(() => {
        uiState.hoverInside = false;
        if (uiState.bubblePeek && !bubbleCard.classList.contains("hidden")) {
          scheduleBubbleAutoHide(3500);
        }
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

  listen("island://confirm-request", (ev) => {
    if (ev.payload) {
      showConfirmCard(ev.payload);
    }
  });

  listen("island://confirm-clear", () => {
    clearConfirmCard();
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
