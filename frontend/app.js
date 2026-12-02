/* EditKhmer — CapCut PC-style Video/Audio Studio, 9h+ Demucs, RapidOCR Sub & Edge-TTS */

(() => {
  "use strict";

  const TRACK_HEIGHT = 72;
  const HANDLE_PX = 9;
  const MAX_HISTORY = 60;
  const TRACK_COLORS = [
    "#00d2d3",
    "#3b82f6",
    "#10b981",
    "#f59e0b",
    "#ec4899",
    "#8b5cf6",
    "#f97316",
  ];

  const DEFAULT_SUBTITLE_STYLE = {
    presetId: "classic",
    fontFamily: "Arial",
    fontSize: 24,
    bold: true,
    italic: false,
    underline: false,
    textColor: "#ffffff",
    outlineColor: "#000000",
    outlineWidth: 3,
    shadow: 1,
    bgEnabled: false,
    bgColor: "#000000",
    bgOpacity: 0.8,
    bgShape: "pill",
    posX: 50,
    posY: 88,
    boxWidthPct: null,
    boxHeightPct: null,
  };

  const SUBTITLE_PRESETS = [
    {
      id: "classic",
      label: "Trắng viền đen",
      textColor: "#ffffff", outlineColor: "#000000", outlineWidth: 3, shadow: 1,
      bgEnabled: false, bold: true, italic: false,
    },
    {
      id: "yellow_pill",
      label: "Nền vàng chữ đen",
      textColor: "#111111", outlineColor: "#000000", outlineWidth: 0, shadow: 0,
      bgEnabled: true, bgColor: "#facc15", bgOpacity: 0.96, bgShape: "pill", bold: true, italic: false,
    },
    {
      id: "gold_black",
      label: "Vàng viền đen",
      textColor: "#fde047", outlineColor: "#000000", outlineWidth: 4, shadow: 2,
      bgEnabled: false, bold: true, italic: false,
    },
    {
      id: "gold_red",
      label: "Vàng viền đỏ",
      textColor: "#fde047", outlineColor: "#dc2626", outlineWidth: 4, shadow: 2,
      bgEnabled: false, bold: true, italic: false,
    },
    {
      id: "black_bubble",
      label: "Bong bóng đen",
      textColor: "#ffffff", outlineColor: "#000000", outlineWidth: 0, shadow: 0,
      bgEnabled: true, bgColor: "#000000", bgOpacity: 0.82, bgShape: "pill", bold: true, italic: false,
    },
    {
      id: "white_bubble",
      label: "Bong bóng trắng",
      textColor: "#111827", outlineColor: "#000000", outlineWidth: 0, shadow: 1,
      bgEnabled: true, bgColor: "#ffffff", bgOpacity: 0.95, bgShape: "pill", bold: true, italic: false,
    },
    {
      id: "cyan_neon",
      label: "Xanh Cyan",
      textColor: "#22d3ee", outlineColor: "#083344", outlineWidth: 4, shadow: 2,
      bgEnabled: false, bold: true, italic: false,
    },
    {
      id: "purple_neon",
      label: "Tím / Hồng",
      textColor: "#f472b6", outlineColor: "#3b0764", outlineWidth: 4, shadow: 2,
      bgEnabled: false, bold: true, italic: false,
    },
    {
      id: "red_box",
      label: "Nền đỏ chữ trắng",
      textColor: "#ffffff", outlineColor: "#000000", outlineWidth: 0, shadow: 1,
      bgEnabled: true, bgColor: "#dc2626", bgOpacity: 0.94, bgShape: "box", bold: true, italic: false,
    },
    {
      id: "green_pill",
      label: "Nền xanh chữ trắng",
      textColor: "#ffffff", outlineColor: "#000000", outlineWidth: 0, shadow: 1,
      bgEnabled: true, bgColor: "#059669", bgOpacity: 0.92, bgShape: "pill", bold: true, italic: false,
    },
  ];

  // ---------------- State ----------------
  const state = {
    env: null,
    setupDismissed: false,
    mediaPool: [], // [{ id, name, path, duration, peaks, tag, isVideo }]
    selectedMediaIds: new Set(),
    importedJobIds: new Set(),
    jobs: [],
    ocrJobs: [],
    importedOcrJobIds: new Set(),
    whisperJobs: [],
    importedWhisperJobIds: new Set(),
    tracks: [], // [{ id, name, color, volume, muted, solo, clips: [...] }]
    selectedTrackId: null,
    selectedClipId: null,
    selectedClipIds: new Set(),
    timelineMarquee: null, // { x1, y1, x2, y2 }
    activeVideoPath: null,
    aspectRatio: "original",
    cropX: 0.5,
    cropY: 0.5,
    stickerPool: [], // [{ id, name, path, url }]
    stageOverlays: [], // [{ id, type, name, path, url, xPct, yPct, widthPct, heightPct, opacity, startTime, duration, lane }]
    selectedOverlayId: null,
    subtitles: [], // [{ id, start, end, text }]
    subtitleStyle: { ...DEFAULT_SUBTITLE_STYLE },
    selectedSubtitleId: null,
    showSubtitles: true,
    ocrBoxVisible: false,
    ocrRoi: { xPct: 8, yPct: 76, widthPct: 84, heightPct: 16 },
    chainAddMode: true,
    snapEnabled: true,
    snapGuideSec: null,
    dropPreview: null, // { rowIdx, isNewRow, startSec, duration, label }
    clipboard: null,
    undoStack: [],
    redoStack: [],
    playhead: 0,
    pxPerSec: 12,
    isPlaying: false,
    playStartWall: 0,
    playStartHead: 0,
    audioPool: new Map(),
    drag: null,
    exportTaskId: null,
    lastExportPath: null,
    restoringWorkspace: false,
  };

  // ---------------- Helpers ----------------
  const $ = (id) => document.getElementById(id);
  const uid = () => Math.random().toString(36).slice(2, 10);
  const isVideoPath = (p) => /\.(mp4|mkv|mov|webm|avi|m4v)$/i.test(String(p || ""));
  const isSrtPath = (p) => /\.srt$/i.test(String(p || ""));
  const round3 = (n) => Math.round(n * 1000) / 1000;

  function formatTime(sec, withTenths = true) {
    const s = Math.max(0, Number(sec) || 0);
    const hrs = Math.floor(s / 3600);
    const mins = Math.floor((s % 3600) / 60);
    const secs = Math.floor(s % 60);
    const tenths = Math.floor((s % 1) * 10);
    const pad = (n) => String(n).padStart(2, "0");
    const base = `${pad(hrs)}:${pad(mins)}:${pad(secs)}`;
    return withTenths ? `${base}.${tenths}` : base;
  }

  function formatEta(sec) {
    if (sec == null || !isFinite(sec)) return "";
    if (sec < 60) return `~${Math.ceil(sec)}s`;
    const m = Math.floor(sec / 60);
    const h = Math.floor(m / 60);
    return h > 0 ? `~${h}h${m % 60}p` : `~${m}p`;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function toast(msg, type = "info") {
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    $("toast-container").appendChild(el);
    setTimeout(() => el.remove(), 3500);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        detail = j.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  function hasPyWebView() {
    return Boolean(window.pywebview && window.pywebview.api);
  }

  // ---------------- Zero-Copy PyWebView Drag & Drop ----------------
  let pendingDrop = null;

  // Prevent WebView2 from navigating to dropped media files anywhere in the window
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => {
    if (!e.target.closest("#media-dropzone, #timeline-dropzone, #sticker-dropzone, #tts-text-input")) {
      e.preventDefault();
    }
  });

  function uploadBrowserFile(file) {
    return new Promise((resolve, reject) => {
      const fd = new FormData();
      fd.append("file", file);
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/audio/upload");
      xhr.upload.onprogress = (e) => {
        if (!e.lengthComputable) return;
        const pct = Math.round((e.loaded / Math.max(1, e.total)) * 100);
        const mbDone = (e.loaded / (1024 * 1024)).toFixed(0);
        const mbTot = (e.total / (1024 * 1024)).toFixed(0);
        $("project-summary").textContent = `⏳ Đang nạp ${file.name}: ${mbDone}/${mbTot} MB (${pct}%)`;
      };
      xhr.onload = () => {
        updateProjectSummary();
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            const j = JSON.parse(xhr.responseText);
            resolve(j.path);
          } catch (err) {
            reject(err);
          }
        } else {
          reject(new Error(`Lỗi tải lên (${xhr.status})`));
        }
      };
      xhr.onerror = () => {
        updateProjectSummary();
        reject(new Error("Lỗi kết nối khi nạp file lớn."));
      };
      xhr.send(fd);
    });
  }

  async function resolveInputFiles(fileList) {
    const paths = [];
    for (const f of Array.from(fileList || [])) {
      if (f.pywebviewFullPath) {
        paths.push(f.pywebviewFullPath);
      } else if (f.path) {
        paths.push(f.path);
      } else {
        toast(`Đang nạp ${f.name}...`);
        paths.push(await uploadBrowserFile(f));
      }
    }
    return paths;
  }

  async function handleDroppedPaths(zone, paths, dropCoords = null) {
    if (!paths || !paths.length) return;
    if (zone === "sticker") {
      await importStickerPaths(paths);
      return;
    }
    if (zone === "tts") {
      const p = paths[0];
      ttsState.selectedFilePath = p;
      ttsState.selectedFileName = p.split(/[/\\]/).pop();
      $("tts-file-label").textContent = ttsState.selectedFileName;
      $("tts-text-input").value = "";
      toast(`Đã chọn tệp: ${ttsState.selectedFileName}`);
      return;
    }

    const srtFiles = paths.filter(isSrtPath);
    const mediaFiles = paths.filter((p) => !isSrtPath(p));
    for (const srtPath of srtFiles) {
      await loadSrtFileByPath(srtPath);
    }
    if (!mediaFiles.length) return;

    if (zone === "timeline") {
      const targetRow = dropCoords && typeof dropCoords.rowIdx === "number" ? dropCoords.rowIdx : null;
      const targetSec = dropCoords && typeof dropCoords.sec === "number" ? dropCoords.sec : null;
      await importFilesToMediaPool(mediaFiles, null, {
        autoAdd: true,
        targetRowIdx: targetRow,
        startAtSec: targetSec,
      });
    } else {
      await importFilesToMediaPool(mediaFiles, null, false);
    }
  }

  window.__onPyWebViewDrop = async (paths, clientX, clientY) => {
    const p = pendingDrop;
    pendingDrop = null;
    if (p && p.timer) clearTimeout(p.timer);
    if (!Array.isArray(paths) || !paths.length) return;

    let zone = p ? p.zone : "media";
    let dropCoords = p ? p.coords : null;
    if (!p && typeof clientX === "number" && typeof clientY === "number") {
      const el = document.elementFromPoint(clientX, clientY);
      if (el) {
        if (el.closest("#timeline-dropzone")) zone = "timeline";
        else if (el.closest("#sticker-dropzone")) zone = "sticker";
        else if (el.closest("#tts-text-input")) zone = "tts";
      }
    }
    try {
      await handleDroppedPaths(zone, paths, dropCoords);
    } catch (err) {
      toast(err.message, "error");
    }
  };

  function captureDropEvent(e, zone, coords = null) {
    const files = Array.from(e.dataTransfer.files || []);
    if (!files.length) return;
    const directPaths = files.map((f) => f.pywebviewFullPath || f.path).filter(Boolean);
    if (directPaths.length === files.length) {
      handleDroppedPaths(zone, directPaths, coords).catch((err) => toast(err.message, "error"));
      return;
    }
    if (hasPyWebView()) {
      // PyWebView DOMEventHandler delivers full paths via __onPyWebViewDrop right after bubble phase
      if (pendingDrop && pendingDrop.timer) clearTimeout(pendingDrop.timer);
      const token = uid();
      pendingDrop = {
        token,
        zone,
        coords,
        timer: setTimeout(async () => {
          if (!pendingDrop || pendingDrop.token !== token) return;
          pendingDrop = null;
          try {
            const uploaded = await resolveInputFiles(files);
            await handleDroppedPaths(zone, uploaded, coords);
          } catch (err) {
            toast(err.message, "error");
          }
        }, 550),
      };
      return;
    }
    resolveInputFiles(files)
      .then((paths) => handleDroppedPaths(zone, paths, coords))
      .catch((err) => toast(err.message, "error"));
  }

  // ---------------- Project Auto-Save / Restore ----------------
  let saveWorkspaceTimer = null;

  function scheduleSaveWorkspace() {
    if (state.restoringWorkspace) return;
    if (saveWorkspaceTimer) clearTimeout(saveWorkspaceTimer);
    saveWorkspaceTimer = setTimeout(async () => {
      try {
        const snapshot = {
          mediaPool: state.mediaPool.map((m) => ({
            id: m.id,
            name: m.name,
            path: m.path,
            duration: m.duration,
            tag: m.tag,
            isVideo: m.isVideo,
          })),
          tracks: state.tracks.map((tr) => ({
            ...tr,
            clips: tr.clips.map((c) => {
              const copy = { ...c };
              delete copy.peaks;
              return copy;
            }),
          })),
          stickerPool: state.stickerPool,
          stageOverlays: state.stageOverlays,
          subtitles: state.subtitles,
          subtitleStyle: state.subtitleStyle,
          showSubtitles: state.showSubtitles,
          ocrRoi: state.ocrRoi,
          aspectRatio: state.aspectRatio,
          cropX: state.cropX,
          cropY: state.cropY,
          activeVideoPath: state.activeVideoPath,
          chainAddMode: state.chainAddMode,
        };
        await api("/api/project/state", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ state: snapshot }),
        });
      } catch (_) {}
    }, 900);
  }

  async function restoreWorkspace() {
    try {
      const res = await api("/api/project/state");
      const saved = res && res.state;
      if (!saved) return;
      state.restoringWorkspace = true;

      if (saved.ocrRoi) {
        state.ocrRoi = saved.ocrRoi;
        syncOcrRoiInputs();
      }
      if (typeof saved.showSubtitles === "boolean") {
        state.showSubtitles = saved.showSubtitles;
        $("btn-toggle-sub-preview").classList.toggle("active", state.showSubtitles);
      }
      if (typeof saved.chainAddMode === "boolean") {
        state.chainAddMode = saved.chainAddMode;
        $("btn-chain-mode").classList.toggle("active", state.chainAddMode);
      }
      if (saved.aspectRatio) {
        state.aspectRatio = saved.aspectRatio;
        $("stage-aspect-ratio").value = saved.aspectRatio;
      }
      if (typeof saved.cropX === "number") state.cropX = saved.cropX;
      if (typeof saved.cropY === "number") state.cropY = saved.cropY;
      if (Array.isArray(saved.stickerPool)) {
        state.stickerPool = saved.stickerPool;
        renderStickerPool();
      }
      if (Array.isArray(saved.stageOverlays)) {
        state.stageOverlays = saved.stageOverlays.map((o) => ({ ...o, lane: o.lane ?? 0 }));
      }
      if (Array.isArray(saved.subtitles)) {
        state.subtitles = saved.subtitles;
      }
      if (saved.subtitleStyle && typeof saved.subtitleStyle === "object") {
        state.subtitleStyle = { ...DEFAULT_SUBTITLE_STYLE, ...saved.subtitleStyle };
      }

      if (Array.isArray(saved.mediaPool) && saved.mediaPool.length) {
        for (const m of saved.mediaPool) {
          state.mediaPool.push({ ...m, peaks: [], peaksLoading: true });
        }
        renderMediaPool();
        refreshOcrVideoSelector();
      }

      if (Array.isArray(saved.tracks) && saved.tracks.length) {
        state.tracks = saved.tracks.map((tr) => ({
          ...tr,
          clips: (tr.clips || []).map((c) => ({ ...c, peaks: [], peaksLoading: true })),
        }));
      }

      if (saved.activeVideoPath) {
        setStageVideoSource(saved.activeVideoPath);
      } else {
        const firstVid = state.mediaPool.find((m) => m.isVideo);
        if (firstVid) setStageVideoSource(firstVid.path);
      }

      renderStageOverlays();
      afterTimelineMutated();
      if (state.tracks.length || state.subtitles.length || state.stageOverlays.length) {
        zoomToFit();
      }

      // Reload cached waveform peaks in background for all mediaPool items AND timeline clips
      const peakPaths = new Set();
      for (const m of state.mediaPool) {
        if (m.path) peakPaths.add(m.path);
      }
      for (const tr of state.tracks) {
        for (const c of tr.clips) {
          if (c.path) peakPaths.add(c.path);
        }
      }
      for (const p of peakPaths) {
        fetchWaveformPeaksForPath(p);
      }
    } catch (_) {
    } finally {
      state.restoringWorkspace = false;
    }
  }

  // ---------------- Undo / Redo History ----------------
  function cloneEditorSnapshot() {
    return {
      tracks: state.tracks.map((tr) => ({
        ...tr,
        clips: tr.clips.map((c) => ({ ...c })),
      })),
      stageOverlays: state.stageOverlays.map((o) => ({ ...o })),
      subtitles: state.subtitles.map((s) => ({ ...s })),
      subtitleStyle: { ...state.subtitleStyle },
      selectedClipId: state.selectedClipId,
      selectedClipIds: Array.from(state.selectedClipIds),
      selectedTrackId: state.selectedTrackId,
      selectedOverlayId: state.selectedOverlayId,
      selectedSubtitleId: state.selectedSubtitleId,
    };
  }

  function applyEditorSnapshot(snap) {
    state.tracks = snap.tracks;
    state.stageOverlays = snap.stageOverlays;
    state.subtitles = snap.subtitles;
    if (snap.subtitleStyle) state.subtitleStyle = { ...DEFAULT_SUBTITLE_STYLE, ...snap.subtitleStyle };
    state.selectedClipId = snap.selectedClipId;
    state.selectedClipIds = new Set(snap.selectedClipIds || []);
    state.selectedTrackId = snap.selectedTrackId;
    state.selectedOverlayId = snap.selectedOverlayId;
    state.selectedSubtitleId = snap.selectedSubtitleId;
    renderStageOverlays();
    syncStageSubtitles();
    afterTimelineMutated();
  }

  function pushHistory() {
    state.undoStack.push(cloneEditorSnapshot());
    if (state.undoStack.length > MAX_HISTORY) state.undoStack.shift();
    state.redoStack.length = 0;
    updateHistoryButtons();
  }

  function undo() {
    if (!state.undoStack.length) return;
    stopPlayback();
    state.redoStack.push(cloneEditorSnapshot());
    applyEditorSnapshot(state.undoStack.pop());
    toast("Đã hoàn tác (Undo)");
  }

  function redo() {
    if (!state.redoStack.length) return;
    stopPlayback();
    state.undoStack.push(cloneEditorSnapshot());
    applyEditorSnapshot(state.redoStack.pop());
    toast("Đã làm lại (Redo)");
  }

  function updateHistoryButtons() {
    $("btn-undo").disabled = state.undoStack.length === 0;
    $("btn-redo").disabled = state.redoStack.length === 0;
  }

  function afterTimelineMutated() {
    updateHistoryButtons();
    renderTrackControls();
    updateInspector();
    updateProjectSummary();
    renderTimeline();
    scheduleSaveWorkspace();
  }

  $("btn-undo").addEventListener("click", undo);
  $("btn-redo").addEventListener("click", redo);

  // ---------------- Panel Tabs ----------------
  document.querySelectorAll(".panel-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchLeftTab(btn.dataset.ptab));
  });

  function switchLeftTab(name) {
    document.querySelectorAll(".panel-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.ptab === name);
    });
    document.querySelectorAll(".panel-content").forEach((c) => {
      c.classList.toggle("active", c.id === `ptab-${name}`);
    });
    if (name === "ocr") {
      refreshOcrVideoSelector();
    }
  }

  // ---------------- Auto-Setup Environment ----------------
  let wasInstallerRunning = false;
  async function refreshEnvironment(openModalIfMissing = false) {
    let shouldRepoll = false;
    try {
      const env = await api("/api/env");
      state.env = env;
      updateEnvUI(env);
      if (!env.ready && !env.ocr_ready && openModalIfMissing && !state.setupDismissed) {
        $("setup-modal").classList.remove("hidden");
      }
      if (wasInstallerRunning && !env.installer.running && env.installer.stage === "error") {
        toast(env.installer.message || "Tải tài nguyên bị lỗi.", "error");
        $("setup-modal").classList.remove("hidden");
      }
      wasInstallerRunning = Boolean(env.installer.running);
      shouldRepoll = wasInstallerRunning;
    } catch (_) {
      shouldRepoll = wasInstallerRunning;
    }
    if (shouldRepoll) {
      setTimeout(() => refreshEnvironment(false), 1200);
    }
  }

  function updateEnvUI(env) {
    const pill = $("btn-env-status");
    const pillText = $("env-status-text");
    pill.classList.remove("checking", "ready", "missing");

    if (env.installer.running) {
      pill.classList.add("checking");
      pillText.textContent = `Đang cài ${Math.round(env.installer.progress)}%`;
    } else if (env.ready && env.ocr_ready) {
      pill.classList.add("ready");
      pillText.textContent = env.components.ai_runtime.cuda_enabled ? "GPU + OCR" : "CPU + OCR";
    } else if (env.ocr_ready) {
      pill.classList.add("ready");
      pillText.textContent = "OCR sẵn sàng";
    } else if (env.ready) {
      pill.classList.add("ready");
      pillText.textContent = env.components.ai_runtime.cuda_enabled ? "GPU CUDA" : "CPU sẵn sàng";
    } else {
      pill.classList.add("missing");
      pillText.textContent = "Cần tải công cụ";
    }

    if (env.gpu.has_gpu) {
      const vram = env.gpu.vram_mb ? ` (${(env.gpu.vram_mb / 1024).toFixed(1)} GB VRAM)` : "";
      $("chk-gpu-desc").textContent = `Phát hiện: ${env.gpu.name}${vram}`;
    } else {
      $("chk-gpu-desc").textContent = "Không thấy GPU NVIDIA — sẽ dùng CPU";
    }

    const ffOk = env.components.ffmpeg.installed;
    $("chk-ffmpeg-badge").textContent = ffOk ? "Đã cài" : "Chưa có";
    $("chk-ffmpeg-badge").className = `check-badge ${ffOk ? "ok" : "missing"}`;

    const ocrOk = env.components.ocr_runtime && env.components.ocr_runtime.installed;
    $("chk-ocr-badge").textContent = ocrOk ? "Đã cài" : "Chưa có";
    $("chk-ocr-badge").className = `check-badge ${ocrOk ? "ok" : "missing"}`;

    const aiOk = env.components.ai_runtime.installed;
    $("chk-ai-badge").textContent = aiOk ? "Đã cài" : "Chưa có";
    $("chk-ai-badge").className = `check-badge ${aiOk ? "ok" : "missing"}`;

    const whOk = Boolean(env.whisper_ready);
    const chkWh = $("chk-whisper-badge");
    const btnSetupWh = $("btn-setup-whisper");
    if (chkWh) {
      chkWh.textContent = whOk ? "Đã tải" : "Chưa tải";
      chkWh.className = `check-badge ${whOk ? "ok" : "missing"}`;
    }
    const inst = env.installer;
    const isWhInstall = inst.running && (inst.stage === "whisper_pkg" || inst.stage === "whisper_model");
    if (btnSetupWh) {
      btnSetupWh.classList.toggle("hidden", whOk);
      btnSetupWh.disabled = inst.running;
    }

    const whSetupCard = $("whisper-setup-card");
    if (whSetupCard) whSetupCard.classList.toggle("hidden", whOk && !isWhInstall);
    const whProg = $("whisper-install-prog");
    if (whProg) {
      whProg.classList.toggle("hidden", !isWhInstall && !(inst.stage === "error" && $("subpanel-whisper") && !$("subpanel-whisper").classList.contains("hidden")));
      if (isWhInstall || inst.stage === "error") {
        $("whisper-inst-msg").textContent = inst.message || "Đang tải...";
        $("whisper-inst-pct").textContent = `${Math.round(inst.progress)}%`;
        $("whisper-inst-fill").style.width = `${inst.progress}%`;
      }
    }
    if ($("btn-install-whisper")) {
      $("btn-install-whisper").disabled = inst.running;
      $("btn-install-whisper").classList.toggle("hidden", whOk);
    }
    if ($("btn-cancel-whisper-inst")) {
      $("btn-cancel-whisper-inst").classList.toggle("hidden", !isWhInstall);
    }
    if ($("btn-start-whisper")) {
      $("btn-start-whisper").disabled = !whOk || isWhInstall;
    }

    const showProg = inst.running || inst.stage === "done" || inst.stage === "error";
    $("setup-progress-box").classList.toggle("hidden", !showProg);
    if (showProg) {
      $("setup-message").textContent = inst.message || "Đang xử lý...";
      $("setup-pct").textContent = `${Math.round(inst.progress)}%`;
      $("setup-bar-fill").style.width = `${inst.progress}%`;
      const logsEl = $("setup-logs");
      logsEl.textContent = (inst.logs || []).join("\n");
      logsEl.scrollTop = logsEl.scrollHeight;
    }

    $("btn-run-setup").disabled = inst.running;
    $("btn-run-setup-ocr").disabled = inst.running;
    $("btn-cancel-setup").classList.toggle("hidden", !inst.running);

    if (inst.stage === "done" && (env.ready || env.ocr_ready || env.whisper_ready) && !$("setup-modal").classList.contains("hidden")) {
      toast("Cài đặt hoàn tất!", "success");
      setTimeout(() => $("setup-modal").classList.add("hidden"), 800);
    }
  }

  $("btn-env-status").addEventListener("click", () => {
    refreshEnvironment(false);
    $("setup-modal").classList.remove("hidden");
  });
  $("btn-close-setup").addEventListener("click", () => {
    state.setupDismissed = true;
    $("setup-modal").classList.add("hidden");
  });
  $("btn-skip-setup").addEventListener("click", () => {
    state.setupDismissed = true;
    $("setup-modal").classList.add("hidden");
  });
  async function startInstallMode(mode) {
    try {
      await api("/api/env/install", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ force_cpu: $("chk-force-cpu").checked, mode }),
      });
      refreshEnvironment(false);
    } catch (err) {
      toast(err.message, "error");
    }
  }
  $("btn-run-setup").addEventListener("click", () => startInstallMode("all"));
  $("btn-run-setup-ocr").addEventListener("click", () => startInstallMode("ocr_only"));
  if ($("btn-setup-whisper")) {
    $("btn-setup-whisper").addEventListener("click", () => startInstallMode("whisper_only"));
  }
  if ($("btn-install-whisper")) {
    $("btn-install-whisper").addEventListener("click", () => startInstallMode("whisper_only"));
  }
  if ($("btn-cancel-whisper-inst")) {
    $("btn-cancel-whisper-inst").addEventListener("click", async () => {
      await api("/api/env/cancel", { method: "POST" });
    });
  }
  $("btn-cancel-setup").addEventListener("click", async () => {
    await api("/api/env/cancel", { method: "POST" });
  });

  $("btn-shortcuts-modal").addEventListener("click", () => $("shortcuts-modal").classList.remove("hidden"));
  $("btn-close-shortcuts").addEventListener("click", () => $("shortcuts-modal").classList.add("hidden"));

  // ---------------- Media Pool ----------------
  const inFlightPeakPaths = new Set();

  function computePeakMax(peaks) {
    if (!peaks || !peaks.length) return 1.0;
    let mx = 0;
    for (let i = 0; i < peaks.length; i++) {
      if (peaks[i] > mx) mx = peaks[i];
    }
    return Math.max(0.18, Math.min(1.0, mx));
  }

  function bucketMaxPeak(peaks, idxStart, idxEnd) {
    const len = peaks.length;
    const s = Math.max(0, Math.min(len - 1, idxStart));
    const e = Math.max(s, Math.min(len - 1, idxEnd));
    let m = 0;
    for (let i = s; i <= e; i++) {
      const v = peaks[i];
      if (v > m) m = v;
    }
    return m;
  }

  function fetchWaveformPeaksForPath(filePath) {
    if (!filePath || inFlightPeakPaths.has(filePath)) return;
    inFlightPeakPaths.add(filePath);
    api(`/api/audio/peaks?path=${encodeURIComponent(filePath)}&points=4000`)
      .then((peakData) => {
        if (!peakData || !Array.isArray(peakData.peaks)) return;
        const pMax = computePeakMax(peakData.peaks);
        const hasAudio = peakData.has_audio !== false && peakData.peaks.some((v) => v >= 0.012);
        for (const m of state.mediaPool) {
          if (m.path === filePath || m.path === peakData.path) {
            m.peaks = peakData.peaks;
            m.peakMax = pMax;
            m.hasAudio = hasAudio;
            m.peaksLoading = false;
          }
        }
        for (const tr of state.tracks) {
          for (const c of tr.clips) {
            if (c.path === filePath || c.path === peakData.path) {
              c.peaks = peakData.peaks;
              c.peakMax = pMax;
              c.hasAudio = hasAudio;
              c.peaksLoading = false;
            }
          }
        }
        renderMediaPool();
        renderTimeline();
      })
      .catch(() => {
        for (const m of state.mediaPool) {
          if (m.path === filePath) m.peaksLoading = false;
        }
        for (const tr of state.tracks) {
          for (const c of tr.clips) {
            if (c.path === filePath) c.peaksLoading = false;
          }
        }
        renderTimeline();
      })
      .finally(() => {
        inFlightPeakPaths.delete(filePath);
      });
  }

  async function importFilesToMediaPool(paths, tag = null, addOpts = false) {
    const opts = typeof addOpts === "boolean" ? { autoAdd: addOpts } : addOpts || {};
    let runningOffset = opts.startAtSec != null ? opts.startAtSec : null;

    for (const p of paths) {
      let item = state.mediaPool.find((m) => m.path === p);
      if (!item) {
        try {
          const data = await api(`/api/audio/probe?path=${encodeURIComponent(p)}&points=4000`);
          const isVid = isVideoPath(data.path || data.name);
          const hasCachedPeaks = Boolean(data.cached && Array.isArray(data.peaks) && data.peaks.length);
          item = {
            id: uid(),
            name: data.name,
            path: data.path,
            duration: data.duration,
            peaks: hasCachedPeaks ? data.peaks : [],
            peakMax: hasCachedPeaks ? computePeakMax(data.peaks) : 1.0,
            hasAudio: data.has_audio !== false,
            peaksLoading: !hasCachedPeaks,
            tag: tag || (isVid ? "VIDEO" : null),
            isVideo: isVid,
          };
          state.mediaPool.unshift(item);
          if (isVid && !state.activeVideoPath) {
            setStageVideoSource(item.path);
          }
          renderMediaPool();
          refreshOcrVideoSelector();
          scheduleSaveWorkspace();
          toast(`Đã nạp nhanh: ${item.name}`);

          if (!hasCachedPeaks) {
            fetchWaveformPeaksForPath(item.path);
          }
        } catch (err) {
          toast(`Lỗi nạp file: ${err.message}`, "error");
          continue;
        }
      }

      if (opts.autoAdd && item) {
        if (item.isVideo && !state.activeVideoPath) setStageVideoSource(item.path);
        const added = addMediaItemToTimeline(item, {
          targetRowIdx: opts.targetRowIdx,
          startAt: runningOffset,
          forceNewTrack: opts.forceNewTrack,
        });
        if (runningOffset != null && added) {
          runningOffset = round3(added.startTime + getClipTimelineDuration(added));
        }
      }
    }
  }

  function updateMediaDeleteButton() {
    const btn = $("btn-delete-media");
    const n = state.selectedMediaIds.size;
    btn.classList.toggle("hidden", n === 0);
    btn.textContent = n > 1 ? `🗑 Xóa (${n})` : "🗑 Xóa";
  }

  function deleteSelectedMediaItems() {
    if (!state.selectedMediaIds.size) return false;
    const count = state.selectedMediaIds.size;
    state.mediaPool = state.mediaPool.filter((m) => !state.selectedMediaIds.has(m.id));
    state.selectedMediaIds.clear();
    if (state.activeVideoPath && !state.mediaPool.some((m) => m.path === state.activeVideoPath)) {
      const nextVid = state.mediaPool.find((m) => m.isVideo);
      setStageVideoSource(nextVid ? nextVid.path : null);
    }
    renderMediaPool();
    refreshOcrVideoSelector();
    scheduleSaveWorkspace();
    toast(`Đã xóa ${count} tệp khỏi Khay Media.`);
    return true;
  }

  $("btn-delete-media").addEventListener("click", deleteSelectedMediaItems);

  function drawMiniWaveform(canvas, peaks, peakMax = 1.0, loading = false) {
    const ctx = canvas.getContext("2d");
    const w = (canvas.width = 160);
    const h = (canvas.height = 62);
    ctx.clearRect(0, 0, w, h);

    const baseY = h - 7;
    // CapCut-style thin baseline so silent gaps are crystal clear
    ctx.fillStyle = "rgba(255, 255, 255, 0.14)";
    ctx.fillRect(2, baseY, w - 4, 1);

    if (loading || !peaks || !peaks.length) {
      if (loading) {
        ctx.fillStyle = "rgba(0, 210, 211, 0.35)";
        ctx.font = "600 9.5px Segoe UI, sans-serif";
        ctx.fillText("Đang đọc sóng âm...", 8, h / 2 + 3);
      }
      return;
    }

    const refMax = Math.max(0.18, Number(peakMax) || computePeakMax(peaks));
    const bars = 64;
    const step = peaks.length / bars;
    const maxH = h - 18;
    const barSlot = (w - 4) / bars;

    for (let i = 0; i < bars; i++) {
      const i0 = Math.floor(i * step);
      const i1 = Math.max(i0, Math.floor((i + 1) * step) - 1);
      const raw = bucketMaxPeak(peaks, i0, i1);
      if (raw < 0.014) continue; // Silence -> flat baseline only
      const norm = Math.pow(Math.min(1.0, raw / refMax), 0.78);
      const bh = Math.max(2, norm * maxH);
      const bx = 2 + i * barSlot;
      const bw = Math.max(1.3, barSlot - 0.6);
      ctx.fillStyle = "rgba(0, 210, 211, 0.75)";
      ctx.fillRect(bx, baseY - bh, bw, bh);
      ctx.fillStyle = "rgba(165, 243, 252, 0.92)";
      ctx.fillRect(bx, baseY - bh, bw, 1.3);
    }
  }

  function renderMediaPool() {
    const count = state.mediaPool.length;
    $("media-count").textContent = `${count} tệp`;
    $("media-empty").classList.toggle("hidden", count > 0);
    $("media-grid").classList.toggle("hidden", count === 0);
    updateMediaDeleteButton();

    const grid = $("media-grid");
    grid.innerHTML = "";
    for (const item of state.mediaPool) {
      const card = document.createElement("div");
      card.className = `media-card ${state.selectedMediaIds.has(item.id) ? "selected" : ""}`;
      card.dataset.mediaId = item.id;
      card.draggable = true;
      card.title = `${item.name}\nKéo vào hàng bất kỳ dưới Timeline (hoặc giữ Shift+bấm ＋ để tạo hàng mới)`;

      card.innerHTML = `
        <div class="media-thumb">
          <canvas></canvas>
          ${item.tag ? `<span class="media-stem-tag">${escapeHtml(item.tag)}</span>` : ""}
          <span class="media-dur-tag">${formatTime(item.duration, false)}</span>
          <button class="media-sep-btn" title="Tách giọng AI (Demucs)">✨ Tách</button>
          <button class="media-add-btn" title="Thêm xuống Timeline (Shift+Click để tách hàng mới)">＋</button>
        </div>
        <div class="media-name">${escapeHtml(item.name)}</div>
      `;

      drawMiniWaveform(card.querySelector("canvas"), item.peaks, item.peakMax, item.peaksLoading);

      card.addEventListener("click", (e) => {
        e.stopPropagation();
        state.selectedClipId = null;
        state.selectedClipIds.clear();
        state.selectedOverlayId = null;
        state.selectedSubtitleId = null;
        if (e.ctrlKey || e.metaKey) {
          if (state.selectedMediaIds.has(item.id)) state.selectedMediaIds.delete(item.id);
          else state.selectedMediaIds.add(item.id);
        } else {
          state.selectedMediaIds.clear();
          state.selectedMediaIds.add(item.id);
        }
        if (item.isVideo) setStageVideoSource(item.path);
        renderMediaPool();
        updateInspector();
        renderTimeline();
      });

      card.addEventListener("dragstart", (e) => {
        e.dataTransfer.setData("application/x-editkhmer-media", item.id);
        state.drag = { mode: "media-drag", mediaItem: item };
      });
      card.addEventListener("dragend", () => {
        if (state.drag && state.drag.mode === "media-drag") state.drag = null;
        state.dropPreview = null;
        state.snapGuideSec = null;
        renderTimeline();
      });

      card.querySelector(".media-add-btn").addEventListener("click", (e) => {
        e.stopPropagation();
        if (item.isVideo) setStageVideoSource(item.path);
        addMediaItemToTimeline(item, { forceNewTrack: e.shiftKey });
      });

      card.querySelector(".media-sep-btn").addEventListener("click", (e) => {
        e.stopPropagation();
        const target = resolveTimelineTarget({ videoOnly: false, preferPath: item.path });
        triggerSeparateTarget(target || {
          path: item.path,
          name: item.name,
          startSec: 0,
          endSec: round3(item.duration || 0),
          timelineStart: 0,
        });
      });

      grid.appendChild(card);
    }
  }

  // Marquee drag-to-select multiple files in Media Pool
  let mediaMarquee = null;
  const mediaWrap = $("media-dropzone");
  const mediaMarqueeEl = $("media-marquee");
  mediaWrap.addEventListener("mousedown", (e) => {
    if (e.target.closest(".media-card") || e.target.closest(".media-empty")) return;
    const rect = mediaWrap.getBoundingClientRect();
    const x = e.clientX - rect.left + mediaWrap.scrollLeft;
    const y = e.clientY - rect.top + mediaWrap.scrollTop;
    mediaMarquee = { x1: x, y1: y, x2: x, y2: y };
    if (!e.ctrlKey && !e.metaKey) state.selectedMediaIds.clear();
    mediaMarqueeEl.classList.remove("hidden");
  });
  window.addEventListener("mousemove", (e) => {
    if (!mediaMarquee) return;
    const rect = mediaWrap.getBoundingClientRect();
    mediaMarquee.x2 = e.clientX - rect.left + mediaWrap.scrollLeft;
    mediaMarquee.y2 = e.clientY - rect.top + mediaWrap.scrollTop;
    const left = Math.min(mediaMarquee.x1, mediaMarquee.x2);
    const top = Math.min(mediaMarquee.y1, mediaMarquee.y2);
    const width = Math.abs(mediaMarquee.x2 - mediaMarquee.x1);
    const height = Math.abs(mediaMarquee.y2 - mediaMarquee.y1);
    Object.assign(mediaMarqueeEl.style, { left: `${left}px`, top: `${top}px`, width: `${width}px`, height: `${height}px` });

    const selRect = mediaMarqueeEl.getBoundingClientRect();
    $("media-grid").querySelectorAll(".media-card").forEach((card) => {
      const cr = card.getBoundingClientRect();
      const overlap = !(cr.right < selRect.left || cr.left > selRect.right || cr.bottom < selRect.top || cr.top > selRect.bottom);
      if (overlap) state.selectedMediaIds.add(card.dataset.mediaId);
    });
    $("media-grid").querySelectorAll(".media-card").forEach((card) => {
      card.classList.toggle("selected", state.selectedMediaIds.has(card.dataset.mediaId));
    });
    updateMediaDeleteButton();
  });
  window.addEventListener("mouseup", () => {
    if (mediaMarquee) {
      mediaMarquee = null;
      mediaMarqueeEl.classList.add("hidden");
    }
  });

  async function pickMediaFiles() {
    if (hasPyWebView()) {
      const picked = await window.pywebview.api.pick_audio_files(true);
      if (picked && picked.length) await importFilesToMediaPool(picked);
    } else {
      $("input-import-media").click();
    }
  }

  $("btn-import-media").addEventListener("click", pickMediaFiles);
  $("media-empty").addEventListener("click", pickMediaFiles);
  $("input-import-media").addEventListener("change", async (e) => {
    const paths = await resolveInputFiles(e.target.files);
    await importFilesToMediaPool(paths);
    e.target.value = "";
  });

  const mediaDrop = $("media-dropzone");
  mediaDrop.addEventListener("dragover", (e) => {
    e.preventDefault();
    mediaDrop.classList.add("dragover");
  });
  mediaDrop.addEventListener("dragleave", () => mediaDrop.classList.remove("dragover"));
  mediaDrop.addEventListener("drop", (e) => {
    e.preventDefault();
    mediaDrop.classList.remove("dragover");
    if (e.dataTransfer.getData("application/x-editkhmer-media")) return;
    captureDropEvent(e, "media");
  });

  // ---------------- Demucs / MDX-Net Separation Queue ----------------
  $("sep-stems").addEventListener("change", () => {
    if ($("sep-stems").value === "4stems" && $("sep-model").value === "mdx_vocal") {
      $("sep-model").value = "htdemucs";
    }
  });
  $("sep-model").addEventListener("change", () => {
    if ($("sep-model").value === "mdx_vocal" && $("sep-stems").value !== "2stems") {
      $("sep-stems").value = "2stems";
    }
  });

  async function triggerSeparateTarget(target) {
    if (!target || !target.path) {
      return toast("Hãy chọn một đoạn Video / Audio ở Timeline bên dưới.", "error");
    }
    const model = $("sep-model").value;
    const stems = $("sep-stems").value;
    const isMdx = model === "mdx_vocal" && stems === "2stems";
    if (state.env && !(isMdx ? (state.env.mdx_ready || state.env.ocr_ready || state.env.ready) : state.env.ready)) {
      $("setup-modal").classList.remove("hidden");
      toast(isMdx ? "Hãy bấm Cài đặt để thiết lập bộ ONNX trước khi tách giọng." : "Hãy bấm 'Tải & Cài đầy đủ' để cài Demucs AI trước khi tách 4 stems.", "error");
      return;
    }
    const startSec = round3(Math.max(0, target.startSec || 0));
    const endSec = round3(Math.max(0, target.endSec || 0));
    const timelineStart = round3(Math.max(0, target.timelineStart || 0));
    try {
      await api("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          input_path: target.path,
          stems,
          model,
          chunk_duration: Number($("sep-chunk").value),
          output_format: $("sep-format").value,
          device: "auto",
          start_sec: startSec,
          end_sec: endSec,
          timeline_start: timelineStart,
        }),
      });
      switchLeftTab("demucs");
      const rangeLabel = endSec > startSec
        ? `khúc ${formatTime(startSec, false)} → ${formatTime(endSec, false)}`
        : "toàn tệp";
      toast(isMdx ? `Đang tách giọng nhanh (MDX-Net) ${rangeLabel}!` : `Đang tách giọng (Demucs) ${rangeLabel}!`, "success");
      refreshJobs();
    } catch (err) {
      toast(`Không thể tách: ${err.message}`, "error");
    }
  }

  if ($("btn-start-sep")) {
    $("btn-start-sep").addEventListener("click", () => {
      const target = resolveTimelineTarget({ videoOnly: false });
      triggerSeparateTarget(target);
    });
  }

  async function refreshJobs() {
    try {
      const data = await api("/api/jobs");
      state.jobs = data.jobs || [];
      renderJobs();

      for (const job of state.jobs) {
        if (job.status === "completed" && job.output_files && !state.importedJobIds.has(job.id)) {
          state.importedJobIds.add(job.id);
          for (const [stem, outPath] of Object.entries(job.output_files)) {
            const label = stem === "vocals" ? "Vocals" : stem === "no_vocals" ? "Beat" : stem;
            importFilesToMediaPool([outPath], label, false);
          }
        }
      }
    } catch (_) {}
  }

  function renderJobs() {
    const activeCount = state.jobs.filter((j) => ["running", "merging", "queued"].includes(j.status)).length;
    const badge = $("jobs-badge");
    badge.textContent = String(activeCount);
    badge.classList.toggle("hidden", activeCount === 0);

    const container = $("jobs-list");
    if (!state.jobs.length) {
      container.innerHTML = `<div class="empty-jobs">Bấm nút <b>✨ Tách</b> trên bất kỳ tệp nào trong tab <b>Media</b> để tách giọng. Tự động lưu từng khúc, hỗ trợ Tạm dừng / Chạy tiếp.</div>`;
      return;
    }

    container.innerHTML = "";
    for (const job of state.jobs) {
      const card = document.createElement("div");
      card.className = "job-card";
      const eta = job.status === "running" && job.eta_seconds ? ` • ${formatEta(job.eta_seconds)}` : "";
      const rangeMeta = job.end_sec > job.start_sec
        ? `${formatTime(job.start_sec, false)}→${formatTime(job.end_sec, false)} • `
        : "";
      const stText = job.status === "completed"
        ? "Xong"
        : job.status === "running"
          ? `${Math.round(job.progress || 0)}%`
          : job.status === "paused"
            ? "Tạm dừng"
            : job.status;
      card.innerHTML = `
        <div class="job-top">
          <div class="job-name" title="${escapeHtml(job.input_name)}">${escapeHtml(job.input_name)}</div>
          <span class="job-badge ${job.status}">${escapeHtml(stText)}</span>
        </div>
        <div class="job-meta">${rangeMeta}${formatTime(job.total_duration, false)} • ${job.completed_chunks.length}/${job.total_chunks} khúc${eta}</div>
        ${job.message && job.status !== "completed" ? `<div class="job-meta" style="color:var(--cyan); margin-top:2px;">${escapeHtml(job.message)}</div>` : ""}
        <div class="progress-bar"><div class="progress-fill" style="width:${Math.min(100, job.progress || 0)}%"></div></div>
        <div class="job-actions"></div>
      `;

      const actions = card.querySelector(".job-actions");
      if (job.status === "running") {
        actions.appendChild(mkBtn("⏸ Tạm dừng", "btn-soft btn-xs", async () => {
          await api(`/api/jobs/${job.id}/pause`, { method: "POST" });
          refreshJobs();
        }));
      }
      if (job.status === "paused" || job.status === "failed") {
        actions.appendChild(mkBtn("▶ Chạy tiếp", "btn-cyan btn-xs", async () => {
          await api(`/api/jobs/${job.id}/resume`, { method: "POST" });
          refreshJobs();
        }));
      }
      if (job.status === "completed" && job.output_files) {
        actions.appendChild(mkBtn("＋ Xuống Timeline", "btn-cyan btn-xs", async () => {
          for (const [stem, p] of Object.entries(job.output_files)) {
            const tag = stem === "vocals" ? "Vocals" : stem === "no_vocals" ? "Beat" : stem;
            await importFilesToMediaPool([p], tag, {
              autoAdd: true,
              forceNewTrack: true,
              startAtSec: job.timeline_start || 0,
            });
          }
          zoomToFit();
        }));
        actions.appendChild(mkBtn("📂 Thư mục", "btn-soft btn-xs", async () => {
          await api("/api/system/open-folder", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ path: job.output_dir }),
          });
        }));
      }
      actions.appendChild(mkBtn("🗑", "btn-soft btn-xs", async () => {
        await api(`/api/jobs/${job.id}`, { method: "DELETE" });
        refreshJobs();
      }));

      container.appendChild(card);
    }
  }

  function mkBtn(label, cls, fn) {
    const b = document.createElement("button");
    b.className = cls;
    b.textContent = label;
    b.addEventListener("click", fn);
    return b;
  }

  // ---------------- Subtitle Tab (OCR Sub + Whisper AI) -> SRT ----------------
  document.querySelectorAll("[data-submode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.submode;
      document.querySelectorAll("[data-submode]").forEach((b) => b.classList.toggle("active", b.dataset.submode === mode));
      $("subpanel-ocr").classList.toggle("hidden", mode !== "ocr");
      $("subpanel-whisper").classList.toggle("hidden", mode !== "whisper");
      refreshOcrVideoSelector();
    });
  });

  function clipToTarget(c, extra = {}) {
    return {
      path: c.path,
      name: c.name,
      startSec: round3(Math.max(0, c.trimStart || 0)),
      endSec: round3(Math.max(c.trimStart || 0, c.trimEnd || 0)),
      timelineStart: round3(Math.max(0, c.startTime || 0)),
      ...extra,
    };
  }

  function resolveTimelineTarget({ videoOnly = true, preferPath = null, exactClip = null } = {}) {
    if (exactClip && (!videoOnly || isVideoPath(exactClip.path))) {
      return clipToTarget(exactClip, { fromSelection: true });
    }
    const selFound = state.selectedClipId ? findClipById(state.selectedClipId) : null;
    if (selFound && (!videoOnly || isVideoPath(selFound.clip.path)) && (!preferPath || selFound.clip.path === preferPath)) {
      return clipToTarget(selFound.clip, { fromSelection: true });
    }

    const candidates = [];
    for (const tr of state.tracks) {
      for (const c of tr.clips) {
        if ((!videoOnly || isVideoPath(c.path)) && (!preferPath || c.path === preferPath)) {
          candidates.push(c);
        }
      }
    }
    if (candidates.length) {
      const ph = state.playhead;
      const underPlayhead = candidates.find((c) => {
        const dur = Math.max(0.05, (c.trimEnd || 0) - (c.trimStart || 0));
        return ph >= (c.startTime || 0) - 0.05 && ph <= (c.startTime || 0) + dur + 0.05;
      });
      return clipToTarget(underPlayhead || candidates[0], { fromSelection: false, fromTimeline: true });
    }

    const poolItem = (preferPath && state.mediaPool.find((m) => m.path === preferPath && (!videoOnly || m.isVideo)))
      || state.mediaPool.find((m) => (!videoOnly || m.isVideo) && m.path === state.activeVideoPath)
      || state.mediaPool.find((m) => !videoOnly || m.isVideo);
    if (poolItem) {
      return {
        path: poolItem.path,
        name: poolItem.name,
        startSec: 0,
        endSec: round3(poolItem.duration || 0),
        timelineStart: 0,
        fromSelection: false,
        fromTimeline: false,
      };
    }
    return null;
  }

  function resolveSubtitleTarget(videoOnly = true) {
    return resolveTimelineTarget({ videoOnly });
  }

  function formatTargetSummary(el, target, emptyMsg) {
    if (!el) return;
    if (!target) {
      el.classList.remove("has-target");
      el.textContent = emptyMsg;
      return;
    }
    el.classList.add("has-target");
    const dur = Math.max(0, target.endSec - target.startSec);
    const rangeTxt = target.endSec > target.startSec
      ? `${formatTime(target.startSec, false)} → ${formatTime(target.endSec, false)} (dài ${formatTime(dur, false)})`
      : "toàn tệp";
    const prefix = target.fromSelection
      ? "🎯 Khúc đang chọn:"
      : target.fromTimeline
        ? "🎞 Khúc trên Timeline:"
        : "📄 Chưa chọn khúc dưới — quét:";
    el.textContent = `${prefix} ${target.name} • ${rangeTxt}`;
  }

  function refreshOcrVideoSelector() {
    formatTargetSummary(
      $("ocr-target-info"),
      resolveSubtitleTarget(true),
      "Hãy bấm chọn 1 đoạn Video ở Timeline bên dưới (hoặc kéo Video vào Khay Media)"
    );
    formatTargetSummary(
      $("whisper-target-info"),
      resolveSubtitleTarget(false),
      "Hãy bấm chọn 1 đoạn Video / Audio ở Timeline bên dưới"
    );
    formatTargetSummary(
      $("sep-target-info"),
      resolveTimelineTarget({ videoOnly: false }),
      "Hãy bấm chọn 1 đoạn Video / Audio ở Timeline bên dưới"
    );
  }

  function syncOcrRoiInputs() {
    renderOcrScanBox();
  }

  function renderOcrScanBox() {
    const box = $("stage-ocr-box");
    const btn = $("btn-toggle-ocr-box");
    btn.classList.toggle("active", state.ocrBoxVisible);
    box.classList.toggle("hidden", !state.ocrBoxVisible);
    if (!state.ocrBoxVisible) return;
    box.style.left = `${state.ocrRoi.xPct}%`;
    box.style.top = `${state.ocrRoi.yPct}%`;
    box.style.width = `${state.ocrRoi.widthPct}%`;
    box.style.height = `${state.ocrRoi.heightPct}%`;
  }

  function setOcrBoxVisible(visible) {
    state.ocrBoxVisible = Boolean(visible);
    renderOcrScanBox();
  }

  $("btn-toggle-ocr-box").addEventListener("click", () => {
    setOcrBoxVisible(!state.ocrBoxVisible);
    if (state.ocrBoxVisible && !state.activeVideoPath) {
      const firstVid = state.mediaPool.find((m) => m.isVideo);
      if (firstVid) setStageVideoSource(firstVid.path);
    }
  });

  document.querySelectorAll("[data-ocrpreset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const presets = {
        bottom: { xPct: 8, yPct: 76, widthPct: 84, heightPct: 16 },
        mid_low: { xPct: 10, yPct: 62, widthPct: 80, heightPct: 16 },
        top: { xPct: 8, yPct: 6, widthPct: 84, heightPct: 16 },
      };
      const p = presets[btn.dataset.ocrpreset];
      if (!p) return;
      state.ocrRoi = { ...p };
      state.ocrBoxVisible = true;
      renderOcrScanBox();
      scheduleSaveWorkspace();
    });
  });

  // Draggable & 8-handle Resizable OCR Scan Box on Stage
  (function initOcrBoxInteractions() {
    const boxEl = $("stage-ocr-box");
    boxEl.addEventListener("mousedown", (e) => {
      const handle = e.target.closest(".ov-handle");
      e.preventDefault();
      e.stopPropagation();
      const stageRect = $("stage-crop-frame").getBoundingClientRect();
      const startX = e.clientX;
      const startY = e.clientY;
      const orig = { ...state.ocrRoi };
      const dir = handle ? handle.dataset.dir : "move";

      function onMove(ev) {
        const dx = ((ev.clientX - startX) / Math.max(1, stageRect.width)) * 100;
        const dy = ((ev.clientY - startY) / Math.max(1, stageRect.height)) * 100;
        let nx = orig.xPct;
        let ny = orig.yPct;
        let nw = orig.widthPct;
        let nh = orig.heightPct;

        if (dir === "move") {
          nx = Math.max(0, Math.min(100 - orig.widthPct, orig.xPct + dx));
          ny = Math.max(0, Math.min(100 - orig.heightPct, orig.yPct + dy));
        } else {
          if (dir.includes("r")) nw = Math.max(5, Math.min(100 - orig.xPct, orig.widthPct + dx));
          if (dir.includes("l")) {
            const cDx = Math.max(-orig.xPct, Math.min(orig.widthPct - 5, dx));
            nx = orig.xPct + cDx;
            nw = orig.widthPct - cDx;
          }
          if (dir.includes("b")) nh = Math.max(3, Math.min(100 - orig.yPct, orig.heightPct + dy));
          if (dir.includes("t")) {
            const cDy = Math.max(-orig.yPct, Math.min(orig.heightPct - 3, dy));
            ny = orig.yPct + cDy;
            nh = orig.heightPct - cDy;
          }
        }
        state.ocrRoi = {
          xPct: round3(nx),
          yPct: round3(ny),
          widthPct: round3(nw),
          heightPct: round3(nh),
        };
        syncOcrRoiInputs();
      }
      function onUp() {
        window.removeEventListener("mousemove", onMove);
        window.removeEventListener("mouseup", onUp);
        scheduleSaveWorkspace();
      }
      window.addEventListener("mousemove", onMove);
      window.addEventListener("mouseup", onUp);
    });
  })();

  function mapStageRoiToVideoRoi(stageRoi) {
    const vid = $("stage-video");
    const ar = ASPECT_RATIOS[state.aspectRatio];
    if (!ar || !vid || !vid.videoWidth || !vid.videoHeight) {
      return stageRoi;
    }
    const natAr = vid.videoWidth / vid.videoHeight;
    let visW = 1.0;
    let visH = 1.0;
    if (natAr > ar) {
      visW = ar / natAr;
    } else {
      visH = natAr / ar;
    }
    const offX = (1.0 - visW) * state.cropX;
    const offY = (1.0 - visH) * state.cropY;
    return {
      xPct: round3((offX + (stageRoi.xPct / 100) * visW) * 100),
      yPct: round3((offY + (stageRoi.yPct / 100) * visH) * 100),
      widthPct: round3((stageRoi.widthPct / 100) * visW * 100),
      heightPct: round3((stageRoi.heightPct / 100) * visH * 100),
    };
  }

  $("btn-start-ocr").addEventListener("click", async () => {
    if (state.env && !state.env.ocr_ready) {
      $("setup-modal").classList.remove("hidden");
      toast("Hãy bấm '⚡ Chỉ cài OCR (~150MB)' trước khi quét phụ đề.", "error");
      return;
    }
    const target = resolveSubtitleTarget(true);
    if (!target) {
      return toast("Hãy chọn một đoạn Video ở Timeline bên dưới trước khi quét OCR.", "error");
    }
    setStageVideoSource(target.path);
    const roi = mapStageRoiToVideoRoi(state.ocrRoi);
    try {
      await api("/api/ocr/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          video_path: target.path,
          lang: $("ocr-lang").value,
          sample_fps: Number($("ocr-fps").value) || 2.0,
          roi,
          start_sec: target.startSec,
          end_sec: target.endSec,
          timeline_start: target.timelineStart,
        }),
      });
      toast(`Đang quét OCR khúc ${formatTime(target.startSec, false)} → ${formatTime(target.endSec, false)}...`, "success");
      refreshOcrJobs();
    } catch (err) {
      toast(`Lỗi OCR: ${err.message}`, "error");
    }
  });

  function loadSubtitlesToTimeline(cues, announce = true) {
    if (!Array.isArray(cues) || !cues.length) {
      if (announce) toast("Không có câu phụ đề nào để hiển thị.");
      return;
    }
    pushHistory();
    state.subtitles = cues.map((c) => ({
      id: uid(),
      start: round3(Math.max(0, Number(c.start) || 0)),
      end: round3(Math.max((Number(c.start) || 0) + 0.15, Number(c.end) || 1)),
      text: String(c.text || "").trim(),
    })).filter((c) => c.text);
    state.showSubtitles = true;
    $("btn-toggle-sub-preview").classList.add("active");
    if (state.subtitles.length) {
      state.selectedOverlayId = null;
      state.selectedClipId = null;
      state.selectedClipIds.clear();
      const t = state.playhead;
      const visibleCue = state.subtitles.find((s) => t >= s.start && t <= s.end);
      const targetCue = visibleCue || state.subtitles[0];
      state.selectedSubtitleId = targetCue.id;
      if (!visibleCue) {
        state.playhead = targetCue.start;
        syncVideoToPlayhead(true);
      }
    }
    renderStageOverlays();
    afterTimelineMutated();
    if (announce) {
      toast(`Đã đưa ${state.subtitles.length} câu phụ đề lên Timeline & màn hình! Kéo chữ trên video hoặc chỉnh màu/font ở bảng bên phải.`, "success");
    }
  }

  function openSubtitleStyleEditor() {
    if (!state.subtitles.length) {
      return toast("Chưa có phụ đề nào. Hãy kéo thả/nạp file .SRT hoặc quét OCR/Whisper trước.", "error");
    }
    const t = state.playhead;
    const atHead = state.subtitles.find((s) => t >= s.start && t <= s.end);
    const chosen =
      atHead ||
      state.subtitles.find((s) => s.id === state.selectedSubtitleId) ||
      state.subtitles[0];
    state.selectedSubtitleId = chosen.id;
    state.selectedOverlayId = null;
    state.selectedClipId = null;
    state.selectedClipIds.clear();
    state.showSubtitles = true;
    $("btn-toggle-sub-preview").classList.add("active");
    if (t < chosen.start || t > chosen.end) {
      state.playhead = chosen.start;
      syncVideoToPlayhead(true);
    }
    renderStageOverlays();
    afterTimelineMutated();
  }

  if ($("btn-open-sub-style")) {
    $("btn-open-sub-style").addEventListener("click", openSubtitleStyleEditor);
  }

  // Allow dropping .SRT (or video/audio) directly onto Phụ đề panel or Stage Preview
  for (const dropZoneId of ["ptab-ocr", "stage-canvas-box"]) {
    const dz = $(dropZoneId);
    if (!dz) continue;
    dz.addEventListener("dragover", (e) => {
      if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files")) {
        e.preventDefault();
      }
    });
    dz.addEventListener("drop", (e) => {
      if (!e.dataTransfer || !e.dataTransfer.files || !e.dataTransfer.files.length) return;
      e.preventDefault();
      captureDropEvent(e, "media");
    });
  }

  async function loadSrtFileByPath(filePath) {
    try {
      const data = await api("/api/subtitles/parse", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ file_path: filePath }),
      });
      loadSubtitlesToTimeline(data.cues);
    } catch (err) {
      toast(`Lỗi đọc SRT: ${err.message}`, "error");
    }
  }

  $("btn-import-srt-timeline").addEventListener("click", async () => {
    if (hasPyWebView()) {
      const picked = await window.pywebview.api.pick_text_files();
      if (picked && picked.length) await loadSrtFileByPath(picked[0]);
    } else {
      $("input-import-srt").click();
    }
  });
  $("input-import-srt").addEventListener("change", async (e) => {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    try {
      const text = await f.text();
      const data = await api("/api/subtitles/parse", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: text }),
      });
      loadSubtitlesToTimeline(data.cues);
    } catch (err) {
      toast(`Lỗi đọc SRT: ${err.message}`, "error");
    }
    e.target.value = "";
  });

  async function saveTimelineSubtitlesAsSrt() {
    if (!state.subtitles.length) return toast("Chưa có phụ đề nào trên Timeline.", "error");
    let outPath = null;
    if (hasPyWebView()) {
      outPath = await window.pywebview.api.pick_save_file("EditKhmer_Subtitles.srt", "srt");
      if (!outPath) return;
    }
    try {
      const res = await api("/api/subtitles/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          cues: state.subtitles,
          output_path: outPath,
          file_name: "EditKhmer_Subtitles.srt",
        }),
      });
      toast(`Đã lưu file .SRT tại: ${res.path}`, "success");
    } catch (err) {
      toast(`Lỗi lưu .SRT: ${err.message}`, "error");
    }
  }

  function sendSubtitlesToEdgeTts(cues, sourceName = "OCR_Subtitles.srt") {
    if (!cues || !cues.length) return toast("Chưa có nội dung phụ đề.", "error");
    const blocks = cues.map((c, i) => {
      const fmt = (sec) => {
        const msTot = Math.max(0, Math.round(sec * 1000));
        const h = Math.floor(msTot / 3600000);
        const m = Math.floor((msTot % 3600000) / 60000);
        const s = Math.floor((msTot % 60000) / 1000);
        const ms = msTot % 1000;
        const p = (n, w = 2) => String(n).padStart(w, "0");
        return `${p(h)}:${p(m)}:${p(s)},${p(ms, 3)}`;
      };
      return `${i + 1}\n${fmt(c.start)} --> ${fmt(c.end)}\n${c.text}`;
    });
    ttsState.selectedFilePath = null;
    ttsState.selectedFileName = sourceName;
    $("tts-file-label").textContent = sourceName;
    $("tts-text-input").value = blocks.join("\n\n");
    switchLeftTab("tts");
    toast("Đã chuyển phụ đề sang Edge-TTS! Chọn giọng Khmer/Việt rồi bấm Tạo giọng đọc.", "success");
  }

  function updateSubtitleTabBadge() {
    const activeCount =
      state.ocrJobs.filter((j) => ["running", "queued"].includes(j.status)).length +
      state.whisperJobs.filter((j) => ["running", "queued"].includes(j.status)).length;
    const badge = $("ocr-badge");
    badge.textContent = String(activeCount);
    badge.classList.toggle("hidden", activeCount === 0);
  }

  function renderSubtitleJobsContainer({ jobs, listEl, apiPrefix, getName, getMeta, emptyHtml, onRefresh }) {
    if (!listEl) return;
    if (!jobs.length) {
      listEl.innerHTML = `<div class="empty-jobs">${emptyHtml}</div>`;
      return;
    }
    listEl.innerHTML = "";
    for (const job of jobs) {
      const card = document.createElement("div");
      card.className = "job-card";
      const fileName = getName(job);
      const stLabel =
        job.status === "completed"
          ? `${job.cue_count} câu`
          : job.status === "running"
            ? `${Math.round(job.progress || 0)}%`
            : job.status === "paused"
              ? "Tạm dừng"
              : job.status === "cancelled"
                ? "Đã hủy"
                : job.status;
      card.innerHTML = `
        <div class="job-top">
          <div class="job-name" title="${escapeHtml(fileName)}">${escapeHtml(fileName)}</div>
          <span class="job-badge ${job.status}">${escapeHtml(stLabel)}</span>
        </div>
        <div class="job-meta">${escapeHtml(getMeta(job))}</div>
        <div class="progress-bar"><div class="progress-fill" style="width:${Math.min(100, job.progress || 0)}%"></div></div>
        <div class="job-actions"></div>
      `;

      const actions = card.querySelector(".job-actions");
      if (job.status === "running" || job.status === "queued") {
        actions.appendChild(mkBtn("⏸ Tạm dừng", "btn-soft btn-xs", async () => {
          await api(`${apiPrefix}/${job.id}/pause`, { method: "POST" });
          onRefresh();
        }));
        actions.appendChild(mkBtn("✕ Hủy", "btn-soft btn-xs", async () => {
          await api(`${apiPrefix}/${job.id}/cancel`, { method: "POST" });
          onRefresh();
        }));
      }
      if (job.status === "paused" || job.status === "failed" || job.status === "cancelled") {
        actions.appendChild(mkBtn("▶ Chạy tiếp", "btn-cyan btn-xs", async () => {
          await api(`${apiPrefix}/${job.id}/resume`, { method: "POST" });
          onRefresh();
        }));
      }
      if (job.status === "completed" && job.cue_count > 0) {
        actions.appendChild(mkBtn("👁 Lên Timeline", "btn-cyan btn-xs", async () => {
          const res = await api(`${apiPrefix}/${job.id}/cues`);
          loadSubtitlesToTimeline(res.cues);
        }));
        actions.appendChild(mkBtn("💾 Lưu .SRT", "btn-soft btn-xs", async () => {
          const res = await api(`${apiPrefix}/${job.id}/cues`);
          const defaultSrt = `${fileName.replace(/\.[^.]+$/, "")}.srt`;
          let outPath = null;
          if (hasPyWebView()) {
            outPath = await window.pywebview.api.pick_save_file(defaultSrt, "srt");
            if (!outPath) return;
          }
          const saved = await api("/api/subtitles/save", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              cues: res.cues,
              output_path: outPath,
              file_name: defaultSrt,
            }),
          });
          toast(`Đã lưu: ${saved.path}`, "success");
        }));
        actions.appendChild(mkBtn("🎙 Sang TTS", "btn-soft btn-xs", async () => {
          const res = await api(`${apiPrefix}/${job.id}/cues`);
          sendSubtitlesToEdgeTts(res.cues, `${fileName.replace(/\.[^.]+$/, "")}.srt`);
        }));
      }
      if (job.output_srt) {
        actions.appendChild(mkBtn("📂", "btn-soft btn-xs", async () => {
          await api("/api/system/open-folder", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ path: job.output_srt }),
          });
        }));
      }
      actions.appendChild(mkBtn("🗑", "btn-soft btn-xs", async () => {
        await api(`${apiPrefix}/${job.id}`, { method: "DELETE" });
        onRefresh();
      }));

      listEl.appendChild(card);
    }
  }

  async function refreshOcrJobs() {
    try {
      const data = await api("/api/ocr/jobs");
      state.ocrJobs = data.jobs || [];
      renderOcrJobs();

      for (const job of state.ocrJobs) {
        if (job.status === "completed" && job.cue_count > 0 && !state.importedOcrJobIds.has(job.id)) {
          state.importedOcrJobIds.add(job.id);
          try {
            const cueRes = await api(`/api/ocr/jobs/${job.id}/cues`);
            if (cueRes.cues && cueRes.cues.length) {
              loadSubtitlesToTimeline(cueRes.cues);
            }
          } catch (_) {}
        }
      }
    } catch (_) {}
  }

  function renderOcrJobs() {
    updateSubtitleTabBadge();
    renderSubtitleJobsContainer({
      jobs: state.ocrJobs,
      listEl: $("ocr-jobs-list"),
      apiPrefix: "/api/ocr/jobs",
      getName: (j) => j.video_name,
      getMeta: (j) => `${j.lang} • ${j.sample_fps}fps • ${j.message || ""}`,
      emptyHtml: "Kéo chỉnh <b>🎯 Khung quét chữ</b> bao quanh vùng phụ đề trên Video rồi bấm <b>🔍 Quét Sub OCR</b>. Xuất thẳng ra <b>.SRT</b> và hiện lên Timeline + màn hình!",
      onRefresh: refreshOcrJobs,
    });
  }

  async function refreshWhisperJobs() {
    try {
      const data = await api("/api/whisper/jobs");
      state.whisperJobs = data.jobs || [];
      renderWhisperJobs();

      for (const job of state.whisperJobs) {
        if (job.status === "completed" && job.cue_count > 0 && !state.importedWhisperJobIds.has(job.id)) {
          state.importedWhisperJobIds.add(job.id);
          try {
            const cueRes = await api(`/api/whisper/jobs/${job.id}/cues`);
            if (cueRes.cues && cueRes.cues.length) {
              loadSubtitlesToTimeline(cueRes.cues);
            }
          } catch (_) {}
        }
      }
    } catch (_) {}
  }

  function renderWhisperJobs() {
    updateSubtitleTabBadge();
    renderSubtitleJobsContainer({
      jobs: state.whisperJobs,
      listEl: $("whisper-jobs-list"),
      apiPrefix: "/api/whisper/jobs",
      getName: (j) => j.input_name,
      getMeta: (j) => `${j.language === "auto" ? "Tự nhận diện" : j.language} • ${j.task === "translate" ? "Dịch Anh" : "Large-v3-Turbo"} • ${j.message || ""}`,
      emptyHtml: "Chọn Video hoặc bản tách giọng (<b>Vocals</b>) rồi bấm <b>🎙 Bắt đầu Transcribe</b> để AI tự nghe và xuất file <b>.SRT</b> lên Timeline + màn hình.",
      onRefresh: refreshWhisperJobs,
    });
  }

  if ($("btn-start-whisper")) {
    $("btn-start-whisper").addEventListener("click", async () => {
      if (state.env && !state.env.whisper_ready) {
        toast("Hãy bấm 'Tải Whisper (~1.55 GB)' ở trên trước khi Transcribe.", "error");
        return;
      }
      const target = resolveSubtitleTarget(false);
      if (!target) {
        return toast("Hãy chọn một đoạn Video hoặc Audio ở Timeline bên dưới.", "error");
      }
      try {
        await api("/api/whisper/jobs", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            input_path: target.path,
            language: $("whisper-lang").value,
            task: $("whisper-task").value,
            start_sec: target.startSec,
            end_sec: target.endSec,
            timeline_start: target.timelineStart,
          }),
        });
        toast(`Đang Transcribe khúc ${formatTime(target.startSec, false)} → ${formatTime(target.endSec, false)}...`, "success");
        refreshWhisperJobs();
      } catch (err) {
        toast(`Lỗi Whisper: ${err.message}`, "error");
      }
    });
  }

  // ---------------- Timeline Row Model & Flexible Adding ----------------
  const rulerCanvas = $("ruler-canvas");
  const timelineCanvas = $("timeline-canvas");
  const scrollArea = $("canvas-scroll-area");
  const trackControlsList = $("track-controls-list");

  function getOverlayLaneCount() {
    if (!state.stageOverlays.length) return 0;
    let maxLane = 0;
    for (const ov of state.stageOverlays) {
      const ln = Number.isFinite(ov.lane) ? ov.lane : 0;
      if (ln > maxLane) maxLane = ln;
    }
    return maxLane + 1;
  }

  function compactOverlayLanes() {
    if (!state.stageOverlays.length) return;
    const used = [...new Set(state.stageOverlays.map((o) => (Number.isFinite(o.lane) ? o.lane : 0)))].sort((a, b) => a - b);
    const map = new Map();
    used.forEach((oldLane, idx) => map.set(oldLane, idx));
    for (const ov of state.stageOverlays) {
      ov.lane = map.get(Number.isFinite(ov.lane) ? ov.lane : 0) ?? 0;
    }
  }

  function getTimelineRows() {
    const rows = [];
    state.tracks.forEach((tr, idx) => {
      rows.push({ kind: "track", track: tr, trackIndex: idx, rowIdx: rows.length });
    });
    const showNewTrackSlot =
      state.drag && (state.drag.mode === "move" || state.drag.mode === "media-drag");
    if (showNewTrackSlot) {
      rows.push({ kind: "new-track-slot", rowIdx: rows.length });
    }
    if (state.subtitles.length > 0) {
      rows.push({ kind: "subtitle", rowIdx: rows.length });
    }
    const ovLanes = getOverlayLaneCount();
    for (let lane = 0; lane < ovLanes; lane++) {
      rows.push({ kind: "overlay", lane, rowIdx: rows.length });
    }
    if (state.drag && state.drag.mode === "ov-move") {
      rows.push({ kind: "new-overlay-slot", lane: ovLanes, rowIdx: rows.length });
    }
    return rows;
  }

  function createEmptyTrack(name = null) {
    const color = TRACK_COLORS[state.tracks.length % TRACK_COLORS.length];
    const tr = {
      id: uid(),
      name: name || `Luồng ${state.tracks.length + 1}`,
      color,
      volume: 1.0,
      muted: false,
      solo: false,
      clips: [],
    };
    state.tracks.push(tr);
    return tr;
  }

  function getClipSpeed(clip) {
    const s = Number(clip && clip.speed);
    if (!Number.isFinite(s) || s <= 0) return 1.0;
    return Math.max(0.25, Math.min(8.0, Math.round(s * 100) / 100));
  }

  function getClipTimelineDuration(clip) {
    const srcDur = Math.max(0.05, (clip.trimEnd || 0) - (clip.trimStart || 0));
    return Math.max(0.05, srcDur / getClipSpeed(clip));
  }

  function getTrackEnd(track) {
    let end = 0;
    for (const c of track.clips) {
      const ce = c.startTime + getClipTimelineDuration(c);
      if (ce > end) end = ce;
    }
    return round3(end);
  }

  function addMediaItemToTimeline(item, options = {}) {
    pushHistory();
    const forceNew = Boolean(options.forceNewTrack);
    const targetRowIdx = typeof options.targetRowIdx === "number" ? options.targetRowIdx : null;

    let track = null;
    let startAt = typeof options.startAt === "number" ? Math.max(0, round3(options.startAt)) : null;

    if (targetRowIdx != null && targetRowIdx >= 0 && targetRowIdx < state.tracks.length) {
      track = state.tracks[targetRowIdx];
      if (startAt == null) startAt = getTrackEnd(track);
    } else if (!forceNew && targetRowIdx == null && state.chainAddMode && state.tracks.length > 0) {
      track = state.tracks.find((t) => t.id === state.selectedTrackId) || state.tracks[state.tracks.length - 1];
      if (startAt == null) startAt = getTrackEnd(track);
    }

    if (!track) {
      track = createEmptyTrack(item.tag ? `[${item.tag}] ${item.name}` : item.name);
      if (startAt == null) startAt = 0;
    }

    const clipId = uid();
    const newClip = {
      id: clipId,
      name: item.name,
      path: item.path,
      duration: item.duration,
      peaks: item.peaks || [],
      peakMax: item.peakMax || computePeakMax(item.peaks),
      hasAudio: item.hasAudio !== false,
      peaksLoading: Boolean(item.peaksLoading),
      startTime: Math.max(0, round3(startAt)),
      trimStart: 0,
      trimEnd: item.duration,
      speed: 1.0,
      volume: 1.0,
      fadeIn: 0,
      fadeOut: 0,
    };
    track.clips.push(newClip);
    state.selectedTrackId = track.id;
    state.selectedClipId = clipId;
    state.selectedClipIds = new Set([clipId]);
    state.selectedOverlayId = null;
    state.selectedSubtitleId = null;
    afterTimelineMutated();
    if (state.tracks.length === 1 && track.clips.length === 1) zoomToFit();
    return newClip;
  }

  $("btn-add-track").addEventListener("click", () => {
    pushHistory();
    const tr = createEmptyTrack();
    state.selectedTrackId = tr.id;
    afterTimelineMutated();
  });

  $("btn-chain-mode").addEventListener("click", () => {
    state.chainAddMode = !state.chainAddMode;
    $("btn-chain-mode").classList.toggle("active", state.chainAddMode);
    scheduleSaveWorkspace();
    toast(
      state.chainAddMode
        ? "Chế độ Nối cùng hàng: Bấm ＋ sẽ nối tiếp vào cuối luồng đang chọn."
        : "Chế độ Xuống hàng mới: Bấm ＋ sẽ tạo luồng mới ở dưới."
    );
  });

  function getTimelineContentEnd() {
    let maxT = 0;
    for (const tr of state.tracks) {
      for (const c of tr.clips) {
        const end = c.startTime + getClipTimelineDuration(c);
        if (end > maxT) maxT = end;
      }
    }
    for (const ov of state.stageOverlays) {
      const end = (ov.startTime || 0) + (ov.duration || 0);
      if (end > maxT) maxT = end;
    }
    for (const sub of state.subtitles) {
      if (sub.end > maxT) maxT = sub.end;
    }
    return maxT;
  }

  function getTimelineCanvasDuration() {
    return Math.max(30, getTimelineContentEnd() * 1.12);
  }

  function findClipById(clipId) {
    if (!clipId) return null;
    for (const tr of state.tracks) {
      const idx = tr.clips.findIndex((c) => c.id === clipId);
      if (idx !== -1) return { track: tr, clip: tr.clips[idx], index: idx };
    }
    return null;
  }

  function findTargetClipForCut() {
    const sel = findClipById(state.selectedClipId);
    if (sel) return sel;
    for (const tr of state.tracks) {
      for (let i = 0; i < tr.clips.length; i++) {
        const c = tr.clips[i];
        const end = c.startTime + getClipTimelineDuration(c);
        if (state.playhead > c.startTime && state.playhead < end) {
          return { track: tr, clip: c, index: i };
        }
      }
    }
    return null;
  }

  function updateProjectSummary() {
    const total = getTimelineContentEnd();
    $("time-total").textContent = formatTime(total, false);
    $("timeline-empty").classList.toggle(
      "hidden",
      state.tracks.length > 0 || state.stageOverlays.length > 0 || state.subtitles.length > 0
    );
    if (!state.tracks.length && !state.stageOverlays.length && !state.subtitles.length) {
      $("project-summary").textContent = "Kéo thả file vào Khay Media để bắt đầu";
      $("stage-track-info").textContent = "Chưa có clip trên Timeline";
    } else {
      const clipCount = state.tracks.reduce((a, t) => a + t.clips.length, 0);
      $("project-summary").textContent =
        `${state.tracks.length} luồng • ${clipCount} đoạn • ${state.subtitles.length} sub • ${state.stageOverlays.length} lớp phủ • ${formatTime(total, false)}`;
      $("stage-track-info").textContent = `${state.tracks.length} luồng âm thanh đang hoạt động`;
    }
  }

  function renderTrackControls() {
    trackControlsList.innerHTML = "";
    const rows = getTimelineRows();

    for (const row of rows) {
      const el = document.createElement("div");
      if (row.kind === "track") {
        const tr = row.track;
        el.className = `track-ctrl ${tr.id === state.selectedTrackId ? "selected-track" : ""}`;
        el.innerHTML = `
          <div class="track-ctrl-top">
            <span class="track-dot" style="background:${tr.color}"></span>
            <span class="track-name" title="${escapeHtml(tr.name)}">${escapeHtml(tr.name)}</span>
            <button class="tl-btn" style="padding:1px 4px" data-act="remove" title="Xóa luồng">✕</button>
          </div>
          <div class="track-ctrl-bottom">
            <button class="mini-toggle ${tr.muted ? "active-mute" : ""}" data-act="mute" title="Tắt tiếng (Mute)">M</button>
            <button class="mini-toggle ${tr.solo ? "active-solo" : ""}" data-act="solo" title="Chỉ nghe luồng này (Solo)">S</button>
            <input class="track-vol" type="range" min="0" max="200" value="${Math.round(tr.volume * 100)}" title="Âm lượng luồng (0–200%)" />
            <span class="track-vol-pct">${Math.round(tr.volume * 100)}%</span>
          </div>
        `;
        el.addEventListener("click", () => {
          state.selectedTrackId = tr.id;
          renderTrackControls();
        });
        el.querySelector('[data-act="remove"]').addEventListener("click", (e) => {
          e.stopPropagation();
          stopPlayback();
          pushHistory();
          const idx = state.tracks.findIndex((t) => t.id === tr.id);
          if (idx !== -1) state.tracks.splice(idx, 1);
          if (state.selectedClipId && !findClipById(state.selectedClipId)) {
            state.selectedClipId = null;
            state.selectedClipIds.clear();
          }
          afterTimelineMutated();
        });
        el.querySelector('[data-act="mute"]').addEventListener("click", (e) => {
          e.stopPropagation();
          pushHistory();
          tr.muted = !tr.muted;
          afterTimelineMutated();
          syncAudioVolumes();
        });
        el.querySelector('[data-act="solo"]').addEventListener("click", (e) => {
          e.stopPropagation();
          pushHistory();
          tr.solo = !tr.solo;
          afterTimelineMutated();
          syncAudioVolumes();
        });
        const volInput = el.querySelector(".track-vol");
        const volPct = el.querySelector(".track-vol-pct");
        volInput.addEventListener("mousedown", () => pushHistory());
        volInput.addEventListener("input", (e) => {
          tr.volume = Number(e.target.value) / 100;
          volPct.textContent = `${Math.round(tr.volume * 100)}%`;
          syncAudioVolumes();
        });
      } else if (row.kind === "new-track-slot") {
        el.className = "track-ctrl";
        el.innerHTML = `<div class="track-ctrl-top"><span class="track-name" style="color:var(--cyan)">＋ Tạo hàng mới</span></div>`;
      } else if (row.kind === "subtitle") {
        el.className = `track-ctrl ${state.selectedSubtitleId ? "selected-track" : ""}`;
        el.innerHTML = `
          <div class="track-ctrl-top">
            <span class="track-dot" style="background:#f59e0b"></span>
            <span class="track-name">💬 Phụ đề (${state.subtitles.length})</span>
            <button class="tl-btn" style="padding:1px 4px" data-act="clear-sub" title="Xóa toàn bộ phụ đề">✕</button>
          </div>
          <div class="track-ctrl-bottom" style="gap:4px">
            <button class="mini-toggle ${state.showSubtitles ? "active-solo" : ""}" data-act="toggle-sub" title="Hiện/Ẩn phụ đề trên màn hình">👁</button>
            <button class="btn-soft btn-xs" style="padding:2px 6px; font-size:10px" data-act="style-sub" title="Chỉnh font, màu, viền, bong bóng CapCut">🎨 Kiểu</button>
            <button class="btn-soft btn-xs" style="padding:2px 6px; font-size:10px" data-act="save-srt">💾 .SRT</button>
            <button class="btn-soft btn-xs" style="padding:2px 6px; font-size:10px" data-act="to-tts">🎙 TTS</button>
          </div>
        `;
        el.querySelector('[data-act="style-sub"]').addEventListener("click", (e) => {
          e.stopPropagation();
          openSubtitleStyleEditor();
        });
        el.querySelector('[data-act="toggle-sub"]').addEventListener("click", (e) => {
          e.stopPropagation();
          state.showSubtitles = !state.showSubtitles;
          $("btn-toggle-sub-preview").classList.toggle("active", state.showSubtitles);
          syncStageSubtitles();
          renderTrackControls();
          scheduleSaveWorkspace();
        });
        el.querySelector('[data-act="save-srt"]').addEventListener("click", (e) => {
          e.stopPropagation();
          saveTimelineSubtitlesAsSrt();
        });
        el.querySelector('[data-act="to-tts"]').addEventListener("click", (e) => {
          e.stopPropagation();
          sendSubtitlesToEdgeTts(state.subtitles);
        });
        el.querySelector('[data-act="clear-sub"]').addEventListener("click", (e) => {
          e.stopPropagation();
          pushHistory();
          state.subtitles = [];
          state.selectedSubtitleId = null;
          afterTimelineMutated();
        });
      } else if (row.kind === "overlay") {
        const laneCount = state.stageOverlays.filter((o) => (o.lane ?? 0) === row.lane).length;
        el.className = `track-ctrl ${state.selectedOverlayId && state.stageOverlays.some((o) => o.id === state.selectedOverlayId && (o.lane ?? 0) === row.lane) ? "selected-track" : ""}`;
        el.innerHTML = `
          <div class="track-ctrl-top">
            <span class="track-dot" style="background:#a855f7"></span>
            <span class="track-name">🏷️ Lớp phủ ${row.lane + 1} (${laneCount})</span>
          </div>
          <div class="track-ctrl-bottom">
            <span class="muted-count" style="font-size:10px;">Kéo lên/xuống để đổi tầng</span>
          </div>
        `;
      } else if (row.kind === "new-overlay-slot") {
        el.className = "track-ctrl";
        el.innerHTML = `<div class="track-ctrl-top"><span class="track-name" style="color:#c084fc">＋ Tạo tầng lớp phủ mới</span></div>`;
      }
      trackControlsList.appendChild(el);
    }
  }

  // ---------------- Edit Operations (Split, Trim Left I, Trim Right O, Duplicate, Delete) ----------------
  function splitClipAtPlayhead() {
    if (state.selectedSubtitleId) {
      const sub = state.subtitles.find((s) => s.id === state.selectedSubtitleId);
      if (sub) {
        if (state.playhead <= sub.start + 0.08 || state.playhead >= sub.end - 0.08) {
          return toast("Đặt vạch đỏ nằm bên trong câu phụ đề cần tách.");
        }
        pushHistory();
        const rightSub = {
          id: uid(),
          start: round3(state.playhead),
          end: sub.end,
          text: sub.text,
        };
        sub.end = round3(state.playhead);
        state.subtitles.push(rightSub);
        state.subtitles.sort((a, b) => a.start - b.start);
        state.selectedSubtitleId = rightSub.id;
        afterTimelineMutated();
        return;
      }
    }
    if (state.selectedOverlayId) {
      const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
      if (ov) {
        const ovEnd = ov.startTime + ov.duration;
        if (state.playhead <= ov.startTime + 0.05 || state.playhead >= ovEnd - 0.05) {
          return toast("Đặt vạch đỏ nằm bên trong thanh lớp phủ cần tách.");
        }
        pushHistory();
        const rightOv = {
          ...ov,
          id: uid(),
          startTime: round3(state.playhead),
          duration: round3(ovEnd - state.playhead),
        };
        ov.duration = round3(state.playhead - ov.startTime);
        state.stageOverlays.push(rightOv);
        state.selectedOverlayId = rightOv.id;
        renderStageOverlays();
        afterTimelineMutated();
        return;
      }
    }
    const found = findTargetClipForCut();
    if (!found) return toast("Chọn 1 clip và đặt vạch đỏ bên trong clip rồi bấm Tách (Ctrl+B / S).");
    const { track, clip, index } = found;
    const spd = getClipSpeed(clip);
    const clipEnd = clip.startTime + getClipTimelineDuration(clip);
    if (state.playhead <= clip.startTime + 0.05 || state.playhead >= clipEnd - 0.05) {
      return toast("Đặt vạch đỏ nằm trong đoạn cần tách.");
    }
    pushHistory();
    const splitPt = round3(clip.trimStart + (state.playhead - clip.startTime) * spd);
    const rightHalf = {
      ...clip,
      id: uid(),
      startTime: round3(state.playhead),
      trimStart: splitPt,
    };
    clip.trimEnd = splitPt;
    track.clips.splice(index + 1, 0, rightHalf);
    state.selectedClipId = rightHalf.id;
    state.selectedClipIds = new Set([rightHalf.id]);
    state.selectedTrackId = track.id;
    afterTimelineMutated();
  }

  function trimLeftToPlayhead() {
    if (state.selectedSubtitleId) {
      const sub = state.subtitles.find((s) => s.id === state.selectedSubtitleId);
      if (sub) {
        if (state.playhead <= sub.start + 0.05 || state.playhead >= sub.end - 0.05) {
          return toast("Đặt vạch đỏ bên trong phụ đề rồi bấm I.");
        }
        pushHistory();
        sub.start = round3(state.playhead);
        afterTimelineMutated();
        return;
      }
    }
    if (state.selectedOverlayId) {
      const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
      if (ov) {
        const ovEnd = ov.startTime + ov.duration;
        if (state.playhead <= ov.startTime + 0.05 || state.playhead >= ovEnd - 0.05) {
          return toast("Đặt vạch đỏ nằm bên trong thanh lớp phủ rồi bấm I để cắt bỏ bên trái.");
        }
        pushHistory();
        ov.duration = round3(ovEnd - state.playhead);
        ov.startTime = round3(state.playhead);
        renderStageOverlays();
        afterTimelineMutated();
        return;
      }
    }
    const found = findTargetClipForCut();
    if (!found) return toast("Chọn clip và đặt vạch đỏ bên trong clip để cắt bỏ bên trái (I).");
    const { track, clip } = found;
    const spd = getClipSpeed(clip);
    const clipEnd = clip.startTime + getClipTimelineDuration(clip);
    if (state.playhead <= clip.startTime + 0.05 || state.playhead >= clipEnd - 0.05) {
      return toast("Đặt vạch đỏ nằm bên trong clip rồi bấm I để cắt bỏ bên trái.");
    }
    pushHistory();
    const delta = state.playhead - clip.startTime;
    clip.trimStart = round3(clip.trimStart + delta * spd);
    clip.startTime = round3(state.playhead);
    state.selectedClipId = clip.id;
    state.selectedTrackId = track.id;
    afterTimelineMutated();
  }

  function trimRightToPlayhead() {
    if (state.selectedSubtitleId) {
      const sub = state.subtitles.find((s) => s.id === state.selectedSubtitleId);
      if (sub) {
        if (state.playhead <= sub.start + 0.05 || state.playhead >= sub.end - 0.05) {
          return toast("Đặt vạch đỏ bên trong phụ đề rồi bấm O.");
        }
        pushHistory();
        sub.end = round3(state.playhead);
        afterTimelineMutated();
        return;
      }
    }
    if (state.selectedOverlayId) {
      const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
      if (ov) {
        const ovEnd = ov.startTime + ov.duration;
        if (state.playhead <= ov.startTime + 0.05 || state.playhead >= ovEnd - 0.05) {
          return toast("Đặt vạch đỏ nằm bên trong thanh lớp phủ rồi bấm O để cắt bỏ bên phải.");
        }
        pushHistory();
        ov.duration = round3(state.playhead - ov.startTime);
        renderStageOverlays();
        afterTimelineMutated();
        return;
      }
    }
    const found = findTargetClipForCut();
    if (!found) return toast("Chọn clip và đặt vạch đỏ bên trong clip để cắt bỏ bên phải (O).");
    const { track, clip } = found;
    const spd = getClipSpeed(clip);
    const clipEnd = clip.startTime + getClipTimelineDuration(clip);
    if (state.playhead <= clip.startTime + 0.05 || state.playhead >= clipEnd - 0.05) {
      return toast("Đặt vạch đỏ nằm bên trong clip rồi bấm O để cắt bỏ bên phải.");
    }
    pushHistory();
    const keepDur = state.playhead - clip.startTime;
    clip.trimEnd = round3(clip.trimStart + keepDur * spd);
    state.selectedClipId = clip.id;
    state.selectedTrackId = track.id;
    afterTimelineMutated();
  }

  function duplicateSelectedClip() {
    if (state.selectedSubtitleId) {
      const sub = state.subtitles.find((s) => s.id === state.selectedSubtitleId);
      if (sub) {
        pushHistory();
        const dur = sub.end - sub.start;
        const copy = { id: uid(), start: round3(sub.end + 0.1), end: round3(sub.end + 0.1 + dur), text: sub.text };
        state.subtitles.push(copy);
        state.subtitles.sort((a, b) => a.start - b.start);
        state.selectedSubtitleId = copy.id;
        afterTimelineMutated();
        return;
      }
    }
    if (state.selectedOverlayId) {
      const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
      if (ov) {
        pushHistory();
        const copy = { ...ov, id: uid(), startTime: round3(ov.startTime + ov.duration + 0.2) };
        state.stageOverlays.push(copy);
        state.selectedOverlayId = copy.id;
        renderStageOverlays();
        afterTimelineMutated();
        return;
      }
    }
    const found = findClipById(state.selectedClipId);
    if (!found) return;
    pushHistory();
    const { track, clip } = found;
    const dur = getClipTimelineDuration(clip);
    const copy = { ...clip, id: uid(), startTime: round3(clip.startTime + dur + 0.1) };
    track.clips.push(copy);
    state.selectedClipId = copy.id;
    state.selectedClipIds = new Set([copy.id]);
    afterTimelineMutated();
  }

  function deleteSelectedClip() {
    if (state.selectedSubtitleId) {
      pushHistory();
      state.subtitles = state.subtitles.filter((s) => s.id !== state.selectedSubtitleId);
      state.selectedSubtitleId = null;
      afterTimelineMutated();
      return;
    }
    const ids = new Set(state.selectedClipIds);
    if (state.selectedClipId) ids.add(state.selectedClipId);
    if (!ids.size) return;
    pushHistory();
    for (const tr of state.tracks) {
      tr.clips = tr.clips.filter((c) => !ids.has(c.id));
    }
    state.selectedClipId = null;
    state.selectedClipIds.clear();
    afterTimelineMutated();
  }

  function updateClipboardButtons() {
    const hasSel = Boolean(
      state.selectedSubtitleId ||
      state.selectedOverlayId ||
      state.selectedClipId ||
      state.selectedClipIds.size > 0
    );
    const btnCopy = $("btn-copy");
    const btnPaste = $("btn-paste");
    if (btnCopy) btnCopy.disabled = !hasSel;
    if (btnPaste) btnPaste.disabled = !state.clipboard;
  }

  function hasTimeOverlap(items, getRange, startSec, endSec) {
    return items.some((it) => {
      const [s, e] = getRange(it);
      return startSec < e - 0.02 && endSec > s + 0.02;
    });
  }

  function copySelection() {
    if (state.selectedSubtitleId) {
      const sub = state.subtitles.find((s) => s.id === state.selectedSubtitleId);
      if (sub) {
        state.clipboard = { kind: "subtitle", item: { ...sub } };
        updateClipboardButtons();
        toast("Đã sao chép phụ đề");
        return true;
      }
    }
    if (state.selectedOverlayId) {
      const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
      if (ov) {
        state.clipboard = { kind: "overlay", item: { ...ov } };
        updateClipboardButtons();
        toast("Đã sao chép nhãn dán / lớp phủ");
        return true;
      }
    }
    const selIds = new Set(state.selectedClipIds);
    if (state.selectedClipId) selIds.add(state.selectedClipId);
    const entries = [];
    state.tracks.forEach((tr, origTrackIdx) => {
      for (const c of tr.clips) {
        if (selIds.has(c.id)) {
          entries.push({ origTrackIdx, trackId: tr.id, clip: { ...c } });
        }
      }
    });
    if (!entries.length) {
      toast("Hãy chọn một đoạn clip, nhãn dán hoặc phụ đề trước khi Copy", "error");
      return false;
    }
    entries.sort((a, b) => a.clip.startTime - b.clip.startTime);
    const minStart = entries[0].clip.startTime;
    state.clipboard = {
      kind: "clips",
      items: entries.map((e) => ({
        origTrackIdx: e.origTrackIdx,
        relStart: round3(e.clip.startTime - minStart),
        clip: e.clip,
      })),
    };
    updateClipboardButtons();
    const label = entries.length > 1 ? `${entries.length} đoạn` : `"${entries[0].clip.name || "đoạn clip"}"`;
    toast(`Đã sao chép ${label}`);
    return true;
  }

  function pasteClipboard() {
    const cb = state.clipboard;
    if (!cb) return false;
    pushHistory();

    if (cb.kind === "subtitle") {
      const dur = Math.max(0.2, round3((cb.item.end || 0) - (cb.item.start || 0)));
      let start = round3(Math.max(0, state.playhead));
      if (hasTimeOverlap(state.subtitles, (s) => [s.start, s.end], start, start + dur)) {
        const maxEnd = state.subtitles.reduce((m, s) => Math.max(m, s.end), 0);
        start = round3(maxEnd + 0.05);
      }
      const copy = { id: uid(), start, end: round3(start + dur), text: cb.item.text || "" };
      state.subtitles.push(copy);
      state.subtitles.sort((a, b) => a.start - b.start);
      state.selectedSubtitleId = copy.id;
      state.selectedOverlayId = null;
      state.selectedClipId = null;
      state.selectedClipIds.clear();
      state.playhead = copy.end;
      afterTimelineMutated();
      toast("Đã dán phụ đề");
      return true;
    }

    if (cb.kind === "overlay") {
      const dur = Math.max(0.2, cb.item.duration || 5);
      const targetLane = cb.item.lane ?? 0;
      const laneItems = state.stageOverlays.filter((o) => (o.lane ?? 0) === targetLane);
      let start = round3(Math.max(0, state.playhead));
      if (hasTimeOverlap(laneItems, (o) => [o.startTime, o.startTime + o.duration], start, start + dur)) {
        const maxEnd = laneItems.reduce((m, o) => Math.max(m, o.startTime + o.duration), 0);
        start = round3(maxEnd + 0.1);
      }
      const copy = { ...cb.item, id: uid(), startTime: start, duration: dur };
      state.stageOverlays.push(copy);
      state.selectedOverlayId = copy.id;
      state.selectedSubtitleId = null;
      state.selectedClipId = null;
      state.selectedClipIds.clear();
      state.playhead = round3(start + dur);
      renderStageOverlays();
      afterTimelineMutated();
      toast("Đã dán nhãn dán / lớp phủ");
      return true;
    }

    if (cb.kind === "clips" && cb.items?.length) {
      const items = cb.items;
      const distinctTracks = new Set(items.map((it) => it.origTrackIdx));
      const isMultiTrack = distinctTracks.size > 1;
      const minTrackIdx = Math.min(...items.map((it) => it.origTrackIdx));
      const selectedTrack = state.tracks.find((t) => t.id === state.selectedTrackId);
      const baseTrack = selectedTrack || state.tracks[items[0].origTrackIdx] || state.tracks[0] || createEmptyTrack();
      const baseTrackIdx = Math.max(0, state.tracks.indexOf(baseTrack));

      const resolveDestTrack = (item) => {
        if (!isMultiTrack) return baseTrack;
        const idx = baseTrackIdx + (item.origTrackIdx - minTrackIdx);
        while (state.tracks.length <= idx) {
          createEmptyTrack();
        }
        return state.tracks[idx];
      };

      const placements = items.map((it) => ({
        item: it,
        destTrack: resolveDestTrack(it),
        dur: getClipTimelineDuration(it.clip),
      }));

      let baseStart = round3(Math.max(0, state.playhead));
      const overlapsAtPlayhead = placements.some((p) => {
        const s = baseStart + p.item.relStart;
        return hasTimeOverlap(
          p.destTrack.clips,
          (c) => [c.startTime, c.startTime + getClipTimelineDuration(c)],
          s,
          s + p.dur
        );
      });
      if (overlapsAtPlayhead) {
        const maxTrackEnd = Math.max(...placements.map((p) => getTrackEnd(p.destTrack)));
        baseStart = round3(maxTrackEnd);
      }

      const pastedIds = [];
      let maxEnd = baseStart;
      for (const p of placements) {
        const startTime = round3(baseStart + p.item.relStart);
        const copy = { ...p.item.clip, id: uid(), startTime };
        p.destTrack.clips.push(copy);
        pastedIds.push(copy.id);
        maxEnd = Math.max(maxEnd, round3(startTime + p.dur));
      }

      state.selectedClipIds = new Set(pastedIds);
      state.selectedClipId = pastedIds[pastedIds.length - 1];
      state.selectedTrackId = placements[0].destTrack.id;
      state.selectedOverlayId = null;
      state.selectedSubtitleId = null;
      state.playhead = round3(maxEnd);
      afterTimelineMutated();
      const label = pastedIds.length > 1 ? `${pastedIds.length} đoạn` : `"${placements[0].item.clip.name || "đoạn clip"}"`;
      toast(`Đã dán ${label}`);
      return true;
    }
    return false;
  }

  $("btn-split").addEventListener("click", splitClipAtPlayhead);
  $("btn-trim-left").addEventListener("click", trimLeftToPlayhead);
  $("btn-trim-right").addEventListener("click", trimRightToPlayhead);
  $("btn-insp-trim-left").addEventListener("click", trimLeftToPlayhead);
  $("btn-insp-trim-right").addEventListener("click", trimRightToPlayhead);
  $("btn-duplicate").addEventListener("click", duplicateSelectedClip);
  $("btn-copy").addEventListener("click", copySelection);
  $("btn-paste").addEventListener("click", pasteClipboard);
  $("btn-delete-clip").addEventListener("click", deleteSelectedClip);

  $("btn-snap").addEventListener("click", () => {
    state.snapEnabled = !state.snapEnabled;
    $("btn-snap").classList.toggle("active", state.snapEnabled);
  });

  // ---------------- Zoom & Canvas Rendering ----------------
  const MIN_PPS = 0.015;
  const MAX_PPS = 600;
  const spacerEl = $("timeline-scroll-spacer");

  function sliderToPps(val) {
    return MIN_PPS * Math.pow(MAX_PPS / MIN_PPS, (Number(val) - 1) / 99);
  }
  function ppsToSlider(pps) {
    const c = Math.max(MIN_PPS, Math.min(MAX_PPS, pps));
    return Math.round(1 + (Math.log(c / MIN_PPS) / Math.log(MAX_PPS / MIN_PPS)) * 99);
  }
  function setZoom(newPps, anchorSec = null) {
    const oldPps = state.pxPerSec;
    const clamped = Math.max(MIN_PPS, Math.min(MAX_PPS, newPps));
    const viewW = scrollArea.clientWidth || 800;

    let focusSec = anchorSec;
    if (focusSec == null) {
      const phScreenX = state.playhead * oldPps - scrollArea.scrollLeft;
      if (phScreenX >= 0 && phScreenX <= viewW) {
        focusSec = state.playhead;
      } else {
        focusSec = (scrollArea.scrollLeft + viewW / 2) / oldPps;
      }
    }
    const focusScreenX = focusSec * oldPps - scrollArea.scrollLeft;

    state.pxPerSec = clamped;
    $("zoom-slider").value = String(ppsToSlider(state.pxPerSec));
    renderTimeline();

    const targetScrollLeft = Math.max(0, focusSec * clamped - Math.max(40, Math.min(viewW - 40, focusScreenX)));
    scrollArea.scrollLeft = targetScrollLeft;
    renderTimeline();
  }
  function zoomToFit() {
    const vw = Math.max(300, scrollArea.clientWidth - 40);
    state.pxPerSec = Math.max(MIN_PPS, Math.min(MAX_PPS, vw / getTimelineCanvasDuration()));
    $("zoom-slider").value = String(ppsToSlider(state.pxPerSec));
    scrollArea.scrollLeft = 0;
    renderTimeline();
  }

  $("zoom-slider").addEventListener("input", (e) => setZoom(sliderToPps(e.target.value)));
  $("btn-zoom-in").addEventListener("click", () => setZoom(state.pxPerSec * 1.45));
  $("btn-zoom-out").addEventListener("click", () => setZoom(state.pxPerSec / 1.45));
  $("btn-zoom-fit").addEventListener("click", zoomToFit);

  scrollArea.addEventListener("scroll", () => {
    trackControlsList.scrollTop = scrollArea.scrollTop;
    renderTimeline();
  });
  scrollArea.addEventListener("wheel", (e) => {
    if (e.ctrlKey) {
      e.preventDefault();
      const rect = scrollArea.getBoundingClientRect();
      const mouseSec = Math.max(0, (e.clientX - rect.left + scrollArea.scrollLeft) / state.pxPerSec);
      setZoom(state.pxPerSec * (e.deltaY < 0 ? 1.28 : 0.78), mouseSec);
    }
  }, { passive: false });

  function pickNiceTickStep(pps) {
    const steps = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200];
    for (const s of steps) if (s * pps >= 72) return s;
    return 7200;
  }

  function pickSubDivisions(step, pps) {
    if (step === 0.1) return 1;
    if (step <= 0.5 && (step / 5) * pps >= 8) return 5;
    if (step === 1 && 0.1 * pps >= 8) return 10;
    if (step === 1 && 0.2 * pps >= 8) return 5;
    if (step <= 10 && (step / 5) * pps >= 8) return 5;
    if (step === 60 && 10 * pps >= 8) return 6;
    if (step === 300 && 60 * pps >= 8) return 5;
    return 4;
  }

  function renderTimeline() {
    const dpr = window.devicePixelRatio || 1;
    const totalDur = getTimelineCanvasDuration();
    const viewW = Math.max(300, scrollArea.clientWidth || 800);
    const viewH = Math.max(160, scrollArea.clientHeight || 220);

    const rows = getTimelineRows();
    const contentW = Math.min(12_000_000, Math.max(viewW, Math.ceil(totalDur * state.pxPerSec)));
    const contentH = Math.max(viewH, rows.length * TRACK_HEIGHT);

    spacerEl.style.width = `${contentW}px`;
    spacerEl.style.height = `${contentH}px`;

    const scrollLeft = scrollArea.scrollLeft;
    const scrollTop = scrollArea.scrollTop;

    // Ruler
    rulerCanvas.width = Math.floor(viewW * dpr);
    rulerCanvas.height = Math.floor(26 * dpr);
    const rctx = rulerCanvas.getContext("2d");
    rctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    rctx.fillStyle = "#14151a";
    rctx.fillRect(0, 0, viewW, 26);

    const step = pickNiceTickStep(state.pxPerSec);
    const subDiv = pickSubDivisions(step, state.pxPerSec);
    const subStep = step / subDiv;
    const startSec = Math.floor(scrollLeft / state.pxPerSec / step) * step;
    const endSec = (scrollLeft + viewW) / state.pxPerSec;

    rctx.font = "10.5px Consolas, monospace";
    for (let t = Math.max(0, startSec); t <= endSec + step; t += step) {
      const x = Math.round(t * state.pxPerSec - scrollLeft) + 0.5;
      rctx.strokeStyle = "#454c63";
      rctx.beginPath();
      rctx.moveTo(x, 12);
      rctx.lineTo(x, 26);
      rctx.stroke();

      rctx.fillStyle = "#9aa1b3";
      rctx.fillText(formatTime(t, step < 1), x + 4, 10.5);

      if (subDiv > 1 && subStep * state.pxPerSec >= 6) {
        rctx.strokeStyle = "#2b3040";
        for (let k = 1; k < subDiv; k++) {
          const sx = Math.round((t + k * subStep) * state.pxPerSec - scrollLeft) + 0.5;
          if (sx < 0 || sx > viewW) continue;
          rctx.beginPath();
          rctx.moveTo(sx, 19);
          rctx.lineTo(sx, 26);
          rctx.stroke();
        }
      }
    }

    const phRulerX = state.playhead * state.pxPerSec - scrollLeft;
    if (phRulerX >= -8 && phRulerX <= viewW + 8) {
      rctx.fillStyle = "#00d2d3";
      rctx.beginPath();
      rctx.moveTo(phRulerX - 6, 0);
      rctx.lineTo(phRulerX + 6, 0);
      rctx.lineTo(phRulerX, 10);
      rctx.closePath();
      rctx.fill();
    }

    // Main Sticky Timeline Canvas
    timelineCanvas.style.width = `${viewW}px`;
    timelineCanvas.style.height = `${viewH}px`;
    timelineCanvas.width = Math.floor(viewW * dpr);
    timelineCanvas.height = Math.floor(viewH * dpr);
    const ctx = timelineCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, -scrollLeft * dpr, -scrollTop * dpr);

    ctx.fillStyle = "#101116";
    ctx.fillRect(scrollLeft, scrollTop, viewW + 2, viewH + 2);

    for (const row of rows) {
      const y = row.rowIdx * TRACK_HEIGHT;
      if (y + TRACK_HEIGHT < scrollTop || y > scrollTop + viewH) continue;

      if (row.kind === "track") {
        const tr = row.track;
        ctx.fillStyle = row.trackIndex % 2 === 0 ? "#12141b" : "#0f1117";
        ctx.fillRect(scrollLeft, y, viewW + 2, TRACK_HEIGHT);

        if (state.dropPreview && state.dropPreview.rowIdx === row.rowIdx) {
          ctx.fillStyle = "rgba(0, 210, 211, 0.08)";
          ctx.fillRect(scrollLeft, y, viewW + 2, TRACK_HEIGHT);
        }

        ctx.strokeStyle = "#20232e";
        ctx.beginPath();
        ctx.moveTo(scrollLeft, y + TRACK_HEIGHT - 0.5);
        ctx.lineTo(scrollLeft + viewW + 2, y + TRACK_HEIGHT - 0.5);
        ctx.stroke();

        for (const clip of tr.clips) {
          const clipSpeed = getClipSpeed(clip);
          const srcDur = Math.max(0.05, clip.trimEnd - clip.trimStart);
          const clipDur = getClipTimelineDuration(clip);
          const x = clip.startTime * state.pxPerSec;
          const w = Math.max(8, clipDur * state.pxPerSec);
          if (x + w < scrollLeft - 20 || x > scrollLeft + viewW + 20) continue;

          const isSel = clip.id === state.selectedClipId || state.selectedClipIds.has(clip.id);
          const cy = y + 6;
          const ch = TRACK_HEIGHT - 12;

          ctx.fillStyle = tr.muted ? "#232630" : `${tr.color}2e`;
          ctx.strokeStyle = isSel ? "#ffffff" : tr.color;
          ctx.lineWidth = isSel ? 2 : 1;
          roundRect(ctx, x, cy, w, ch, 5);
          ctx.fill();
          ctx.stroke();

          // CapCut-style bottom-up audio waveform (clear voiced peaks vs flat silent gaps)
          const waveBaseY = cy + ch - 4;
          const waveMaxH = Math.max(12, ch - 21);
          const visStart = Math.max(3, Math.floor(scrollLeft - x));
          const visEnd = Math.min(Math.ceil(w) - 3, Math.ceil(scrollLeft + viewW - x));

          if (visEnd > visStart) {
            // Subtle baseline across clip so silent segments stand out cleanly
            ctx.fillStyle = tr.muted ? "rgba(120, 128, 148, 0.22)" : "rgba(255, 255, 255, 0.16)";
            ctx.fillRect(x + visStart, waveBaseY, visEnd - visStart, 1);

            if (clip.peaks && clip.peaks.length && clip.duration > 0 && clip.hasAudio !== false) {
              const pLen = clip.peaks.length;
              const refMax = Math.max(0.18, Number(clip.peakMax) || computePeakMax(clip.peaks));
              const volGain = Math.min(1.5, Math.max(0, Number(clip.volume ?? 1)));
              const barStep = 2;
              const fillMain = tr.muted ? "rgba(105, 114, 136, 0.52)" : `${tr.color}bb`;
              const fillTop = tr.muted ? "rgba(148, 156, 176, 0.65)" : "#e0fefe";

              for (let px = visStart; px < visEnd; px += barStep) {
                const t0 = clip.trimStart + (px / w) * srcDur;
                const t1 = clip.trimStart + ((px + barStep) / w) * srcDur;
                const i0 = Math.floor((t0 / clip.duration) * pLen);
                const i1 = Math.max(i0, Math.floor((t1 / clip.duration) * pLen));
                const raw = bucketMaxPeak(clip.peaks, i0, i1);
                if (raw < 0.014 || volGain <= 0.001) continue; // Silence -> flat baseline only

                // Apply visual Fade In / Fade Out envelope like CapCut
                let envGain = 1.0;
                const localSec = (px / w) * clipDur;
                if (clip.fadeIn > 0.01 && localSec < clip.fadeIn) {
                  envGain *= Math.max(0.05, localSec / clip.fadeIn);
                }
                if (clip.fadeOut > 0.01 && localSec > clipDur - clip.fadeOut) {
                  envGain *= Math.max(0.05, (clipDur - localSec) / clip.fadeOut);
                }

                const norm = Math.pow(Math.min(1.0, raw / refMax), 0.78);
                const bh = Math.min(waveMaxH, Math.max(2, norm * waveMaxH * volGain * envGain));
                ctx.fillStyle = fillMain;
                ctx.fillRect(x + px, waveBaseY - bh, 1.5, bh);
                ctx.fillStyle = fillTop;
                ctx.fillRect(x + px, waveBaseY - bh, 1.5, 1.2);
              }
            } else if (clip.peaksLoading && w > 95) {
              ctx.fillStyle = "rgba(180, 195, 220, 0.55)";
              ctx.font = "500 10px Segoe UI, sans-serif";
              ctx.fillText("⏳ Đang đọc sóng âm...", x + 8, waveBaseY - 6);
            } else if (clip.hasAudio === false && w > 85) {
              ctx.fillStyle = "rgba(160, 168, 188, 0.55)";
              ctx.font = "500 10px Segoe UI, sans-serif";
              ctx.fillText("🔇 Không có âm thanh", x + 8, waveBaseY - 6);
            }
          }

          ctx.fillStyle = isSel ? "#ffffff" : tr.color;
          ctx.fillRect(x, cy, 3, ch);
          ctx.fillRect(x + w - 3, cy, 3, ch);

          ctx.save();
          ctx.beginPath();
          ctx.rect(x + 6, cy + 2, Math.max(0, w - 12), 15);
          ctx.clip();
          let labelX = x + 7;
          if (Math.abs(clipSpeed - 1.0) > 0.005) {
            const badge = `${Number(clipSpeed.toFixed(2))}x`;
            ctx.font = "700 10px Segoe UI, sans-serif";
            const bw = ctx.measureText(badge).width + 8;
            ctx.fillStyle = "rgba(0, 210, 211, 0.24)";
            roundRect(ctx, labelX, cy + 3, bw, 13, 3);
            ctx.fill();
            ctx.fillStyle = "#5ef2f2";
            ctx.fillText(badge, labelX + 4, cy + 13);
            labelX += bw + 5;
          }
          ctx.fillStyle = "#f1f3f8";
          ctx.font = "600 11px Segoe UI, sans-serif";
          ctx.fillText(clip.name, labelX, cy + 13);
          ctx.restore();
        }
      } else if (row.kind === "new-track-slot" || row.kind === "new-overlay-slot") {
        const isHovered = state.dropPreview && state.dropPreview.rowIdx === row.rowIdx;
        ctx.fillStyle = isHovered ? "rgba(0, 210, 211, 0.14)" : "rgba(255, 255, 255, 0.02)";
        ctx.fillRect(scrollLeft, y, viewW + 2, TRACK_HEIGHT);
        ctx.save();
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = isHovered ? "#00d2d3" : "#2f3444";
        ctx.strokeRect(scrollLeft + 8, y + 6, viewW - 16, TRACK_HEIGHT - 12);
        ctx.fillStyle = isHovered ? "#00d2d3" : "#6c7387";
        ctx.font = "600 11.5px Segoe UI, sans-serif";
        ctx.fillText(
          row.kind === "new-track-slot" ? "＋ Thả xuống đây để tạo hàng luồng mới" : "＋ Thả xuống đây để tạo tầng lớp phủ mới",
          scrollLeft + 18,
          y + TRACK_HEIGHT / 2 + 4
        );
        ctx.restore();
      } else if (row.kind === "subtitle") {
        ctx.fillStyle = "#17140d";
        ctx.fillRect(scrollLeft, y, viewW + 2, TRACK_HEIGHT);
        ctx.strokeStyle = "#2b2416";
        ctx.beginPath();
        ctx.moveTo(scrollLeft, y + TRACK_HEIGHT - 0.5);
        ctx.lineTo(scrollLeft + viewW + 2, y + TRACK_HEIGHT - 0.5);
        ctx.stroke();

        for (const sub of state.subtitles) {
          const x = sub.start * state.pxPerSec;
          const w = Math.max(10, (sub.end - sub.start) * state.pxPerSec);
          if (x + w < scrollLeft - 20 || x > scrollLeft + viewW + 20) continue;
          const isSel = sub.id === state.selectedSubtitleId;
          const cy = y + 12;
          const ch = TRACK_HEIGHT - 24;

          ctx.fillStyle = "rgba(245, 158, 11, 0.25)";
          ctx.strokeStyle = isSel ? "#ffffff" : "#f59e0b";
          ctx.lineWidth = isSel ? 2 : 1;
          roundRect(ctx, x, cy, w, ch, 5);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = isSel ? "#ffffff" : "#f59e0b";
          ctx.fillRect(x, cy, 3, ch);
          ctx.fillRect(x + w - 3, cy, 3, ch);

          ctx.save();
          ctx.beginPath();
          ctx.rect(x + 6, cy + 4, Math.max(0, w - 12), ch - 8);
          ctx.clip();
          ctx.fillStyle = "#fef3c7";
          ctx.font = "600 11.5px Segoe UI, sans-serif";
          ctx.fillText(sub.text.replace(/\n/g, " "), x + 7, cy + ch / 2 + 4);
          ctx.restore();
        }
      } else if (row.kind === "overlay") {
        ctx.fillStyle = "#161321";
        ctx.fillRect(scrollLeft, y, viewW + 2, TRACK_HEIGHT);
        if (state.dropPreview && state.dropPreview.rowIdx === row.rowIdx) {
          ctx.fillStyle = "rgba(168, 85, 247, 0.12)";
          ctx.fillRect(scrollLeft, y, viewW + 2, TRACK_HEIGHT);
        }
        ctx.strokeStyle = "#2b2340";
        ctx.beginPath();
        ctx.moveTo(scrollLeft, y + TRACK_HEIGHT - 0.5);
        ctx.lineTo(scrollLeft + viewW + 2, y + TRACK_HEIGHT - 0.5);
        ctx.stroke();

        for (const ov of state.stageOverlays) {
          if ((ov.lane ?? 0) !== row.lane) continue;
          const x = (ov.startTime || 0) * state.pxPerSec;
          const w = Math.max(10, (ov.duration || 10) * state.pxPerSec);
          if (x + w < scrollLeft - 20 || x > scrollLeft + viewW + 20) continue;

          const isSel = ov.id === state.selectedOverlayId;
          const cy = y + 12;
          const ch = TRACK_HEIGHT - 24;

          ctx.fillStyle = "rgba(168, 85, 247, 0.25)";
          ctx.strokeStyle = isSel ? "#ffffff" : "#a855f7";
          ctx.lineWidth = isSel ? 2 : 1;
          roundRect(ctx, x, cy, w, ch, 5);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = isSel ? "#ffffff" : "#a855f7";
          ctx.fillRect(x, cy, 4, ch);
          ctx.fillRect(x + w - 4, cy, 4, ch);

          ctx.save();
          ctx.beginPath();
          ctx.rect(x + 7, cy + 4, Math.max(0, w - 14), ch - 8);
          ctx.clip();
          ctx.fillStyle = "#f3e8ff";
          ctx.font = "600 11.5px Segoe UI, sans-serif";
          ctx.fillText(`🏷️ ${ov.name} (${formatTime(ov.duration, false)})`, x + 8, cy + ch / 2 + 4);
          ctx.restore();
        }
      }
    }

    // Draw Drop Ghost Preview when dragging a file from Media Pool over Timeline
    if (state.dropPreview && state.dropPreview.duration > 0) {
      const dp = state.dropPreview;
      const gx = dp.startSec * state.pxPerSec;
      const gw = Math.max(14, dp.duration * state.pxPerSec);
      const gy = dp.rowIdx * TRACK_HEIGHT + 6;
      const gh = TRACK_HEIGHT - 12;
      ctx.save();
      ctx.fillStyle = "rgba(0, 210, 211, 0.24)";
      ctx.strokeStyle = "#00d2d3";
      ctx.setLineDash([5, 3]);
      ctx.lineWidth = 2;
      roundRect(ctx, gx, gy, gw, gh, 5);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#ffffff";
      ctx.font = "600 11px Segoe UI, sans-serif";
      ctx.fillText(dp.label || "Thả vào đây", gx + 8, gy + 18);
      ctx.restore();
    }

    // Draw Magnet Snap Guide Line
    if (state.snapGuideSec != null) {
      const sx = state.snapGuideSec * state.pxPerSec;
      ctx.save();
      ctx.strokeStyle = "#fde047";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(sx, scrollTop);
      ctx.lineTo(sx, scrollTop + viewH);
      ctx.stroke();
      ctx.restore();
    }

    // Draw marquee selection box
    if (state.timelineMarquee) {
      const m = state.timelineMarquee;
      const mx = Math.min(m.x1, m.x2);
      const my = Math.min(m.y1, m.y2);
      const mw = Math.abs(m.x2 - m.x1);
      const mh = Math.abs(m.y2 - m.y1);
      ctx.fillStyle = "rgba(0, 210, 211, 0.16)";
      ctx.strokeStyle = "#00d2d3";
      ctx.lineWidth = 1;
      ctx.fillRect(mx, my, mw, mh);
      ctx.strokeRect(mx, my, mw, mh);
    }

    // Playhead vertical cyan line
    const phX = state.playhead * state.pxPerSec;
    ctx.strokeStyle = "#00d2d3";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(phX, scrollTop);
    ctx.lineTo(phX, scrollTop + viewH);
    ctx.stroke();

    $("stage-time-big").textContent = formatTime(state.playhead, true);
    $("time-current").textContent = formatTime(state.playhead, false);
    if (!state.isPlaying) syncStageVideo(false);
    syncStageOverlayVisibility();
    syncStageSubtitles();
  }

  function roundRect(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
  }

  // ---------------- Magnet Snapping (Both Start & End Edges + Guide Line) ----------------
  function gatherSnapCandidates(ignoreIdsSet) {
    const candidates = [0, state.playhead];
    for (const tr of state.tracks) {
      for (const c of tr.clips) {
        if (ignoreIdsSet && ignoreIdsSet.has(c.id)) continue;
        candidates.push(c.startTime, c.startTime + getClipTimelineDuration(c));
      }
    }
    for (const ov of state.stageOverlays) {
      if (ignoreIdsSet && ignoreIdsSet.has(ov.id)) continue;
      candidates.push(ov.startTime || 0, (ov.startTime || 0) + (ov.duration || 5));
    }
    for (const sub of state.subtitles) {
      if (ignoreIdsSet && ignoreIdsSet.has(sub.id)) continue;
      candidates.push(sub.start, sub.end);
    }
    return candidates;
  }

  function snapInterval(rawStart, dur, ignoreIdsSet) {
    if (!state.snapEnabled) {
      return { start: Math.max(0, rawStart), guideSec: null };
    }
    const thresholdSec = 10 / state.pxPerSec;
    const candidates = gatherSnapCandidates(ignoreIdsSet);

    let bestDist = thresholdSec;
    let snappedStart = rawStart;
    let guideSec = null;

    // Check left edge
    for (const cand of candidates) {
      const d = Math.abs(rawStart - cand);
      if (d < bestDist) {
        bestDist = d;
        snappedStart = cand;
        guideSec = cand;
      }
    }
    // Check right edge
    if (dur > 0) {
      const rawEnd = rawStart + dur;
      for (const cand of candidates) {
        const d = Math.abs(rawEnd - cand);
        if (d < bestDist && cand - dur >= 0) {
          bestDist = d;
          snappedStart = cand - dur;
          guideSec = cand;
        }
      }
    }
    return { start: Math.max(0, snappedStart), guideSec };
  }

  function snapPoint(rawSec, ignoreIdsSet) {
    const res = snapInterval(rawSec, 0, ignoreIdsSet);
    return res;
  }

  function hitTestClip(canvasX, canvasY) {
    const rows = getTimelineRows();
    const rowIdx = Math.floor(canvasY / TRACK_HEIGHT);
    if (rowIdx < 0 || rowIdx >= rows.length) return null;
    const row = rows[rowIdx];

    if (row.kind === "subtitle") {
      for (let i = state.subtitles.length - 1; i >= 0; i--) {
        const sub = state.subtitles[i];
        const w = Math.max(10, (sub.end - sub.start) * state.pxPerSec);
        const x = sub.start * state.pxPerSec;
        if (canvasX >= x - 4 && canvasX <= x + w + 4) {
          if (canvasX <= x + HANDLE_PX) return { isSubtitle: true, subtitle: sub, zone: "sub-trim-left" };
          if (canvasX >= x + w - HANDLE_PX) return { isSubtitle: true, subtitle: sub, zone: "sub-trim-right" };
          return { isSubtitle: true, subtitle: sub, zone: "sub-move" };
        }
      }
      return null;
    }

    if (row.kind === "overlay") {
      for (let i = state.stageOverlays.length - 1; i >= 0; i--) {
        const ov = state.stageOverlays[i];
        if ((ov.lane ?? 0) !== row.lane) continue;
        const w = Math.max(10, (ov.duration || 10) * state.pxPerSec);
        const x = (ov.startTime || 0) * state.pxPerSec;
        if (canvasX >= x - 4 && canvasX <= x + w + 4) {
          if (canvasX <= x + HANDLE_PX) return { isOverlay: true, overlay: ov, zone: "ov-trim-left" };
          if (canvasX >= x + w - HANDLE_PX) return { isOverlay: true, overlay: ov, zone: "ov-trim-right" };
          return { isOverlay: true, overlay: ov, zone: "ov-move" };
        }
      }
      return null;
    }

    if (row.kind === "track") {
      const track = row.track;
      for (let i = track.clips.length - 1; i >= 0; i--) {
        const clip = track.clips[i];
        const w = Math.max(8, getClipTimelineDuration(clip) * state.pxPerSec);
        const x = clip.startTime * state.pxPerSec;
        if (canvasX >= x - 4 && canvasX <= x + w + 4) {
          if (canvasX <= x + HANDLE_PX) return { track, clip, zone: "trim-left" };
          if (canvasX >= x + w - HANDLE_PX) return { track, clip, zone: "trim-right" };
          return { track, clip, zone: "move" };
        }
      }
    }
    return null;
  }

  function getTimelineCoords(e) {
    const rect = timelineCanvas.getBoundingClientRect();
    return {
      x: e.clientX - rect.left + scrollArea.scrollLeft,
      y: e.clientY - rect.top + scrollArea.scrollTop,
    };
  }

  rulerCanvas.addEventListener("mousedown", (e) => {
    const rect = rulerCanvas.getBoundingClientRect();
    seekPlayhead(Math.max(0, (e.clientX - rect.left + scrollArea.scrollLeft) / state.pxPerSec));
    state.drag = { mode: "scrub" };
  });

  timelineCanvas.addEventListener("mousedown", (e) => {
    const { x, y } = getTimelineCoords(e);
    const hit = hitTestClip(x, y);

    state.selectedMediaIds.clear();
    updateMediaDeleteButton();
    renderMediaPool();

    if (hit && hit.isSubtitle) {
      state.selectedSubtitleId = hit.subtitle.id;
      state.selectedOverlayId = null;
      state.selectedClipId = null;
      state.selectedClipIds.clear();
      renderTrackControls();
      renderStageOverlays();
      updateInspector();
      state.drag = {
        mode: hit.zone,
        subtitle: hit.subtitle,
        startClientX: e.clientX,
        origStart: hit.subtitle.start,
        origEnd: hit.subtitle.end,
        pushedHistory: false,
      };
      renderTimeline();
      return;
    }

    if (hit && hit.isOverlay) {
      state.selectedOverlayId = hit.overlay.id;
      state.selectedSubtitleId = null;
      state.selectedClipId = null;
      state.selectedClipIds.clear();
      renderTrackControls();
      renderStageOverlays();
      updateInspector();
      state.drag = {
        mode: hit.zone,
        overlay: hit.overlay,
        startClientX: e.clientX,
        startClientY: e.clientY,
        origStartTime: hit.overlay.startTime,
        origDuration: hit.overlay.duration,
        origLane: hit.overlay.lane ?? 0,
        pushedHistory: false,
      };
      renderTimeline();
      return;
    }

    state.selectedOverlayId = null;
    state.selectedSubtitleId = null;

    if (hit) {
      state.selectedClipId = hit.clip.id;
      if (e.ctrlKey || e.metaKey) {
        if (state.selectedClipIds.has(hit.clip.id)) state.selectedClipIds.delete(hit.clip.id);
        else state.selectedClipIds.add(hit.clip.id);
      } else if (!state.selectedClipIds.has(hit.clip.id)) {
        state.selectedClipIds.clear();
        state.selectedClipIds.add(hit.clip.id);
      }
      state.selectedTrackId = hit.track.id;

      // Capture all selected clips for smooth group drag
      const groupEntries = [];
      for (const tr of state.tracks) {
        for (const c of tr.clips) {
          if (state.selectedClipIds.has(c.id)) {
            groupEntries.push({
              clip: c,
              origTrackId: tr.id,
              origStartTime: c.startTime,
            });
          }
        }
      }

      renderTrackControls();
      renderStageOverlays();
      updateInspector();
      state.drag = {
        mode: hit.zone,
        clip: hit.clip,
        track: hit.track,
        origTrackIdx: state.tracks.indexOf(hit.track),
        groupEntries,
        startClientX: e.clientX,
        startClientY: e.clientY,
        origStartTime: hit.clip.startTime,
        origTrimStart: hit.clip.trimStart,
        origTrimEnd: hit.clip.trimEnd,
        pushedHistory: false,
      };
      renderTimeline();
    } else {
      state.selectedClipId = null;
      state.selectedClipIds.clear();
      renderTrackControls();
      renderStageOverlays();
      updateInspector();
      state.timelineMarquee = { x1: x, y1: y, x2: x, y2: y };
      state.drag = { mode: "marquee", startX: x, startY: y, moved: false };
      renderTimeline();
    }
  });

  timelineCanvas.addEventListener("mousemove", (e) => {
    if (state.drag) return;
    const { x, y } = getTimelineCoords(e);
    const hit = hitTestClip(x, y);
    timelineCanvas.style.cursor = !hit
      ? "default"
      : hit.zone.endsWith("move")
        ? "grab"
        : "ew-resize";
  });

  window.addEventListener("mousemove", (e) => {
    if (!state.drag || state.drag.mode === "media-drag") return;
    if (state.drag.mode === "scrub") {
      const rect = rulerCanvas.getBoundingClientRect();
      seekPlayhead(Math.max(0, (e.clientX - rect.left + scrollArea.scrollLeft) / state.pxPerSec));
      return;
    }

    if (state.drag.mode === "marquee") {
      const { x, y } = getTimelineCoords(e);
      if (Math.abs(x - state.drag.startX) > 4 || Math.abs(y - state.drag.startY) > 4) {
        state.drag.moved = true;
      }
      state.timelineMarquee = { x1: state.drag.startX, y1: state.drag.startY, x2: x, y2: y };
      const minX = Math.min(state.drag.startX, x);
      const maxX = Math.max(state.drag.startX, x);
      const minY = Math.min(state.drag.startY, y);
      const maxY = Math.max(state.drag.startY, y);
      state.selectedClipIds.clear();
      const rows = getTimelineRows();
      rows.forEach((row) => {
        if (row.kind !== "track") return;
        const yTop = row.rowIdx * TRACK_HEIGHT + 6;
        const yBot = (row.rowIdx + 1) * TRACK_HEIGHT - 6;
        if (yBot < minY || yTop > maxY) return;
        for (const c of row.track.clips) {
          const cx1 = c.startTime * state.pxPerSec;
          const cx2 = cx1 + Math.max(8, getClipTimelineDuration(c) * state.pxPerSec);
          if (!(cx2 < minX || cx1 > maxX)) {
            state.selectedClipIds.add(c.id);
          }
        }
      });
      state.selectedClipId = state.selectedClipIds.size === 1 ? [...state.selectedClipIds][0] : null;
      renderTimeline();
      return;
    }

    if (state.drag.mode.startsWith("sub-")) {
      if (!state.drag.pushedHistory && Math.abs(e.clientX - state.drag.startClientX) > 2) {
        pushHistory();
        state.drag.pushedHistory = true;
      }
      const dxSec = (e.clientX - state.drag.startClientX) / state.pxPerSec;
      const sub = state.drag.subtitle;
      const dur = state.drag.origEnd - state.drag.origStart;
      const ignore = new Set([sub.id]);

      if (state.drag.mode === "sub-move") {
        const snap = snapInterval(Math.max(0, state.drag.origStart + dxSec), dur, ignore);
        sub.start = round3(snap.start);
        sub.end = round3(snap.start + dur);
        state.snapGuideSec = snap.guideSec;
      } else if (state.drag.mode === "sub-trim-left") {
        const raw = Math.max(0, Math.min(state.drag.origEnd - 0.15, state.drag.origStart + dxSec));
        const snap = snapPoint(raw, ignore);
        sub.start = round3(Math.min(state.drag.origEnd - 0.15, snap.start));
        state.snapGuideSec = snap.guideSec;
      } else if (state.drag.mode === "sub-trim-right") {
        const raw = Math.max(sub.start + 0.15, state.drag.origEnd + dxSec);
        const snap = snapPoint(raw, ignore);
        sub.end = round3(Math.max(sub.start + 0.15, snap.start));
        state.snapGuideSec = snap.guideSec;
      }
      updateInspector();
      updateProjectSummary();
      renderTimeline();
      return;
    }

    if (state.drag.mode.startsWith("ov-")) {
      if (!state.drag.pushedHistory && (Math.abs(e.clientX - state.drag.startClientX) > 2 || Math.abs(e.clientY - (state.drag.startClientY ?? e.clientY)) > 2)) {
        pushHistory();
        state.drag.pushedHistory = true;
      }
      const dxSec = (e.clientX - state.drag.startClientX) / state.pxPerSec;
      const ov = state.drag.overlay;
      const ignore = new Set([ov.id]);

      if (state.drag.mode === "ov-move") {
        const snap = snapInterval(Math.max(0, state.drag.origStartTime + dxSec), ov.duration || 5, ignore);
        ov.startTime = round3(snap.start);
        state.snapGuideSec = snap.guideSec;

        // Smooth vertical drag between overlay lanes!
        const { y } = getTimelineCoords(e);
        const rows = getTimelineRows();
        const ovRows = rows.filter((r) => r.kind === "overlay" || r.kind === "new-overlay-slot");
        if (ovRows.length) {
          const firstOvRowIdx = ovRows[0].rowIdx;
          const hoverRowIdx = Math.floor(y / TRACK_HEIGHT);
          const targetSlot = ovRows.find((r) => r.rowIdx === hoverRowIdx);
          if (targetSlot) {
            if (targetSlot.kind === "overlay") {
              ov.lane = targetSlot.lane;
              state.dropPreview = null;
            } else {
              state.dropPreview = { rowIdx: targetSlot.rowIdx, lane: targetSlot.lane };
            }
          } else if (hoverRowIdx < firstOvRowIdx) {
            ov.lane = 0;
            state.dropPreview = null;
          } else {
            const lastSlot = ovRows[ovRows.length - 1];
            state.dropPreview = { rowIdx: lastSlot.rowIdx, lane: lastSlot.lane };
          }
        }
        renderTrackControls();
      } else if (state.drag.mode === "ov-trim-left") {
        const maxDelta = state.drag.origDuration - 0.2;
        const minDelta = -state.drag.origStartTime;
        const clamped = Math.max(minDelta, Math.min(maxDelta, dxSec));
        ov.startTime = round3(state.drag.origStartTime + clamped);
        ov.duration = round3(state.drag.origDuration - clamped);
      } else if (state.drag.mode === "ov-trim-right") {
        const rawEnd = Math.max(ov.startTime + 0.2, state.drag.origStartTime + state.drag.origDuration + dxSec);
        const snap = snapPoint(rawEnd, ignore);
        ov.duration = round3(Math.max(0.2, snap.start - ov.startTime));
        state.snapGuideSec = snap.guideSec;
      }
      updateInspector();
      updateProjectSummary();
      renderTimeline();
      return;
    }

    // Audio / Video clip interactions
    if (!state.drag.pushedHistory && (Math.abs(e.clientX - state.drag.startClientX) > 2 || Math.abs(e.clientY - (state.drag.startClientY ?? e.clientY)) > 2)) {
      pushHistory();
      state.drag.pushedHistory = true;
    }

    const dxSec = (e.clientX - state.drag.startClientX) / state.pxPerSec;
    const c = state.drag.clip;

    if (state.drag.mode === "move") {
      const clipDur = getClipTimelineDuration(c);
      const rawStart = Math.max(0, state.drag.origStartTime + dxSec);
      const movingIds = new Set(state.drag.groupEntries.map((g) => g.clip.id));
      const snap = snapInterval(rawStart, clipDur, movingIds);
      const appliedDelta = snap.start - state.drag.origStartTime;
      state.snapGuideSec = snap.guideSec;

      for (const g of state.drag.groupEntries) {
        g.clip.startTime = round3(Math.max(0, g.origStartTime + appliedDelta));
      }

      // Smooth vertical drag across tracks (when single clip or group moves row)
      const { y } = getTimelineCoords(e);
      const rows = getTimelineRows();
      const hoveredRowIdx = Math.max(0, Math.floor(y / TRACK_HEIGHT));
      const hoveredRow = rows[hoveredRowIdx];

      if (hoveredRow && hoveredRow.kind === "track") {
        state.dropPreview = null;
        if (hoveredRow.track.id !== state.drag.track.id) {
          const oldTrack = state.drag.track;
          const idxInOld = oldTrack.clips.indexOf(c);
          if (idxInOld !== -1 && state.drag.groupEntries.length === 1) {
            oldTrack.clips.splice(idxInOld, 1);
            hoveredRow.track.clips.push(c);
            state.drag.track = hoveredRow.track;
            state.selectedTrackId = hoveredRow.track.id;
            renderTrackControls();
          }
        }
      } else if (hoveredRow && hoveredRow.kind === "new-track-slot" && state.drag.groupEntries.length === 1) {
        state.dropPreview = { rowIdx: hoveredRow.rowIdx };
      } else {
        state.dropPreview = null;
      }
    } else if (state.drag.mode === "trim-left") {
      const spd = getClipSpeed(c);
      const maxDelta = (state.drag.origTrimEnd - state.drag.origTrimStart) / spd - 0.1;
      const minDelta = -Math.min(state.drag.origTrimStart / spd, state.drag.origStartTime);
      const clamped = Math.max(minDelta, Math.min(maxDelta, dxSec));
      const snap = snapPoint(state.drag.origStartTime + clamped, new Set([c.id]));
      const snappedDelta = Math.max(minDelta, Math.min(maxDelta, snap.start - state.drag.origStartTime));
      c.trimStart = round3(state.drag.origTrimStart + snappedDelta * spd);
      c.startTime = round3(state.drag.origStartTime + snappedDelta);
      state.snapGuideSec = snap.guideSec;
    } else if (state.drag.mode === "trim-right") {
      const spd = getClipSpeed(c);
      const origTimelineDur = (state.drag.origTrimEnd - state.drag.origTrimStart) / spd;
      const rawEnd = state.drag.origStartTime + origTimelineDur + dxSec;
      const snap = snapPoint(rawEnd, new Set([c.id]));
      const targetDur = snap.start - c.startTime;
      c.trimEnd = round3(Math.max(c.trimStart + 0.05 * spd, Math.min(c.duration, c.trimStart + targetDur * spd)));
      state.snapGuideSec = snap.guideSec;
    }
    updateInspector();
    updateProjectSummary();
    renderTimeline();
  });

  window.addEventListener("mouseup", () => {
    if (!state.drag || state.drag.mode === "media-drag") return;
    state.snapGuideSec = null;

    if (state.drag.mode === "marquee") {
      const wasMoved = state.drag.moved;
      const clickX = state.drag.startX;
      state.timelineMarquee = null;
      state.drag = null;
      if (!wasMoved) {
        seekPlayhead(Math.max(0, clickX / state.pxPerSec));
      } else {
        if (state.selectedClipIds.size > 0) {
          toast(`Đã bôi đen ${state.selectedClipIds.size} đoạn — kéo đi hoặc bấm Backspace để xóa.`);
        }
        updateInspector();
        renderTimeline();
      }
      return;
    }

    // Drop clip onto "+ Tạo hàng mới" slot if hovered there
    if (state.drag.mode === "move" && state.dropPreview && state.drag.groupEntries.length === 1) {
      const c = state.drag.clip;
      const oldTrack = state.drag.track;
      const idxInOld = oldTrack.clips.indexOf(c);
      if (idxInOld !== -1) {
        oldTrack.clips.splice(idxInOld, 1);
        const newTr = createEmptyTrack(c.name);
        newTr.clips.push(c);
        state.selectedTrackId = newTr.id;
      }
    }

    // Prune tracks left completely empty when user dragged their only clip into another track
    if (state.drag.mode === "move" && state.tracks.length > 1) {
      const origId = state.drag.groupEntries[0] && state.drag.groupEntries[0].origTrackId;
      if (origId && origId !== state.selectedTrackId) {
        state.tracks = state.tracks.filter((tr) => tr.clips.length > 0 || tr.id !== origId);
      }
    }

    // Drop overlay onto "+ Tạo tầng lớp phủ mới" slot if hovered there, then compact empty lanes
    if (state.drag.mode === "ov-move") {
      if (state.dropPreview && typeof state.dropPreview.lane === "number") {
        state.drag.overlay.lane = state.dropPreview.lane;
      }
      compactOverlayLanes();
    }

    if (state.drag.mode.startsWith("sub-")) {
      state.subtitles.sort((a, b) => a.start - b.start);
    }

    const changedClip = state.drag.mode !== "scrub" && state.drag.pushedHistory;
    state.dropPreview = null;
    state.drag = null;
    afterTimelineMutated();
    if (changedClip && state.isPlaying) restartPlaybackAt(state.playhead);
  });

  // Drop onto Timeline (from Media Pool with live row & snap preview OR from Windows Explorer)
  const tlDrop = $("timeline-dropzone");
  tlDrop.addEventListener("dragover", (e) => {
    e.preventDefault();
    tlDrop.classList.add("dragover");
    if (state.drag && state.drag.mode === "media-drag" && state.drag.mediaItem) {
      const item = state.drag.mediaItem;
      const { x, y } = getTimelineCoords(e);
      const rows = getTimelineRows();
      const rawRowIdx = Math.max(0, Math.floor(y / TRACK_HEIGHT));
      const trackRows = rows.filter((r) => r.kind === "track" || r.kind === "new-track-slot");
      let targetRow = rawRowIdx;
      if (trackRows.length) {
        const lastTrackSlot = trackRows[trackRows.length - 1];
        targetRow = Math.min(rawRowIdx, lastTrackSlot.rowIdx);
      } else {
        targetRow = 0;
      }
      const rawSec = Math.max(0, x / state.pxPerSec);
      const snap = snapInterval(rawSec, item.duration, null);
      state.snapGuideSec = snap.guideSec;
      state.dropPreview = {
        rowIdx: targetRow,
        startSec: round3(snap.start),
        duration: item.duration,
        label: item.name,
      };
      renderTimeline();
    }
  });
  tlDrop.addEventListener("dragleave", (e) => {
    if (!tlDrop.contains(e.relatedTarget)) {
      tlDrop.classList.remove("dragover");
      state.dropPreview = null;
      state.snapGuideSec = null;
      renderTimeline();
    }
  });
  tlDrop.addEventListener("drop", (e) => {
    e.preventDefault();
    tlDrop.classList.remove("dragover");
    const mediaId = e.dataTransfer.getData("application/x-editkhmer-media");
    const preview = state.dropPreview;
    state.dropPreview = null;
    state.snapGuideSec = null;

    if (mediaId) {
      if (state.drag && state.drag.mode === "media-drag") state.drag = null;
      const item = state.mediaPool.find((m) => m.id === mediaId);
      if (item) {
        const { x, y } = getTimelineCoords(e);
        const rowIdx = preview ? preview.rowIdx : Math.max(0, Math.floor(y / TRACK_HEIGHT));
        const sec = preview ? preview.startSec : Math.max(0, x / state.pxPerSec);
        if (item.isVideo && !state.activeVideoPath) setStageVideoSource(item.path);
        const isExistingTrack = rowIdx >= 0 && rowIdx < state.tracks.length;
        addMediaItemToTimeline(item, {
          targetRowIdx: isExistingTrack ? rowIdx : null,
          forceNewTrack: !isExistingTrack,
          startAt: sec,
        });
      }
      return;
    }

    const { x, y } = getTimelineCoords(e);
    const rowIdx = Math.max(0, Math.floor(y / TRACK_HEIGHT));
    const sec = Math.max(0, round3(x / state.pxPerSec));
    captureDropEvent(e, "timeline", {
      rowIdx: rowIdx < state.tracks.length ? rowIdx : null,
      sec,
    });
  });

  // ---------------- Right Inspector ----------------
  function updateInspector() {
    updateClipboardButtons();
    refreshOcrVideoSelector();
    const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
    const sub = ov ? null : state.subtitles.find((s) => s.id === state.selectedSubtitleId);
    const found = ov || sub ? null : findClipById(state.selectedClipId);

    $("sticker-inspector").classList.toggle("hidden", !ov);
    $("subtitle-inspector").classList.toggle("hidden", !sub);
    $("inspector-body").classList.toggle("hidden", !found);
    $("inspector-empty").classList.toggle("hidden", Boolean(ov || sub || found));
    syncStageSubtitles();

    if (ov) {
      $("inspector-header-title").textContent = "Chi tiết Nhãn dán / Lớp phủ";
      $("st-insp-name").textContent = ov.name;
      $("st-insp-size").value = String(Math.round(ov.widthPct));
      $("st-insp-size-val").textContent = `${Math.round(ov.widthPct)}%`;
      $("st-insp-height").value = String(Math.round(ov.heightPct));
      $("st-insp-height-val").textContent = `${Math.round(ov.heightPct)}%`;
      $("st-insp-opacity-label").textContent = ov.type === "blur" || ov.type === "mosaic" ? "Độ mờ (Strength)" : "Độ rõ (Opacity)";
      $("st-insp-opacity").value = String(Math.round(ov.opacity * 100));
      $("st-insp-opacity-val").textContent = `${Math.round(ov.opacity * 100)}%`;
      $("st-insp-start").value = (ov.startTime || 0).toFixed(2);
      $("st-insp-duration").value = (ov.duration || 10).toFixed(2);
      return;
    }

    if (sub) {
      $("inspector-header-title").textContent = "Chi tiết Phụ đề (SRT)";
      const idx = state.subtitles.findIndex((s) => s.id === sub.id);
      $("sub-insp-badge").textContent = `Phụ đề #${idx + 1}`;
      if (document.activeElement !== $("sub-insp-text")) {
        $("sub-insp-text").value = sub.text;
      }
      if (document.activeElement !== $("sub-insp-start")) {
        $("sub-insp-start").value = sub.start.toFixed(2);
      }
      if (document.activeElement !== $("sub-insp-duration")) {
        $("sub-insp-duration").value = Math.max(0.15, sub.end - sub.start).toFixed(2);
      }
      syncSubtitleStyleInspector();
      return;
    }

    $("inspector-header-title").textContent = "Chi tiết âm thanh";
    if (!found) return;

    const c = found.clip;
    const spd = getClipSpeed(c);
    const tlDur = getClipTimelineDuration(c);
    const srcDur = Math.max(0.05, c.trimEnd - c.trimStart);
    $("insp-name").textContent = c.name;
    $("insp-volume").value = String(Math.round(c.volume * 100));
    $("insp-vol-val").textContent = `${Math.round(c.volume * 100)}%`;
    $("insp-speed").value = String(Math.min(4, Math.max(0.25, spd)));
    $("insp-speed-val").textContent = `${spd.toFixed(2)}x`;
    if (document.activeElement !== $("insp-speed-num")) {
      $("insp-speed-num").value = spd.toFixed(2);
    }
    document.querySelectorAll("#insp-speed-presets .insp-speed-btn").forEach((btn) => {
      const v = Number(btn.dataset.speed);
      btn.classList.toggle("active", Math.abs(v - spd) < 0.01);
    });
    $("insp-fade-in").value = String(c.fadeIn);
    $("insp-fi-val").textContent = `${c.fadeIn.toFixed(1)}s`;
    $("insp-fade-out").value = String(c.fadeOut);
    $("insp-fo-val").textContent = `${c.fadeOut.toFixed(1)}s`;
    $("insp-start").value = c.startTime.toFixed(2);
    $("insp-duration").textContent =
      Math.abs(spd - 1.0) > 0.005
        ? `Độ dài: ${formatTime(tlDur, true)} (gốc ${formatTime(srcDur, true)})`
        : `Độ dài: ${formatTime(tlDur, true)}`;
  }

  function applySelectedClipSpeed(rawSpeed, recordHistory = false) {
    const f = findClipById(state.selectedClipId);
    if (!f) return;
    const next = Math.max(0.25, Math.min(4.0, Math.round((Number(rawSpeed) || 1) * 100) / 100));
    if (recordHistory) pushHistory();
    f.clip.speed = next;
    const entry = state.audioPool.get(f.clip.id);
    if (entry && entry.audio) {
      try {
        entry.audio.playbackRate = next;
      } catch (_) {}
    }
    updateInspector();
    updateProjectSummary();
    syncStageVideo(state.isPlaying);
    renderTimeline();
    scheduleSaveWorkspace();
  }

  $("insp-speed").addEventListener("mousedown", () => pushHistory());
  $("insp-speed").addEventListener("input", (e) => applySelectedClipSpeed(e.target.value, false));
  $("insp-speed-num").addEventListener("change", (e) => applySelectedClipSpeed(e.target.value, true));
  document.querySelectorAll("#insp-speed-presets .insp-speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => applySelectedClipSpeed(btn.dataset.speed, true));
  });

  $("insp-volume").addEventListener("mousedown", () => pushHistory());
  $("insp-volume").addEventListener("input", (e) => {
    const f = findClipById(state.selectedClipId);
    if (!f) return;
    f.clip.volume = Number(e.target.value) / 100;
    $("insp-vol-val").textContent = `${Math.round(f.clip.volume * 100)}%`;
    renderTimeline();
    syncAudioVolumes();
    scheduleSaveWorkspace();
  });

  $("insp-fade-in").addEventListener("mousedown", () => pushHistory());
  $("insp-fade-in").addEventListener("input", (e) => {
    const f = findClipById(state.selectedClipId);
    if (!f) return;
    f.clip.fadeIn = Number(e.target.value);
    $("insp-fi-val").textContent = `${f.clip.fadeIn.toFixed(1)}s`;
    scheduleSaveWorkspace();
  });

  $("insp-fade-out").addEventListener("mousedown", () => pushHistory());
  $("insp-fade-out").addEventListener("input", (e) => {
    const f = findClipById(state.selectedClipId);
    if (!f) return;
    f.clip.fadeOut = Number(e.target.value);
    $("insp-fo-val").textContent = `${f.clip.fadeOut.toFixed(1)}s`;
    scheduleSaveWorkspace();
  });

  $("insp-start").addEventListener("change", (e) => {
    const f = findClipById(state.selectedClipId);
    if (!f) return;
    pushHistory();
    f.clip.startTime = Math.max(0, Number(e.target.value) || 0);
    afterTimelineMutated();
  });

  $("btn-insp-separate").addEventListener("click", () => {
    const f = findClipById(state.selectedClipId);
    if (f) {
      triggerSeparateTarget(resolveTimelineTarget({ videoOnly: false, preferPath: f.clip.path, exactClip: f.clip }));
    }
  });

  // Subtitle Inspector handlers
  $("sub-insp-text").addEventListener("input", (e) => {
    const sub = state.subtitles.find((s) => s.id === state.selectedSubtitleId);
    if (!sub) return;
    sub.text = e.target.value;
    syncStageSubtitles();
    renderTimeline();
    scheduleSaveWorkspace();
  });
  $("sub-insp-start").addEventListener("change", (e) => {
    const sub = state.subtitles.find((s) => s.id === state.selectedSubtitleId);
    if (!sub) return;
    pushHistory();
    const dur = Math.max(0.15, sub.end - sub.start);
    sub.start = round3(Math.max(0, Number(e.target.value) || 0));
    sub.end = round3(sub.start + dur);
    state.subtitles.sort((a, b) => a.start - b.start);
    afterTimelineMutated();
  });
  $("sub-insp-duration").addEventListener("change", (e) => {
    const sub = state.subtitles.find((s) => s.id === state.selectedSubtitleId);
    if (!sub) return;
    pushHistory();
    const dur = Math.max(0.15, Number(e.target.value) || 0.15);
    sub.end = round3(sub.start + dur);
    afterTimelineMutated();
  });
  $("btn-sub-split").addEventListener("click", splitClipAtPlayhead);
  $("btn-sub-delete").addEventListener("click", deleteSelectedClip);
  $("btn-sub-save-srt").addEventListener("click", saveTimelineSubtitlesAsSrt);
  $("btn-sub-to-tts").addEventListener("click", () => sendSubtitlesToEdgeTts(state.subtitles));

  function hexToRgbaStr(hex, opacity) {
    const clean = String(hex || "#000000").replace("#", "");
    const full = clean.length === 3 ? clean.split("").map((c) => c + c).join("") : clean.padEnd(6, "0");
    const r = parseInt(full.slice(0, 2), 16) || 0;
    const g = parseInt(full.slice(2, 4), 16) || 0;
    const b = parseInt(full.slice(4, 6), 16) || 0;
    return `rgba(${r}, ${g}, ${b}, ${Math.max(0, Math.min(1, Number(opacity) || 0))})`;
  }

  function renderSubtitlePresets() {
    const grid = $("sub-presets-grid");
    if (!grid) return;
    grid.innerHTML = "";
    for (const p of SUBTITLE_PRESETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `sub-preset-chip ${state.subtitleStyle.presetId === p.id ? "active" : ""}`;
      btn.dataset.presetId = p.id;
      btn.textContent = p.label;
      btn.style.color = p.textColor;
      if (p.bgEnabled) {
        btn.style.background = hexToRgbaStr(p.bgColor, p.bgOpacity);
        btn.style.borderRadius = p.bgShape === "pill" ? "99px" : "5px";
        btn.style.textShadow = "none";
      } else {
        btn.style.background = "#141821";
        btn.style.textShadow = `0 0 3px ${p.outlineColor}, 1px 1px 0 ${p.outlineColor}, -1px -1px 0 ${p.outlineColor}`;
      }
      btn.addEventListener("click", () => {
        pushHistory();
        state.subtitleStyle = {
          ...state.subtitleStyle,
          presetId: p.id,
          textColor: p.textColor,
          outlineColor: p.outlineColor,
          outlineWidth: p.outlineWidth,
          shadow: p.shadow,
          bgEnabled: p.bgEnabled,
          bgColor: p.bgColor || state.subtitleStyle.bgColor,
          bgOpacity: p.bgOpacity ?? state.subtitleStyle.bgOpacity,
          bgShape: p.bgShape || state.subtitleStyle.bgShape,
          bold: p.bold,
          italic: p.italic,
        };
        syncSubtitleStyleInspector();
        syncStageSubtitles();
        scheduleSaveWorkspace();
      });
      grid.appendChild(btn);
    }
  }

  function syncSubtitleStyleInspector() {
    const st = state.subtitleStyle;
    if ($("sub-style-font")) $("sub-style-font").value = st.fontFamily;
    if ($("sub-style-size")) $("sub-style-size").value = String(st.fontSize);
    if ($("sub-style-size-val")) $("sub-style-size-val").textContent = `${st.fontSize}px`;
    if ($("sub-style-bold")) $("sub-style-bold").classList.toggle("active", Boolean(st.bold));
    if ($("sub-style-italic")) $("sub-style-italic").classList.toggle("active", Boolean(st.italic));
    if ($("sub-style-underline")) $("sub-style-underline").classList.toggle("active", Boolean(st.underline));
    if ($("sub-style-color")) $("sub-style-color").value = st.textColor;
    if ($("sub-style-outline-color")) $("sub-style-outline-color").value = st.outlineColor;
    if ($("sub-style-outline-w")) $("sub-style-outline-w").value = String(st.outlineWidth);
    if ($("sub-style-outline-val")) $("sub-style-outline-val").textContent = `${st.outlineWidth}px`;
    if ($("sub-style-shadow")) $("sub-style-shadow").value = String(st.shadow);
    if ($("sub-style-shadow-val")) $("sub-style-shadow-val").textContent = String(st.shadow);
    if ($("sub-style-bg-enabled")) $("sub-style-bg-enabled").checked = Boolean(st.bgEnabled);
    if ($("sub-bubble-controls")) $("sub-bubble-controls").classList.toggle("hidden", !st.bgEnabled);
    if ($("sub-style-bg-shape")) $("sub-style-bg-shape").value = st.bgShape || "pill";
    if ($("sub-style-bg-color")) $("sub-style-bg-color").value = st.bgColor || "#000000";
    if ($("sub-style-bg-opacity")) $("sub-style-bg-opacity").value = String(Math.round((st.bgOpacity ?? 0.8) * 100));
    if ($("sub-style-bg-opacity-val")) $("sub-style-bg-opacity-val").textContent = `${Math.round((st.bgOpacity ?? 0.8) * 100)}%`;
    const hasW = st.boxWidthPct != null && Number(st.boxWidthPct) > 0;
    const hasH = st.boxHeightPct != null && Number(st.boxHeightPct) > 0;
    if ($("sub-style-box-w")) $("sub-style-box-w").value = String(hasW ? Math.round(st.boxWidthPct) : 80);
    if ($("sub-style-box-w-val")) $("sub-style-box-w-val").textContent = hasW ? `${Math.round(st.boxWidthPct)}%` : "Tự động";
    const sizeText = hasW || hasH ? ` • Khung: ${hasW ? Math.round(st.boxWidthPct) + "%" : "Auto"} × ${hasH ? Math.round(st.boxHeightPct) + "%" : "Auto"}` : "";
    if ($("sub-pos-hint")) $("sub-pos-hint").textContent = `Vị trí: ${Math.round(st.posX)}% × ${Math.round(st.posY)}%${sizeText}`;
    document.querySelectorAll(".sub-preset-chip").forEach((el) => {
      el.classList.toggle("active", el.dataset.presetId === st.presetId);
    });
  }

  function applySubtitleStyleChange(patch, recordUndo = true) {
    if (recordUndo) pushHistory();
    state.subtitleStyle = { ...state.subtitleStyle, presetId: "custom", ...patch };
    syncSubtitleStyleInspector();
    syncStageSubtitles();
    scheduleSaveWorkspace();
  }

  if ($("sub-style-font")) {
    $("sub-style-font").addEventListener("change", (e) => applySubtitleStyleChange({ fontFamily: e.target.value }));
    $("sub-style-size").addEventListener("mousedown", () => pushHistory());
    $("sub-style-size").addEventListener("input", (e) => applySubtitleStyleChange({ fontSize: Number(e.target.value) }, false));
    $("sub-style-bold").addEventListener("click", () => applySubtitleStyleChange({ bold: !state.subtitleStyle.bold }));
    $("sub-style-italic").addEventListener("click", () => applySubtitleStyleChange({ italic: !state.subtitleStyle.italic }));
    $("sub-style-underline").addEventListener("click", () => applySubtitleStyleChange({ underline: !state.subtitleStyle.underline }));
    $("sub-style-color").addEventListener("input", (e) => applySubtitleStyleChange({ textColor: e.target.value }, false));
    $("sub-style-outline-color").addEventListener("input", (e) => applySubtitleStyleChange({ outlineColor: e.target.value }, false));
    $("sub-style-outline-w").addEventListener("mousedown", () => pushHistory());
    $("sub-style-outline-w").addEventListener("input", (e) => applySubtitleStyleChange({ outlineWidth: Number(e.target.value) }, false));
    $("sub-style-shadow").addEventListener("mousedown", () => pushHistory());
    $("sub-style-shadow").addEventListener("input", (e) => applySubtitleStyleChange({ shadow: Number(e.target.value) }, false));
    $("sub-style-bg-enabled").addEventListener("change", (e) => applySubtitleStyleChange({ bgEnabled: e.target.checked }));
    $("sub-style-bg-shape").addEventListener("change", (e) => applySubtitleStyleChange({ bgShape: e.target.value }));
    $("sub-style-bg-color").addEventListener("input", (e) => applySubtitleStyleChange({ bgColor: e.target.value }, false));
    $("sub-style-bg-opacity").addEventListener("mousedown", () => pushHistory());
    $("sub-style-bg-opacity").addEventListener("input", (e) => applySubtitleStyleChange({ bgOpacity: Number(e.target.value) / 100 }, false));
    $("btn-sub-pos-top").addEventListener("click", () => applySubtitleStyleChange({ posX: 50, posY: 12 }));
    $("btn-sub-pos-mid").addEventListener("click", () => applySubtitleStyleChange({ posX: 50, posY: 50 }));
    $("btn-sub-pos-bot").addEventListener("click", () => applySubtitleStyleChange({ posX: 50, posY: 88 }));
    if ($("sub-style-box-w")) {
      $("sub-style-box-w").addEventListener("mousedown", () => pushHistory());
      $("sub-style-box-w").addEventListener("input", (e) => applySubtitleStyleChange({ boxWidthPct: Number(e.target.value) }, false));
    }
    if ($("btn-sub-flatten-line")) {
      $("btn-sub-flatten-line").addEventListener("click", () => {
        pushHistory();
        const sub = state.subtitles.find((s) => s.id === state.selectedSubtitleId)
          || state.subtitles.find((s) => state.playhead >= s.start && state.playhead <= s.end);
        if (sub && sub.text && sub.text.includes("\n")) {
          sub.text = sub.text.replace(/\s*\r?\n\s*/g, " ").trim();
          if ($("sub-insp-text")) $("sub-insp-text").value = sub.text;
          renderTimeline();
        }
        applySubtitleStyleChange({ boxWidthPct: 96, boxHeightPct: null }, false);
        toast("Đã duỗi khung phụ đề 96% để hiển thị 1 dòng");
      });
    }
    if ($("btn-sub-box-reset")) {
      $("btn-sub-box-reset").addEventListener("click", () => {
        applySubtitleStyleChange({ boxWidthPct: null, boxHeightPct: null, posX: 50, posY: 88 });
      });
    }
  }

  // ---------------- Synced Multitrack Preview Player (Fade In/Out + Safe Metadata Seek) ----------------
  let previewAudioCtx = null;

  function ensureAudioContext() {
    if (!previewAudioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) previewAudioCtx = new AC();
    }
    if (previewAudioCtx && previewAudioCtx.state === "suspended") {
      previewAudioCtx.resume().catch(() => {});
    }
    return previewAudioCtx;
  }

  function computeClipGainWithFade(track, clip, playheadSec) {
    if (!isTrackAudible(track)) return 0;
    let g = track.volume * clip.volume;
    const clipDur = getClipTimelineDuration(clip);
    const localT = playheadSec - clip.startTime;
    if (clip.fadeIn > 0.01) {
      const fi = Math.min(clip.fadeIn, clipDur / 2);
      if (localT < fi) g *= Math.max(0, localT / fi);
    }
    if (clip.fadeOut > 0.01) {
      const fo = Math.min(clip.fadeOut, clipDur / 2);
      const rem = clipDur - localT;
      if (rem < fo) g *= Math.max(0, rem / fo);
    }
    return Math.max(0, Math.min(2.0, g));
  }

  function applyEntryGain(entry, gainVal) {
    const clamped = entry.seeking ? 0 : Math.max(0, Math.min(2.0, gainVal));
    if (entry.gainNode) {
      entry.gainNode.gain.value = clamped;
      entry.audio.volume = 1.0;
    } else {
      entry.audio.volume = Math.min(1.0, clamped);
    }
  }

  function isTrackAudible(track) {
    const anySolo = state.tracks.some((t) => t.solo);
    return anySolo ? track.solo && !track.muted : !track.muted;
  }

  function syncAudioVolumes() {
    for (const tr of state.tracks) {
      for (const clip of tr.clips) {
        const entry = state.audioPool.get(clip.id);
        if (entry) {
          applyEntryGain(entry, computeClipGainWithFade(tr, clip, state.playhead));
        }
      }
    }
  }

  function releaseAudioEntry(entry) {
    entry.audio.pause();
    entry.audio.src = "";
    try {
      if (entry.sourceNode) entry.sourceNode.disconnect();
      if (entry.gainNode) entry.gainNode.disconnect();
    } catch (_) {}
  }

  function stopPlayback() {
    state.isPlaying = false;
    $("btn-play").textContent = "▶";
    const vidEl = $("stage-video");
    if (vidEl) vidEl.pause();
    for (const entry of state.audioPool.values()) {
      releaseAudioEntry(entry);
    }
    state.audioPool.clear();
    drawStageBars(0);
  }

  function seekPlayhead(sec) {
    state.playhead = Math.max(0, sec);
    if (state.isPlaying) restartPlaybackAt(state.playhead);
    else renderTimeline();
  }

  function restartPlaybackAt(sec) {
    stopPlayback();
    state.playhead = sec;
    startPlayback();
  }

  function startPlayback() {
    if (!state.tracks.length && !state.subtitles.length && !state.stageOverlays.length) return;
    ensureAudioContext();
    state.isPlaying = true;
    $("btn-play").textContent = "⏸";
    state.playStartWall = performance.now();
    state.playStartHead = state.playhead;
    tickPlayback();
  }

  function drawStageBars(energy) {
    const canvas = $("stage-meter-canvas");
    const w = (canvas.width = canvas.clientWidth || 320);
    const h = (canvas.height = canvas.clientHeight || 140);
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    if (energy <= 0.01) return;

    const bars = 36;
    const bw = w / bars;
    ctx.fillStyle = "#00d2d3";
    const t = performance.now() / 120;
    for (let i = 0; i < bars; i++) {
      const wave = 0.35 + 0.65 * Math.abs(Math.sin(t + i * 0.45));
      const bh = Math.max(4, wave * energy * h * 0.72);
      ctx.fillRect(i * bw + 2, h - bh, Math.max(2, bw - 4), bh);
    }
  }

  function tickPlayback() {
    if (!state.isPlaying) return;
    state.playhead = state.playStartHead + (performance.now() - state.playStartWall) / 1000;

    let anyActiveOrFuture = false;
    let peakEnergy = 0;

    for (const tr of state.tracks) {
      const audible = isTrackAudible(tr);
      for (const clip of tr.clips) {
        const clipStart = clip.startTime;
        const clipSpeed = getClipSpeed(clip);
        const clipEnd = clip.startTime + getClipTimelineDuration(clip);
        if (clipEnd > state.playhead) anyActiveOrFuture = true;

        const inside = state.playhead >= clipStart && state.playhead < clipEnd;
        let entry = state.audioPool.get(clip.id);

        if (inside) {
          const desired = clip.trimStart + (state.playhead - clipStart) * clipSpeed;
          if (audible && clip.peaks && clip.peaks.length && clip.duration > 0) {
            const pIdx = Math.min(clip.peaks.length - 1, Math.floor((desired / clip.duration) * clip.peaks.length));
            peakEnergy = Math.max(peakEnergy, clip.peaks[pIdx] * tr.volume * clip.volume);
          }

          if (!entry) {
            const audio = new Audio(`/api/audio/stream?path=${encodeURIComponent(clip.path)}`);
            audio.preload = "auto";
            audio.crossOrigin = "anonymous";
            audio.preservesPitch = true;
            audio.webkitPreservesPitch = true;
            audio.playbackRate = clipSpeed;
            let sourceNode = null;
            let gainNode = null;
            const ctx = ensureAudioContext();
            if (ctx) {
              try {
                sourceNode = ctx.createMediaElementSource(audio);
                gainNode = ctx.createGain();
                sourceNode.connect(gainNode);
                gainNode.connect(ctx.destination);
              } catch (_) {}
            }
            entry = { audio, sourceNode, gainNode, seeking: desired > 0.05 };
            applyEntryGain(entry, 0);

            const seekAndPlay = () => {
              const liveSpd = getClipSpeed(clip);
              const liveDesired = clip.trimStart + (state.playhead - clipStart) * liveSpd;
              try {
                audio.playbackRate = liveSpd;
              } catch (_) {}
              if (liveDesired > 0.05 && Math.abs((audio.currentTime || 0) - liveDesired) > 0.08) {
                try {
                  audio.currentTime = liveDesired;
                } catch (_) {}
              } else {
                entry.seeking = false;
              }
              audio.play().catch(() => {});
            };
            audio.addEventListener("seeked", () => {
              entry.seeking = false;
              applyEntryGain(entry, computeClipGainWithFade(tr, clip, state.playhead));
            });
            audio.addEventListener("loadedmetadata", seekAndPlay, { once: true });
            if (audio.readyState >= 1) seekAndPlay();
            else audio.load();

            state.audioPool.set(clip.id, entry);
          } else {
            if (Math.abs((entry.audio.playbackRate || 1) - clipSpeed) > 0.005) {
              try {
                entry.audio.playbackRate = clipSpeed;
              } catch (_) {}
            }
            applyEntryGain(entry, computeClipGainWithFade(tr, clip, state.playhead));
            const driftTol = Math.max(0.35, 0.25 * clipSpeed);
            if (!entry.seeking && Math.abs(entry.audio.currentTime - desired) > driftTol && entry.audio.readyState >= 2) {
              entry.audio.currentTime = desired;
            }
          }
        } else if (entry) {
          releaseAudioEntry(entry);
          state.audioPool.delete(clip.id);
        }
      }
    }

    for (const ov of state.stageOverlays) {
      if ((ov.startTime || 0) + (ov.duration || 0) > state.playhead) anyActiveOrFuture = true;
    }
    for (const sub of state.subtitles) {
      if (sub.end > state.playhead) anyActiveOrFuture = true;
    }

    drawStageBars(Math.min(1, peakEnergy));
    syncStageVideo(true);
    renderTimeline();
    if (!anyActiveOrFuture) {
      stopPlayback();
      return;
    }
    requestAnimationFrame(tickPlayback);
  }

  $("btn-play").addEventListener("click", () => (state.isPlaying ? stopPlayback() : startPlayback()));
  $("btn-back-5").addEventListener("click", () => seekPlayhead(state.playhead - 5));
  $("btn-fwd-5").addEventListener("click", () => seekPlayhead(state.playhead + 5));

  // ---------------- CapCut Keyboard Shortcuts ----------------
  window.addEventListener("keydown", (e) => {
    if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
    const key = e.key.toLowerCase();

    if ((e.ctrlKey || e.metaKey) && key === "z" && !e.shiftKey) {
      e.preventDefault();
      undo();
    } else if ((e.ctrlKey || e.metaKey) && (key === "y" || (key === "z" && e.shiftKey))) {
      e.preventDefault();
      redo();
    } else if ((e.ctrlKey || e.metaKey) && (key === "=" || key === "+" || e.code === "NumpadAdd")) {
      e.preventDefault();
      setZoom(state.pxPerSec * 1.35);
    } else if ((e.ctrlKey || e.metaKey) && (key === "-" || key === "_" || e.code === "NumpadSubtract")) {
      e.preventDefault();
      setZoom(state.pxPerSec / 1.35);
    } else if ((e.ctrlKey || e.metaKey) && key === "b") {
      e.preventDefault();
      splitClipAtPlayhead();
    } else if ((e.ctrlKey || e.metaKey) && key === "d") {
      e.preventDefault();
      duplicateSelectedClip();
    } else if ((e.ctrlKey || e.metaKey) && key === "c") {
      const selText = window.getSelection && window.getSelection().toString();
      if (!selText) {
        e.preventDefault();
        copySelection();
      }
    } else if ((e.ctrlKey || e.metaKey) && key === "v") {
      if (state.clipboard) {
        e.preventDefault();
        pasteClipboard();
      }
    } else if (e.shiftKey && key === "z") {
      e.preventDefault();
      zoomToFit();
    } else if (e.code === "Space") {
      e.preventDefault();
      state.isPlaying ? stopPlayback() : startPlayback();
    } else if (key === "i" || key === "q") {
      e.preventDefault();
      trimLeftToPlayhead();
    } else if (key === "o" || key === "w") {
      e.preventDefault();
      trimRightToPlayhead();
    } else if (key === "s" && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      splitClipAtPlayhead();
    } else if (key === "n") {
      state.snapEnabled = !state.snapEnabled;
      $("btn-snap").classList.toggle("active", state.snapEnabled);
    } else if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault();
      if (state.selectedMediaIds.size > 0) {
        deleteSelectedMediaItems();
      } else if (state.selectedOverlayId) {
        removeSelectedOverlay();
      } else {
        deleteSelectedClip();
      }
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      seekPlayhead(state.playhead - 5);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      seekPlayhead(state.playhead + 5);
    } else if (e.key === "Home") {
      stopPlayback();
      seekPlayhead(0);
    } else if (key === "f" && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      toggleStageFullscreen();
    } else if (e.key === "Escape" && $("stage-panel").classList.contains("stage-expanded")) {
      e.preventDefault();
      toggleStageFullscreen(false);
    }
  });

  // ---------------- 4-Mode CapCut Export Modal ----------------
  function openExportModal() {
    if (!state.tracks.length && !state.stageOverlays.length) {
      return toast("Chưa có âm thanh hoặc lớp phủ nào trên Timeline để xuất.", "error");
    }
    const savedDir = localStorage.getItem("vf_export_dir") || "";
    $("export-dir").value = savedDir;

    const vidSel = $("export-video-source");
    vidSel.innerHTML = "";
    const videos = state.mediaPool.filter((m) => m.isVideo);
    const list = videos.length ? videos : state.mediaPool;
    for (const m of list) {
      const opt = document.createElement("option");
      opt.value = m.path;
      opt.textContent = m.name;
      vidSel.appendChild(opt);
    }
    if (state.activeVideoPath && list.some((m) => m.path === state.activeVideoPath)) {
      vidSel.value = state.activeVideoPath;
    }

    $("export-burn-sub").checked = state.subtitles.length > 0 && state.showSubtitles;
    $("export-modal-title").textContent = "Xuất âm thanh / Video";
    $("export-config-view").classList.remove("hidden");
    $("export-progress-view").classList.add("hidden");
    $("export-modal").classList.remove("hidden");
  }

  $("btn-pick-export-dir").addEventListener("click", async () => {
    if (hasPyWebView()) {
      const dir = await window.pywebview.api.pick_folder();
      if (dir) {
        $("export-dir").value = dir;
        localStorage.setItem("vf_export_dir", dir);
      }
    } else {
      toast("Trên bản App Windows (.exe), bấm nút này sẽ mở hộp thoại chọn thư mục Windows.");
    }
  });

  document.querySelectorAll('input[name="export-mode"]').forEach((r) => {
    r.addEventListener("change", () => {
      const isVid = r.value === "video_mp4" && r.checked;
      $("export-video-source-wrap").classList.toggle("hidden", !isVid);
      $("export-audio-format-wrap").classList.toggle("hidden", isVid);
    });
  });

  $("btn-open-export").addEventListener("click", openExportModal);
  $("btn-close-export-x").addEventListener("click", () => $("export-modal").classList.add("hidden"));
  $("btn-cancel-export-cfg").addEventListener("click", () => $("export-modal").classList.add("hidden"));
  $("btn-close-export-done").addEventListener("click", () => $("export-modal").classList.add("hidden"));

  $("btn-cancel-export-run").addEventListener("click", async () => {
    if (!state.exportTaskId) return;
    await api(`/api/export/${state.exportTaskId}/cancel`, { method: "POST" });
  });

  function collectClipsFromTrack(tr) {
    return tr.clips.map((c) => ({
      path: c.path,
      startTime: c.startTime,
      trimStart: c.trimStart,
      trimEnd: c.trimEnd,
      speed: getClipSpeed(c),
      volume: round3(tr.volume * c.volume),
      fadeIn: c.fadeIn,
      fadeOut: c.fadeOut,
    }));
  }

  $("btn-confirm-export").addEventListener("click", async () => {
    const mode = document.querySelector('input[name="export-mode"]:checked').value;
    const fmt = $("export-format").value;
    const fileName = ($("export-filename").value || "EditKhmer_Export").trim();
    const chosenDir = ($("export-dir").value || "").trim() || null;
    if (chosenDir) localStorage.setItem("vf_export_dir", chosenDir);

    const payload = {
      export_mode: mode,
      output_format: fmt,
      file_name: fileName,
      output_dir: chosenDir,
      clips: [],
      video_clips: null,
      tracks: null,
      output_path: null,
      video_source_path: null,
      video_resolution: $("export-video-res").value,
      video_fps: $("export-video-fps").value,
      video_aspect: state.aspectRatio,
      crop_x: state.cropX,
      crop_y: state.cropY,
      burn_subtitles: mode === "video_mp4" && $("export-burn-sub").checked,
      subtitles: mode === "video_mp4" && $("export-burn-sub").checked ? state.subtitles : null,
      subtitle_style: mode === "video_mp4" && $("export-burn-sub").checked ? state.subtitleStyle : null,
      overlays: mode === "video_mp4" ? state.stageOverlays.map((o) => ({
        type: o.type || "image",
        path: o.path || null,
        xPct: o.xPct,
        yPct: o.yPct,
        widthPct: o.widthPct,
        heightPct: o.heightPct,
        opacity: o.opacity,
        startTime: round3(o.startTime || 0),
        endTime: round3((o.startTime || 0) + (o.duration || 10)),
      })) : null,
    };

    if (mode === "mix") {
      for (const tr of state.tracks) {
        if (!isTrackAudible(tr)) continue;
        payload.clips.push(...collectClipsFromTrack(tr));
      }
      if (!payload.clips.length) return toast("Tất cả các luồng đang bị Mute hoặc chưa có clip!", "error");
    } else if (mode === "selected_track") {
      const selTrack = state.tracks.find((t) => t.id === state.selectedTrackId) || state.tracks[0];
      if (!selTrack || !selTrack.clips.length) return toast("Luồng đang chọn không có clip nào.", "error");
      payload.clips = collectClipsFromTrack(selTrack);
    } else if (mode === "separate_tracks") {
      payload.tracks = state.tracks
        .filter((tr) => isTrackAudible(tr) && tr.clips.length > 0)
        .map((tr) => ({ name: tr.name, clips: collectClipsFromTrack(tr) }));
      if (!payload.tracks.length) return toast("Không có luồng nào đang bật để xuất riêng.", "error");
    } else if (mode === "video_mp4") {
      for (const tr of state.tracks) {
        if (!isTrackAudible(tr)) continue;
        payload.clips.push(...collectClipsFromTrack(tr));
      }
      payload.video_source_path = $("export-video-source").value;
      if (!payload.video_source_path) return toast("Chưa có file Video gốc trong Khay Media.", "error");

      // Collect video clips on timeline so Video MP4 honors cuts/splits/trims!
      const vidClips = [];
      for (const tr of state.tracks) {
        for (const c of tr.clips) {
          if (isVideoPath(c.path)) {
            vidClips.push({
              path: c.path,
              startTime: c.startTime,
              trimStart: c.trimStart,
              trimEnd: c.trimEnd,
              speed: getClipSpeed(c),
            });
          }
        }
      }
      if (vidClips.length) payload.video_clips = vidClips;
    }

    if (hasPyWebView() && !chosenDir) {
      if (mode === "separate_tracks") {
        const dir = await window.pywebview.api.pick_folder();
        if (!dir) return;
        payload.output_path = dir;
      } else if (mode === "video_mp4") {
        const file = await window.pywebview.api.pick_save_file(`${fileName}.mp4`, "mp4");
        if (!file) return;
        payload.output_path = file;
      } else {
        const file = await window.pywebview.api.pick_save_file(`${fileName}.${fmt}`, fmt);
        if (!file) return;
        payload.output_path = file;
      }
    }

    $("export-config-view").classList.add("hidden");
    $("export-progress-view").classList.remove("hidden");
    $("export-modal-title").textContent = mode === "video_mp4" ? "Đang xuất Video MP4..." : "Đang xuất âm thanh...";
    $("export-message").textContent = "Đang xử lý bằng FFmpeg...";
    $("export-pct").textContent = "0%";
    $("export-bar-fill").style.width = "0%";
    $("export-path-preview").classList.add("hidden");
    $("btn-cancel-export-run").classList.remove("hidden");
    $("btn-open-export-folder").classList.add("hidden");
    $("btn-close-export-done").classList.add("hidden");

    try {
      const data = await api("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.exportTaskId = data.task.id;
      pollExport();
    } catch (err) {
      $("export-modal-title").textContent = "Lỗi xuất file";
      $("export-message").textContent = err.message;
      $("btn-cancel-export-run").classList.add("hidden");
      $("btn-close-export-done").classList.remove("hidden");
    }
  });

  async function pollExport() {
    if (!state.exportTaskId) return;
    try {
      const { task } = await api(`/api/export/${state.exportTaskId}`);
      $("export-message").textContent = task.message;
      $("export-pct").textContent = `${Math.round(task.progress)}%`;
      $("export-bar-fill").style.width = `${task.progress}%`;

      if (task.status === "running") {
        setTimeout(pollExport, 500);
      } else if (task.status === "completed") {
        state.lastExportPath = task.output_path;
        $("btn-cancel-export-run").classList.add("hidden");
        $("export-modal-title").textContent = "Xuất thành công!";
        $("export-path-preview").textContent = task.output_path;
        $("export-path-preview").classList.remove("hidden");
        $("btn-open-export-folder").classList.remove("hidden");
        $("btn-close-export-done").classList.remove("hidden");
      } else {
        $("btn-cancel-export-run").classList.add("hidden");
        $("export-modal-title").textContent = "Lỗi xuất file";
        $("export-message").textContent = task.error || task.message;
        $("btn-close-export-done").classList.remove("hidden");
      }
    } catch (err) {
      $("btn-cancel-export-run").classList.add("hidden");
      $("export-message").textContent = err.message;
      $("btn-close-export-done").classList.remove("hidden");
    }
  }

  $("btn-open-export-folder").addEventListener("click", async () => {
    if (!state.lastExportPath) return;
    await api("/api/system/open-folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: state.lastExportPath }),
    });
  });

  // ---------------- Edge-TTS (.SRT & .TXT) ----------------
  const ttsState = {
    selectedFilePath: null,
    selectedFileName: null,
    jobs: [],
    importedIds: new Set(),
  };

  $("btn-pick-tts-file").addEventListener("click", async (e) => {
    if (hasPyWebView() && window.pywebview.api.pick_text_files) {
      e.preventDefault();
      const picked = await window.pywebview.api.pick_text_files();
      if (picked && picked.length) {
        ttsState.selectedFilePath = picked[0];
        ttsState.selectedFileName = picked[0].split(/[/\\]/).pop();
        $("tts-file-label").textContent = ttsState.selectedFileName;
        $("tts-text-input").value = "";
        toast(`Đã chọn tệp: ${ttsState.selectedFileName}`);
      }
    }
  });

  async function loadTextFileFromBrowser(file) {
    const text = await file.text();
    ttsState.selectedFilePath = null;
    ttsState.selectedFileName = file.name;
    $("tts-file-label").textContent = file.name;
    $("tts-text-input").value = text;
    toast(`Đã nạp ${file.name} (${text.length.toLocaleString()} ký tự)`);
  }

  $("input-tts-file").addEventListener("change", async (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) await loadTextFileFromBrowser(f);
    e.target.value = "";
  });

  const ttsTextArea = $("tts-text-input");
  ttsTextArea.addEventListener("dragover", (e) => e.preventDefault());
  ttsTextArea.addEventListener("drop", async (e) => {
    e.preventDefault();
    captureDropEvent(e, "tts");
  });

  function formatSigned(val, unit) {
    const n = Number(val) || 0;
    return `${n >= 0 ? "+" : ""}${n}${unit}`;
  }

  $("tts-rate").addEventListener("input", (e) => {
    $("tts-rate-val").textContent = formatSigned(e.target.value, "%");
  });

  $("tts-pitch").addEventListener("input", (e) => {
    $("tts-pitch-val").textContent = formatSigned(e.target.value, "Hz");
  });

  $("btn-start-tts").addEventListener("click", async () => {
    const rawText = $("tts-text-input").value.trim();
    if (!ttsState.selectedFilePath && !rawText) {
      return toast("Hãy chọn file .SRT / .TXT hoặc dán văn bản vào ô trước.", "error");
    }

    $("btn-start-tts").disabled = true;
    try {
      await api("/api/tts/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_name: ttsState.selectedFileName || "van_ban.txt",
          file_path: rawText ? null : ttsState.selectedFilePath,
          content: rawText || null,
          mode: "auto",
          voice: $("tts-voice").value,
          rate: formatSigned($("tts-rate").value, "%"),
          pitch: formatSigned($("tts-pitch").value, "Hz"),
          auto_fit: $("tts-autofit").checked,
          output_format: "mp3",
        }),
      });
      toast("Đã bắt đầu tạo giọng đọc Edge-TTS!", "success");
      await refreshTtsJobs();
    } catch (err) {
      toast(`Lỗi Edge-TTS: ${err.message}`, "error");
    } finally {
      $("btn-start-tts").disabled = false;
    }
  });

  async function refreshTtsJobs() {
    try {
      const data = await api("/api/tts/jobs");
      ttsState.jobs = data.jobs || [];
      renderTtsJobs();

      for (const job of ttsState.jobs) {
        if (job.status === "completed" && job.output_file && !ttsState.importedIds.has(job.id)) {
          ttsState.importedIds.add(job.id);
          importFilesToMediaPool([job.output_file], "TTS", false);
        }
      }
    } catch (_) {}
  }

  function renderTtsJobs() {
    const activeCount = ttsState.jobs.filter((j) => ["running", "merging", "queued"].includes(j.status)).length;
    const badge = $("tts-badge");
    badge.textContent = String(activeCount);
    badge.classList.toggle("hidden", activeCount === 0);

    const container = $("tts-jobs-list");
    if (!ttsState.jobs.length) {
      container.innerHTML = `<div class="empty-jobs">Hỗ trợ file <b>.SRT</b> (khớp chuẩn mốc giờ từng câu) và file <b>.TXT</b> (đọc liền mạch). Chạy xong tự động thêm vào Khay Media.</div>`;
      return;
    }

    container.innerHTML = "";
    for (const job of ttsState.jobs) {
      const card = document.createElement("div");
      card.className = "job-card";
      const eta = job.status === "running" && job.eta_seconds ? ` • ${formatEta(job.eta_seconds)}` : "";
      const stText =
        job.status === "completed"
          ? "Xong"
          : job.status === "running"
            ? `${Math.round(job.progress || 0)}%`
            : job.status === "paused"
              ? "Tạm dừng"
              : job.status;
      card.innerHTML = `
        <div class="job-top">
          <div class="job-name" title="${escapeHtml(job.source_name)}">[${job.mode.toUpperCase()}] ${escapeHtml(job.source_name)}</div>
          <span class="job-badge ${job.status}">${stText}</span>
        </div>
        <div class="job-meta">${job.completed_items.length}/${job.total_items} câu${eta} • ${escapeHtml(job.message || "")}</div>
        <div class="progress-bar"><div class="progress-fill" style="width:${Math.min(100, job.progress || 0)}%"></div></div>
        <div class="job-actions"></div>
      `;

      const actions = card.querySelector(".job-actions");
      if (job.status === "running") {
        actions.appendChild(mkBtn("⏸ Tạm dừng", "btn-soft btn-xs", async () => {
          await api(`/api/tts/jobs/${job.id}/pause`, { method: "POST" });
          refreshTtsJobs();
        }));
      }
      if (job.status === "paused" || job.status === "failed") {
        actions.appendChild(mkBtn("▶ Chạy tiếp", "btn-cyan btn-xs", async () => {
          await api(`/api/tts/jobs/${job.id}/resume`, { method: "POST" });
          refreshTtsJobs();
        }));
      }
      if (job.status === "completed" && job.output_file) {
        actions.appendChild(mkBtn("＋ Xuống Timeline", "btn-cyan btn-xs", async () => {
          await importFilesToMediaPool([job.output_file], "TTS", true);
          zoomToFit();
        }));
        actions.appendChild(mkBtn("📂 Thư mục", "btn-soft btn-xs", async () => {
          await api("/api/system/open-folder", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ path: job.output_file }),
          });
        }));
      }
      actions.appendChild(mkBtn("🗑", "btn-soft btn-xs", async () => {
        await api(`/api/tts/jobs/${job.id}`, { method: "DELETE" });
        refreshTtsJobs();
      }));

      container.appendChild(card);
    }
  }

  // ---------------- Video Stage & Subtitle Screen Sync ----------------
  function setStageVideoSource(videoPath) {
    const vidEl = $("stage-video");
    state.activeVideoPath = videoPath || null;
    if (!videoPath) {
      vidEl.pause();
      vidEl.removeAttribute("src");
      vidEl.load();
      vidEl.classList.add("hidden");
      $("stage-time-big").classList.remove("hidden");
      $("stage-track-info").classList.remove("hidden");
      applyStageCropFrame();
      return;
    }
    const streamUrl = `/api/audio/stream?path=${encodeURIComponent(videoPath)}`;
    if (vidEl.dataset.srcPath !== videoPath) {
      vidEl.dataset.srcPath = videoPath;
      vidEl.src = streamUrl;
    }
    vidEl.classList.remove("hidden");
    $("stage-time-big").classList.add("hidden");
    $("stage-track-info").classList.add("hidden");
    applyStageCropFrame();
    syncStageVideo(state.isPlaying);
  }

  function hasAnyVideoClipsOnTimeline() {
    return state.tracks.some((tr) => tr.clips.some((c) => isVideoPath(c.path)));
  }

  function findActiveVideoClipAt(sec) {
    for (const tr of state.tracks) {
      for (const c of tr.clips) {
        if (!isVideoPath(c.path)) continue;
        const spd = getClipSpeed(c);
        const end = c.startTime + getClipTimelineDuration(c);
        if (sec >= c.startTime && sec < end) {
          return { clip: c, videoTime: c.trimStart + (sec - c.startTime) * spd, speed: spd };
        }
      }
    }
    return null;
  }

  function syncStageVideo(isPlayingNow) {
    const vidEl = $("stage-video");
    if (!state.activeVideoPath || vidEl.classList.contains("hidden")) return;

    const hasTimelineVid = hasAnyVideoClipsOnTimeline();
    const hit = findActiveVideoClipAt(state.playhead);

    if (hasTimelineVid && !hit) {
      // Gap between cut video segments -> display black stage accurately
      vidEl.style.visibility = "hidden";
      if (!vidEl.paused) vidEl.pause();
      return;
    }
    vidEl.style.visibility = "visible";

    const desiredTime = hit ? hit.videoTime : state.playhead;
    const desiredSpeed = hit ? hit.speed : 1.0;
    if (hit && vidEl.dataset.srcPath !== hit.clip.path) {
      setStageVideoSource(hit.clip.path);
    }

    if (Math.abs((vidEl.playbackRate || 1) - desiredSpeed) > 0.005) {
      try {
        vidEl.playbackRate = desiredSpeed;
      } catch (_) {}
    }

    if (vidEl.readyState >= 1) {
      const drift = Math.abs((vidEl.currentTime || 0) - desiredTime);
      const driftTol = isPlayingNow ? Math.max(0.35, 0.25 * desiredSpeed) : 0.04;
      if (drift > driftTol) {
        try {
          vidEl.currentTime = Math.max(0, desiredTime);
        } catch (_) {}
      }
    }

    if (isPlayingNow) {
      if (vidEl.paused) vidEl.play().catch(() => {});
    } else {
      if (!vidEl.paused) vidEl.pause();
    }
  }

  function buildSubtitleOutlineShadow(ow, outlineCol, sh) {
    const shadows = [];
    if (ow > 0) {
      const r = Math.min(4, Math.max(1, ow * 0.65));
      for (let ang = 0; ang < 8; ang++) {
        const rad = (ang * Math.PI) / 4;
        shadows.push(`${(Math.cos(rad) * r).toFixed(1)}px ${(Math.sin(rad) * r).toFixed(1)}px 0 ${outlineCol}`);
      }
      if (ow > 3) {
        shadows.push(`0 0 ${Math.round(ow * 0.8)}px ${outlineCol}`);
      }
    }
    if (sh > 0) {
      shadows.push(`${sh}px ${sh * 1.4}px ${Math.max(2, sh * 2)}px rgba(0,0,0,0.85)`);
    }
    return shadows.length ? shadows.join(", ") : "none";
  }

  function syncStageSubtitles() {
    const layer = $("stage-subtitle-layer");
    const txtEl = $("stage-subtitle-text");
    if (!layer || !txtEl) return;
    if (!state.showSubtitles || !state.subtitles.length) {
      layer.classList.add("hidden");
      return;
    }
    const t = state.playhead;
    const active = state.subtitles.filter((s) => t >= s.start && t <= s.end);
    if (!active.length) {
      layer.classList.add("hidden");
      return;
    }

    const st = state.subtitleStyle || DEFAULT_SUBTITLE_STYLE;
    const cropBox = $("stage-crop-frame") ? $("stage-crop-frame").getBoundingClientRect() : null;
    const stageH = cropBox && cropBox.height > 40 ? cropBox.height : 360;
    const scaledPx = Math.max(11, Math.round(st.fontSize * (stageH / 720)));
    const hasCustomW = st.boxWidthPct != null && Number(st.boxWidthPct) > 0;
    const hasCustomH = st.boxHeightPct != null && Number(st.boxHeightPct) > 0;

    layer.style.left = `${st.posX}%`;
    layer.style.top = `${st.posY}%`;
    layer.style.width = hasCustomW ? `${st.boxWidthPct}%` : "max-content";
    layer.style.maxWidth = hasCustomW ? "98%" : "94%";
    layer.style.height = hasCustomH ? `${st.boxHeightPct}%` : "auto";
    layer.classList.toggle("selected", Boolean(state.selectedSubtitleId));

    txtEl.style.width = hasCustomW ? "100%" : "auto";
    txtEl.style.height = hasCustomH ? "100%" : "auto";
    txtEl.style.display = hasCustomH ? "flex" : "inline-block";
    txtEl.style.alignItems = "center";
    txtEl.style.justifyContent = "center";
    txtEl.style.fontFamily = `"${st.fontFamily}", Arial, sans-serif`;
    txtEl.style.fontSize = `${scaledPx}px`;
    txtEl.style.fontWeight = st.bold ? "700" : "400";
    txtEl.style.fontStyle = st.italic ? "italic" : "normal";
    txtEl.style.textDecoration = st.underline ? "underline" : "none";
    txtEl.style.color = st.textColor;

    if (st.bgEnabled) {
      txtEl.style.background = hexToRgbaStr(st.bgColor, st.bgOpacity);
      txtEl.style.borderRadius = st.bgShape === "pill" ? (hasCustomH ? "16px" : "999px") : "6px";
      txtEl.style.padding = st.bgShape === "pill" ? "0.24em 0.72em" : "0.2em 0.55em";
      txtEl.style.textShadow = st.shadow > 0 ? `${st.shadow}px ${st.shadow}px 3px rgba(0,0,0,0.55)` : "none";
    } else {
      txtEl.style.background = "transparent";
      txtEl.style.borderRadius = "4px";
      txtEl.style.padding = "2px 6px";
      txtEl.style.textShadow = buildSubtitleOutlineShadow(st.outlineWidth, st.outlineColor, st.shadow);
    }

    txtEl.textContent = active.map((s) => s.text).join("\n");
    layer.classList.remove("hidden");
  }

  // Drag & resize subtitle box directly on Stage Preview (position, width/wrap, height, corner scale)
  (function initSubtitleStageDrag() {
    const layer = $("stage-subtitle-layer");
    if (!layer) return;
    layer.addEventListener("dblclick", (e) => {
      if (e.target.closest(".ov-handle")) return;
      e.preventDefault();
      e.stopPropagation();
      applySubtitleStyleChange({ posX: 50, posY: 88, boxWidthPct: null, boxHeightPct: null });
      toast("Đã đưa khung phụ đề về mặc định (giữa dưới)");
    });
    layer.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      e.stopPropagation();

      const t = state.playhead;
      const activeCue = state.subtitles.find((s) => t >= s.start && t <= s.end) || state.subtitles[0];
      if (activeCue && state.selectedSubtitleId !== activeCue.id) {
        state.selectedSubtitleId = activeCue.id;
        state.selectedOverlayId = null;
        state.selectedClipId = null;
        state.selectedClipIds.clear();
        renderTrackControls();
        renderStageOverlays();
        updateInspector();
        renderTimeline();
      }

      const cropRect = $("stage-crop-frame").getBoundingClientRect();
      const layerRect = layer.getBoundingClientRect();
      const handle = e.target.closest(".ov-handle");
      const dir = handle ? handle.dataset.dir : null;

      const startX = e.clientX;
      const startY = e.clientY;
      const origX = state.subtitleStyle.posX;
      const origY = state.subtitleStyle.posY;
      const origW = (layerRect.width / Math.max(1, cropRect.width)) * 100;
      const origH = (layerRect.height / Math.max(1, cropRect.height)) * 100;
      const origFontSize = state.subtitleStyle.fontSize || 24;
      const hadCustomW = state.subtitleStyle.boxWidthPct != null && Number(state.subtitleStyle.boxWidthPct) > 0;
      let pushed = false;
      layer.classList.add("dragging");

      function onMove(ev) {
        if (!pushed && (Math.abs(ev.clientX - startX) > 2 || Math.abs(ev.clientY - startY) > 2)) {
          pushHistory();
          pushed = true;
        }
        const dxPx = ev.clientX - startX;
        const dyPx = ev.clientY - startY;
        const dxPct = (dxPx / Math.max(1, cropRect.width)) * 100;
        const dyPct = (dyPx / Math.max(1, cropRect.height)) * 100;

        if (!dir) {
          // Move subtitle position
          state.subtitleStyle = {
            ...state.subtitleStyle,
            posX: round3(Math.max(6, Math.min(94, origX + dxPct))),
            posY: round3(Math.max(5, Math.min(95, origY + dyPct))),
          };
        } else if (dir === "l" || dir === "r") {
          // Symmetric width resize around posX so text wraps or flattens to 1 line
          const deltaW = dir === "r" ? dxPct * 2 : -dxPct * 2;
          const nextW = round3(Math.max(16, Math.min(98, origW + deltaW)));
          state.subtitleStyle = {
            ...state.subtitleStyle,
            presetId: "custom",
            boxWidthPct: nextW,
          };
        } else if (dir === "t" || dir === "b") {
          // Symmetric height resize around posY
          const deltaH = dir === "b" ? dyPct * 2 : -dyPct * 2;
          const nextH = round3(Math.max(4, Math.min(85, origH + deltaH)));
          state.subtitleStyle = {
            ...state.subtitleStyle,
            presetId: "custom",
            boxHeightPct: nextH,
          };
        } else {
          // Corner resize (tl, tr, bl, br): scale fontSize + boxWidthPct proportionally like CapCut
          const signX = dir.includes("r") ? 1 : -1;
          const signY = dir.includes("b") ? 1 : -1;
          const halfW = Math.max(24, layerRect.width / 2);
          const halfH = Math.max(14, layerRect.height / 2);
          const ratioX = (halfW + signX * dxPx) / halfW;
          const ratioY = (halfH + signY * dyPx) / halfH;
          const scale = Math.max(0.45, Math.min(3.5, Math.abs(dxPx) >= Math.abs(dyPx) ? ratioX : ratioY));
          const nextFont = Math.max(12, Math.min(72, Math.round(origFontSize * scale)));
          const nextPatch = { fontSize: nextFont };
          if (hadCustomW) {
            nextPatch.boxWidthPct = round3(Math.max(16, Math.min(98, origW * scale)));
          }
          state.subtitleStyle = {
            ...state.subtitleStyle,
            presetId: "custom",
            ...nextPatch,
          };
        }

        syncStageSubtitles();
        syncSubtitleStyleInspector();
      }
      function onUp() {
        layer.classList.remove("dragging");
        window.removeEventListener("mousemove", onMove);
        window.removeEventListener("mouseup", onUp);
        if (pushed) scheduleSaveWorkspace();
      }
      window.addEventListener("mousemove", onMove);
      window.addEventListener("mouseup", onUp);
    });
  })();

  $("btn-toggle-sub-preview").addEventListener("click", () => {
    state.showSubtitles = !state.showSubtitles;
    $("btn-toggle-sub-preview").classList.toggle("active", state.showSubtitles);
    syncStageSubtitles();
    renderTrackControls();
    scheduleSaveWorkspace();
  });

  // ---------------- Nhãn dán / Logo & Overlay (Multi-Lane + Undo) ----------------
  async function importStickerPaths(paths) {
    for (const p of paths) {
      if (state.stickerPool.some((s) => s.path === p)) continue;
      const name = p.split(/[/\\]/).pop() || "logo.png";
      state.stickerPool.unshift({
        id: uid(),
        name,
        path: p,
        url: `/api/audio/stream?path=${encodeURIComponent(p)}`,
      });
    }
    renderStickerPool();
    scheduleSaveWorkspace();
  }

  function renderStickerPool() {
    const n = state.stickerPool.length;
    $("sticker-count").textContent = `${n} logo`;
    $("sticker-empty").classList.toggle("hidden", n > 0);
    $("sticker-grid").classList.toggle("hidden", n === 0);

    const grid = $("sticker-grid");
    grid.innerHTML = "";
    for (const st of state.stickerPool) {
      const card = document.createElement("div");
      card.className = "media-card";
      card.title = `${st.name}\nBấm nút ＋ để đặt lên Video`;
      card.innerHTML = `
        <div class="media-thumb">
          <img class="sticker-img" src="${st.url}" alt="${escapeHtml(st.name)}" />
          <button class="media-add-btn" title="Đặt logo lên Video">＋</button>
        </div>
        <div class="media-name">${escapeHtml(st.name)}</div>
      `;
      card.querySelector(".media-add-btn").addEventListener("click", (e) => {
        e.stopPropagation();
        addStickerToStage(st);
      });
      grid.appendChild(card);
    }
  }

  function addStickerToStage(sticker) {
    pushHistory();
    const startTime = round3(Math.max(0, state.playhead));
    const duration = 5;
    const ov = {
      id: uid(),
      type: "image",
      name: sticker.name,
      path: sticker.path,
      url: sticker.url,
      xPct: 74,
      yPct: 5,
      widthPct: 18,
      heightPct: 16,
      opacity: 1.0,
      startTime,
      duration,
      lane: 0,
    };
    state.stageOverlays.push(ov);
    state.selectedOverlayId = ov.id;
    state.selectedSubtitleId = null;
    state.selectedClipId = null;
    state.selectedClipIds.clear();
    renderStageOverlays();
    afterTimelineMutated();

    const probe = new Image();
    probe.onload = () => {
      const box = $("stage-crop-frame").getBoundingClientRect();
      if (probe.naturalWidth > 0 && box.width > 0 && box.height > 0) {
        const wPx = (ov.widthPct / 100) * box.width;
        const hPx = wPx * (probe.naturalHeight / probe.naturalWidth);
        ov.heightPct = Math.max(3, Math.min(80, round3((hPx / box.height) * 100)));
        renderStageOverlays();
        updateInspector();
      }
    };
    probe.src = sticker.url;

    toast(`Đã đặt "${sticker.name}" (5s tại ${formatTime(startTime)}) — kéo thanh tím lên/xuống hoặc trái/phải tùy ý.`);
  }

  function addBuiltinOverlay(ovType) {
    const meta = {
      blur: { name: "Làm mờ (Blur)", xPct: 20, yPct: 76, widthPct: 60, heightPct: 14, opacity: 0.85 },
      mosaic: { name: "Che ô (Mosaic)", xPct: 25, yPct: 74, widthPct: 50, heightPct: 14, opacity: 0.85 },
      solid_black: { name: "Thanh che đen", xPct: 10, yPct: 80, widthPct: 80, heightPct: 12, opacity: 0.95 },
      solid_white: { name: "Thanh che trắng", xPct: 10, yPct: 80, widthPct: 80, heightPct: 12, opacity: 0.95 },
    }[ovType];
    if (!meta) return;

    pushHistory();
    const startTime = round3(Math.max(0, state.playhead));
    const ov = {
      id: uid(),
      type: ovType,
      name: meta.name,
      path: null,
      url: null,
      xPct: meta.xPct,
      yPct: meta.yPct,
      widthPct: meta.widthPct,
      heightPct: meta.heightPct,
      opacity: meta.opacity,
      startTime,
      duration: 5,
      lane: 0,
    };
    state.stageOverlays.push(ov);
    state.selectedOverlayId = ov.id;
    state.selectedSubtitleId = null;
    state.selectedClipId = null;
    state.selectedClipIds.clear();
    renderStageOverlays();
    afterTimelineMutated();
    toast(`Đã thêm "${meta.name}" — kéo trên Timeline để đổi vị trí & tầng.`);
  }

  document.querySelectorAll(".preset-chip[data-ovtype]").forEach((btn) => {
    btn.addEventListener("click", () => addBuiltinOverlay(btn.dataset.ovtype));
  });

  function removeSelectedOverlay() {
    if (!state.selectedOverlayId) return;
    pushHistory();
    state.stageOverlays = state.stageOverlays.filter((o) => o.id !== state.selectedOverlayId);
    state.selectedOverlayId = null;
    compactOverlayLanes();
    renderStageOverlays();
    afterTimelineMutated();
  }

  function syncStageOverlayVisibility() {
    const layer = $("stage-overlay-layer");
    if (!layer) return;
    const t = state.playhead;
    const nodes = layer.querySelectorAll(".stage-sticker-item");
    for (const node of nodes) {
      const ov = state.stageOverlays.find((o) => o.id === node.dataset.ovId);
      if (!ov) continue;
      const st = ov.startTime || 0;
      const en = st + (ov.duration || 10);
      node.style.display = t >= st && t <= en ? "" : "none";
    }
  }

  function renderStageOverlays() {
    const badge = $("stickers-badge");
    badge.textContent = String(state.stageOverlays.length);
    badge.classList.toggle("hidden", state.stageOverlays.length === 0);

    const layer = $("stage-overlay-layer");
    layer.innerHTML = "";
    const handleDirs = ["tl", "tr", "bl", "br", "t", "b", "l", "r"];

    for (const ov of state.stageOverlays) {
      const ovType = ov.type || "image";
      const el = document.createElement("div");
      el.className = `stage-sticker-item ov-${ovType} ${ov.id === state.selectedOverlayId ? "selected" : ""}`;
      el.dataset.ovId = ov.id;
      el.style.left = `${ov.xPct}%`;
      el.style.top = `${ov.yPct}%`;
      el.style.width = `${ov.widthPct}%`;
      el.style.height = `${ov.heightPct}%`;

      if (ovType === "blur") {
        el.style.backdropFilter = `blur(${Math.round(4 + ov.opacity * 20)}px)`;
        el.style.webkitBackdropFilter = `blur(${Math.round(4 + ov.opacity * 20)}px)`;
        el.style.opacity = "1";
      } else if (ovType === "mosaic") {
        el.style.backdropFilter = `blur(${Math.round(2 + ov.opacity * 10)}px) contrast(1.15)`;
        el.style.webkitBackdropFilter = `blur(${Math.round(2 + ov.opacity * 10)}px) contrast(1.15)`;
        el.style.opacity = "1";
      } else {
        el.style.opacity = String(ov.opacity);
      }

      if (ovType === "image" && ov.url) {
        const img = document.createElement("img");
        img.src = ov.url;
        img.alt = ov.name;
        el.appendChild(img);
      }

      for (const dir of handleDirs) {
        const h = document.createElement("div");
        h.className = `ov-handle ${dir}`;
        h.dataset.dir = dir;
        h.addEventListener("mousedown", (e) => {
          e.preventDefault();
          e.stopPropagation();
          pushHistory();
          const box = $("stage-crop-frame").getBoundingClientRect();
          const startX = e.clientX;
          const startY = e.clientY;
          const orig = { x: ov.xPct, y: ov.yPct, w: ov.widthPct, h: ov.heightPct };

          function onMove(ev) {
            const dx = ((ev.clientX - startX) / Math.max(1, box.width)) * 100;
            const dy = ((ev.clientY - startY) / Math.max(1, box.height)) * 100;

            let nx = orig.x;
            let ny = orig.y;
            let nw = orig.w;
            let nh = orig.h;

            if (dir.includes("r")) nw = Math.max(3, Math.min(100 - orig.x, orig.w + dx));
            if (dir.includes("l")) {
              const clampedDx = Math.max(-orig.x, Math.min(orig.w - 3, dx));
              nx = orig.x + clampedDx;
              nw = orig.w - clampedDx;
            }
            if (dir.includes("b")) nh = Math.max(3, Math.min(100 - orig.y, orig.h + dy));
            if (dir.includes("t")) {
              const clampedDy = Math.max(-orig.y, Math.min(orig.h - 3, dy));
              ny = orig.y + clampedDy;
              nh = orig.h - clampedDy;
            }

            ov.xPct = round3(nx);
            ov.yPct = round3(ny);
            ov.widthPct = round3(nw);
            ov.heightPct = round3(nh);

            el.style.left = `${ov.xPct}%`;
            el.style.top = `${ov.yPct}%`;
            el.style.width = `${ov.widthPct}%`;
            el.style.height = `${ov.heightPct}%`;
            updateInspector();
          }
          function onUp() {
            window.removeEventListener("mousemove", onMove);
            window.removeEventListener("mouseup", onUp);
            scheduleSaveWorkspace();
          }
          window.addEventListener("mousemove", onMove);
          window.addEventListener("mouseup", onUp);
        });
        el.appendChild(h);
      }

      el.addEventListener("mousedown", (e) => {
        if (e.target.classList.contains("ov-handle")) return;
        e.preventDefault();
        e.stopPropagation();
        state.selectedOverlayId = ov.id;
        state.selectedSubtitleId = null;
        state.selectedClipId = null;
        state.selectedClipIds.clear();
        state.selectedMediaIds.clear();
        updateInspector();

        layer.querySelectorAll(".stage-sticker-item").forEach((node) => {
          node.classList.toggle("selected", node.dataset.ovId === ov.id);
        });

        const box = $("stage-crop-frame").getBoundingClientRect();
        const maxXPct = Math.max(0, 100 - ov.widthPct);
        const maxYPct = Math.max(0, 100 - ov.heightPct);
        const startX = e.clientX;
        const startY = e.clientY;
        const origX = ov.xPct;
        const origY = ov.yPct;
        let pushed = false;

        function onMove(ev) {
          if (!pushed && (Math.abs(ev.clientX - startX) > 2 || Math.abs(ev.clientY - startY) > 2)) {
            pushHistory();
            pushed = true;
          }
          const dxPct = ((ev.clientX - startX) / Math.max(1, box.width)) * 100;
          const dyPct = ((ev.clientY - startY) / Math.max(1, box.height)) * 100;
          ov.xPct = Math.max(0, Math.min(maxXPct, round3(origX + dxPct)));
          ov.yPct = Math.max(0, Math.min(maxYPct, round3(origY + dyPct)));
          el.style.left = `${ov.xPct}%`;
          el.style.top = `${ov.yPct}%`;
        }
        function onUp() {
          window.removeEventListener("mousemove", onMove);
          window.removeEventListener("mouseup", onUp);
          scheduleSaveWorkspace();
        }
        window.addEventListener("mousemove", onMove);
        window.addEventListener("mouseup", onUp);
      });

      layer.appendChild(el);
    }
    syncStageOverlayVisibility();
  }

  async function pickStickerFiles() {
    if (hasPyWebView() && window.pywebview.api.pick_image_files) {
      const picked = await window.pywebview.api.pick_image_files();
      if (picked && picked.length) await importStickerPaths(picked);
    } else {
      $("input-import-sticker").click();
    }
  }

  $("btn-import-sticker").addEventListener("click", pickStickerFiles);
  $("sticker-empty").addEventListener("click", pickStickerFiles);
  $("input-import-sticker").addEventListener("change", async (e) => {
    const paths = await resolveInputFiles(e.target.files);
    await importStickerPaths(paths);
    e.target.value = "";
  });

  const stickerDrop = $("sticker-dropzone");
  stickerDrop.addEventListener("dragover", (e) => {
    e.preventDefault();
    stickerDrop.classList.add("dragover");
  });
  stickerDrop.addEventListener("dragleave", () => stickerDrop.classList.remove("dragover"));
  stickerDrop.addEventListener("drop", (e) => {
    e.preventDefault();
    stickerDrop.classList.remove("dragover");
    captureDropEvent(e, "sticker");
  });

  $("st-insp-size").addEventListener("mousedown", () => pushHistory());
  $("st-insp-size").addEventListener("input", (e) => {
    const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
    if (!ov) return;
    ov.widthPct = Math.min(100 - ov.xPct, Number(e.target.value));
    $("st-insp-size-val").textContent = `${Math.round(ov.widthPct)}%`;
    renderStageOverlays();
    scheduleSaveWorkspace();
  });
  $("st-insp-height").addEventListener("mousedown", () => pushHistory());
  $("st-insp-height").addEventListener("input", (e) => {
    const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
    if (!ov) return;
    ov.heightPct = Math.min(100 - ov.yPct, Number(e.target.value));
    $("st-insp-height-val").textContent = `${Math.round(ov.heightPct)}%`;
    renderStageOverlays();
    scheduleSaveWorkspace();
  });
  $("st-insp-opacity").addEventListener("mousedown", () => pushHistory());
  $("st-insp-opacity").addEventListener("input", (e) => {
    const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
    if (!ov) return;
    ov.opacity = Number(e.target.value) / 100;
    $("st-insp-opacity-val").textContent = `${Math.round(ov.opacity * 100)}%`;
    renderStageOverlays();
    scheduleSaveWorkspace();
  });
  $("btn-st-tl").addEventListener("click", () => {
    const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
    if (ov) { pushHistory(); ov.xPct = 3; ov.yPct = 4; renderStageOverlays(); scheduleSaveWorkspace(); }
  });
  $("btn-st-tr").addEventListener("click", () => {
    const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
    if (ov) { pushHistory(); ov.xPct = Math.max(0, 97 - ov.widthPct); ov.yPct = 4; renderStageOverlays(); scheduleSaveWorkspace(); }
  });
  $("btn-st-bl").addEventListener("click", () => {
    const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
    if (ov) { pushHistory(); ov.xPct = 3; ov.yPct = Math.max(0, 96 - ov.heightPct); renderStageOverlays(); scheduleSaveWorkspace(); }
  });
  $("btn-st-br").addEventListener("click", () => {
    const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
    if (ov) { pushHistory(); ov.xPct = Math.max(0, 97 - ov.widthPct); ov.yPct = Math.max(0, 96 - ov.heightPct); renderStageOverlays(); scheduleSaveWorkspace(); }
  });
  $("st-insp-start").addEventListener("change", (e) => {
    const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
    if (!ov) return;
    pushHistory();
    ov.startTime = round3(Math.max(0, Number(e.target.value) || 0));
    e.target.value = ov.startTime.toFixed(2);
    afterTimelineMutated();
  });
  $("st-insp-duration").addEventListener("change", (e) => {
    const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
    if (!ov) return;
    pushHistory();
    ov.duration = round3(Math.max(0.2, Number(e.target.value) || 0.2));
    e.target.value = ov.duration.toFixed(2);
    afterTimelineMutated();
  });
  $("btn-st-5s").addEventListener("click", () => {
    const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
    if (!ov) return;
    pushHistory();
    ov.duration = 5;
    afterTimelineMutated();
  });
  $("btn-st-10s").addEventListener("click", () => {
    const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
    if (!ov) return;
    pushHistory();
    ov.duration = 10;
    afterTimelineMutated();
  });
  $("btn-st-full").addEventListener("click", () => {
    const ov = state.stageOverlays.find((o) => o.id === state.selectedOverlayId);
    if (!ov) return;
    pushHistory();
    ov.startTime = 0;
    let maxAudioEnd = 0;
    for (const tr of state.tracks) {
      for (const c of tr.clips) {
        maxAudioEnd = Math.max(maxAudioEnd, c.startTime + getClipTimelineDuration(c));
      }
    }
    ov.duration = round3(Math.max(10, maxAudioEnd));
    afterTimelineMutated();
    toast("Đã phủ lớp che hết toàn bộ thời lượng Timeline.");
  });
  $("btn-st-remove").addEventListener("click", removeSelectedOverlay);

  // ---------------- Safe Auto-Update (Requires User Confirmation) ----------------
  async function checkForUpdates() {
    try {
      const info = await api("/api/update/check");
      if (info && info.available) {
        $("update-version-label").textContent = `Đã có bản mới: v${info.current_version} → v${info.latest_version}`;
        $("update-notes").textContent = info.notes || "Bản cập nhật mới đã sẵn sàng.";
        $("update-progress-box").classList.add("hidden");
        $("btn-apply-update").disabled = false;
        $("btn-later-update").classList.remove("hidden");
        $("update-modal").classList.remove("hidden");
      }
    } catch (_) {}
  }

  $("btn-close-update").addEventListener("click", () => $("update-modal").classList.add("hidden"));
  $("btn-later-update").addEventListener("click", () => $("update-modal").classList.add("hidden"));

  $("btn-apply-update").addEventListener("click", async () => {
    $("btn-apply-update").disabled = true;
    $("btn-later-update").classList.add("hidden");
    $("update-progress-box").classList.remove("hidden");
    try {
      await api("/api/update/start", { method: "POST" });
      pollUpdateProgress();
    } catch (err) {
      $("update-message").textContent = err.message;
      $("btn-apply-update").disabled = false;
      $("btn-later-update").classList.remove("hidden");
    }
  });

  async function pollUpdateProgress() {
    try {
      const st = await api("/api/update/status");
      $("update-message").textContent = st.message || "Đang cập nhật...";
      $("update-pct").textContent = `${Math.round(st.progress || 0)}%`;
      $("update-bar-fill").style.width = `${st.progress || 0}%`;
      if (st.updating) {
        setTimeout(pollUpdateProgress, 450);
      } else if (st.error) {
        $("btn-apply-update").disabled = false;
        $("btn-later-update").classList.remove("hidden");
      }
    } catch (_) {
      $("update-message").textContent = "Đang khởi động lại phiên bản mới...";
      $("update-pct").textContent = "100%";
      $("update-bar-fill").style.width = "100%";
    }
  }

  // ---------------- Stage Video Aspect Ratio & Interactive Crop ----------------
  const ASPECT_RATIOS = {
    "16:9": 16 / 9,
    "9:16": 9 / 16,
    "1:1": 1,
    "4:3": 4 / 3,
    "3:4": 3 / 4,
    "21:9": 21 / 9,
  };

  function applyStageCropFrame() {
    const box = $("stage-canvas-box");
    const frame = $("stage-crop-frame");
    const vid = $("stage-video");
    const ratio = state.aspectRatio;
    const ar = ASPECT_RATIOS[ratio];

    $("btn-crop-reset").classList.toggle("hidden", !ar);
    $("stage-crop-hint").classList.toggle("hidden", !ar || !state.activeVideoPath);

    const bw = Math.max(120, box.clientWidth - 16);
    const bh = Math.max(80, box.clientHeight - 12);

    if (!ar) {
      frame.classList.remove("cropped");
      if (state.activeVideoPath && vid.videoWidth > 0 && vid.videoHeight > 0) {
        const natAr = vid.videoWidth / vid.videoHeight;
        let fw = bw;
        let fh = fw / natAr;
        if (fh > bh) {
          fh = bh;
          fw = fh * natAr;
        }
        frame.style.width = `${Math.round(fw)}px`;
        frame.style.height = `${Math.round(fh)}px`;
      } else {
        frame.style.width = "100%";
        frame.style.height = "100%";
      }
      vid.style.objectPosition = "50% 50%";
      return;
    }

    let fw = bw;
    let fh = fw / ar;
    if (fh > bh) {
      fh = bh;
      fw = fh * ar;
    }
    frame.classList.add("cropped");
    frame.style.width = `${Math.round(fw)}px`;
    frame.style.height = `${Math.round(fh)}px`;
    vid.style.objectPosition = `${Math.round(state.cropX * 100)}% ${Math.round(state.cropY * 100)}%`;
  }

  $("stage-video").addEventListener("loadedmetadata", applyStageCropFrame);

  $("stage-aspect-ratio").addEventListener("change", (e) => {
    state.aspectRatio = e.target.value;
    applyStageCropFrame();
    scheduleSaveWorkspace();
  });

  $("btn-crop-reset").addEventListener("click", () => {
    state.cropX = 0.5;
    state.cropY = 0.5;
    applyStageCropFrame();
    scheduleSaveWorkspace();
  });

  function syncStageFullscreenUI() {
    const panel = $("stage-panel");
    const isFs = Boolean(document.fullscreenElement === panel || panel.classList.contains("stage-expanded"));
    const btn = $("btn-stage-fullscreen");
    btn.classList.toggle("active", isFs);
    btn.textContent = isFs ? "✕" : "⛶";
    btn.title = isFs ? "Thu nhỏ lại (Esc / F)" : "Phóng to toàn màn hình (F)";
    requestAnimationFrame(() => applyStageCropFrame());
  }

  async function toggleStageFullscreen(forceState) {
    const panel = $("stage-panel");
    const currentlyFs = Boolean(document.fullscreenElement === panel || panel.classList.contains("stage-expanded"));
    const target = typeof forceState === "boolean" ? forceState : !currentlyFs;

    if (!target) {
      panel.classList.remove("stage-expanded");
      if (document.fullscreenElement === panel && document.exitFullscreen) {
        try { await document.exitFullscreen(); } catch (_) {}
      }
      syncStageFullscreenUI();
      return;
    }

    if (panel.requestFullscreen) {
      try {
        await panel.requestFullscreen();
        syncStageFullscreenUI();
        return;
      } catch (_) {}
    }
    panel.classList.add("stage-expanded");
    syncStageFullscreenUI();
  }

  $("btn-stage-fullscreen").addEventListener("click", () => toggleStageFullscreen());
  document.addEventListener("fullscreenchange", syncStageFullscreenUI);
  window.addEventListener("resize", () => requestAnimationFrame(applyStageCropFrame));

  $("stage-crop-frame").addEventListener("mousedown", (e) => {
    if (
      state.aspectRatio === "original" ||
      e.target.closest(".stage-sticker-item") ||
      e.target.closest("#stage-ocr-box")
    ) return;
    e.preventDefault();
    const startX = e.clientX;
    const startY = e.clientY;
    const origCx = state.cropX;
    const origCy = state.cropY;
    const frame = $("stage-crop-frame");
    const fw = Math.max(60, frame.clientWidth);
    const fh = Math.max(60, frame.clientHeight);

    function onMove(ev) {
      state.cropX = Math.max(0, Math.min(1, round3(origCx - (ev.clientX - startX) / fw)));
      state.cropY = Math.max(0, Math.min(1, round3(origCy - (ev.clientY - startY) / fh)));
      $("stage-video").style.objectPosition = `${Math.round(state.cropX * 100)}% ${Math.round(state.cropY * 100)}%`;
    }
    function onUp() {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      scheduleSaveWorkspace();
    }
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  });

  // ---------------- Resizable Panel Splitters ----------------
  function initPanelResizers() {
    const rootStyle = document.documentElement.style;
    const shell = $("app");
    const upper = document.querySelector(".upper-pane");

    const savedLeft = Number(localStorage.getItem("ek_left_w"));
    const savedRight = Number(localStorage.getItem("ek_right_w"));
    const savedUpper = Number(localStorage.getItem("ek_upper_h"));
    if (savedLeft >= 240 && savedLeft <= 680) rootStyle.setProperty("--left-w", `${savedLeft}px`);
    if (savedRight >= 210 && savedRight <= 520) rootStyle.setProperty("--right-w", `${savedRight}px`);
    if (savedUpper >= 210 && savedUpper <= 720) rootStyle.setProperty("--upper-h", `${savedUpper}px`);

    function setupDrag(el, axis, onDelta) {
      el.addEventListener("mousedown", (e) => {
        e.preventDefault();
        el.classList.add("active");
        const startPos = axis === "x" ? e.clientX : e.clientY;
        const startLeft = parseFloat(getComputedStyle(upper).gridTemplateColumns.split(" ")[0]) || 380;
        const startRight = parseFloat(getComputedStyle(upper).gridTemplateColumns.split(" ")[4]) || 290;
        const startUpper = upper.getBoundingClientRect().height;
        document.body.style.cursor = axis === "x" ? "col-resize" : "row-resize";

        function onMove(ev) {
          const delta = (axis === "x" ? ev.clientX : ev.clientY) - startPos;
          onDelta(delta, { startLeft, startRight, startUpper });
          applyStageCropFrame();
          renderTimeline();
        }
        function onUp() {
          el.classList.remove("active");
          document.body.style.cursor = "";
          window.removeEventListener("mousemove", onMove);
          window.removeEventListener("mouseup", onUp);
        }
        window.addEventListener("mousemove", onMove);
        window.addEventListener("mouseup", onUp);
      });
    }

    setupDrag($("resizer-left"), "x", (dx, s) => {
      const maxW = Math.max(280, shell.clientWidth - s.startRight - 300);
      const next = Math.round(Math.max(240, Math.min(maxW, s.startLeft + dx)));
      rootStyle.setProperty("--left-w", `${next}px`);
      localStorage.setItem("ek_left_w", String(next));
    });

    setupDrag($("resizer-right"), "x", (dx, s) => {
      const maxW = Math.max(240, shell.clientWidth - s.startLeft - 300);
      const next = Math.round(Math.max(210, Math.min(maxW, s.startRight - dx)));
      rootStyle.setProperty("--right-w", `${next}px`);
      localStorage.setItem("ek_right_w", String(next));
    });

    setupDrag($("resizer-vertical"), "y", (dy, s) => {
      const maxH = Math.max(260, shell.clientHeight - 210);
      const next = Math.round(Math.max(210, Math.min(maxH, s.startUpper + dy)));
      rootStyle.setProperty("--upper-h", `${next}px`);
      localStorage.setItem("ek_upper_h", String(next));
    });
  }

  // ---------------- Boot ----------------
  initPanelResizers();
  renderSubtitlePresets();
  syncSubtitleStyleInspector();
  syncOcrRoiInputs();
  applyStageCropFrame();
  window.addEventListener("resize", () => {
    applyStageCropFrame();
    syncStageSubtitles();
    renderTimeline();
  });
  renderTimeline();
  updateClipboardButtons();
  refreshEnvironment(true);
  refreshJobs();
  refreshOcrJobs();
  refreshWhisperJobs();
  refreshTtsJobs();
  restoreWorkspace();
  setTimeout(checkForUpdates, 1500);
  setInterval(() => {
    if (state.jobs.some((j) => ["running", "merging", "queued"].includes(j.status))) {
      refreshJobs();
    }
    if (state.ocrJobs.some((j) => ["running", "queued"].includes(j.status))) {
      refreshOcrJobs();
    }
    if (state.whisperJobs.some((j) => ["running", "queued"].includes(j.status))) {
      refreshWhisperJobs();
    }
    if (ttsState.jobs.some((j) => ["running", "merging", "queued"].includes(j.status))) {
      refreshTtsJobs();
    }
  }, 1500);
})();
