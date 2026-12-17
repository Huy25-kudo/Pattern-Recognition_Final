/**
 * Logic Tab Webcam trực tiếp (gọn nhẹ) kết nối WebSocket WS /ws/detect tới Project 1 Backend.
 */

(() => {
  const api = window.ApiClient;
  const FRAME_INTERVAL_MS = 85;
  const DROWSY_THRESHOLD = 0.5;
  const MAR_YAWN_THRESHOLD = 0.20;
  const MAR_YAWN_RESET_THRESHOLD = 0.12;
  const ALARM_REPEAT_MS = 1800;

  const state = {
    isRunning: false,
    stream: null,
    ws: null,
    frameTimer: null,
    waitingResponse: false,
    soundEnabled: true,
    alertThresholdSec: 2.0,
    drowsyStartTs: null,
    lastAlarmTs: 0,
    episodeLogged: false,
    drowsyCount: 0,
    yawnStartTs: null,
    yawnCounted: false,
    yawnCount: 0,
    pomodoroMode: "study",
    pomodoroRemainingSec: 25 * 60,
    pomodoroRunning: false,
    pomodoroTimer: null,
  };

  const el = {
    screenAlertOverlay: document.getElementById("screenAlertOverlay"),
    liveDot: document.getElementById("liveDot"),
    statePill: document.getElementById("statePill"),
    webcamVideo: document.getElementById("webcamVideo"),
    overlayCanvas: document.getElementById("overlayCanvas"),
    captureCanvas: document.getElementById("captureCanvas"),
    cameraPlaceholder: document.getElementById("cameraPlaceholder"),
    drowsyBanner: document.getElementById("drowsyBanner"),
    focusBarFill: document.getElementById("focusBarFill"),
    focusPercentText: document.getElementById("focusPercentText"),
    modelWarningBox: document.getElementById("modelWarningBox"),
    metricFps: document.getElementById("metricFps"),
    metricEar: document.getElementById("metricEar"),
    metricMar: document.getElementById("metricMar"),
    metricProb: document.getElementById("metricProb"),
    liveTotalAlerts: document.getElementById("liveTotalAlerts"),
    liveYawnsDetected: document.getElementById("liveYawnsDetected"),

    modelSelect: document.getElementById("modelSelect"),
    btnToggleDetect: document.getElementById("btnToggleDetect"),
    btnToggleSound: document.getElementById("btnToggleSound"),
    alertDelaySlider: document.getElementById("alertDelaySlider"),
    alertDelayValue: document.getElementById("alertDelayValue"),

    pomodoroDisplay: document.getElementById("pomodoroDisplay"),
    btnPomodoroStartPause: document.getElementById("btnPomodoroStartPause"),
    btnPomodoroReset: document.getElementById("btnPomodoroReset"),
    btnModeStudy: document.getElementById("btnModeStudy"),
    btnModeBreak: document.getElementById("btnModeBreak"),
  };

  let audioCtx = null;
  function playChime() {
    if (!state.soundEnabled) return;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!audioCtx && AudioCtx) audioCtx = new AudioCtx();
    if (!audioCtx) return;
    if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
    const now = audioCtx.currentTime;
    [880, 1174.66, 1318.51].forEach((freq, i) => {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq, now + i * 0.13);
      gain.gain.setValueAtTime(0.001, now + i * 0.13);
      gain.gain.exponentialRampToValueAtTime(0.28, now + i * 0.13 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, now + i * 0.13 + 0.11);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(now + i * 0.13);
      osc.stop(now + i * 0.13 + 0.12);
    });
  }

  api.subscribe(({ catalog }) => {
    if (!catalog || !Array.isArray(catalog.models)) return;
    const prev = el.modelSelect.value;
    el.modelSelect.innerHTML = "";
    let any = false;
    catalog.models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.disabled = !m.available;
      opt.textContent = m.available ? m.short_name : `${m.short_name} (${m.status})`;
      if (m.available) any = true;
      el.modelSelect.appendChild(opt);
    });
    if (prev && catalog.models.some((m) => m.id === prev && m.available)) el.modelSelect.value = prev;
    else if (catalog.default_model_id) el.modelSelect.value = catalog.default_model_id;

    if (!any) {
      el.modelWarningBox.textContent = "Chưa có file trọng số trong saved_models/ — chỉ theo dõi EAR/MAR.";
      el.modelWarningBox.classList.remove("hidden");
    } else {
      el.modelWarningBox.classList.add("hidden");
    }
  });

  async function startDetection() {
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    } catch (err) {
      alert(`Không mở được webcam: ${err.message}`);
      return;
    }
    el.webcamVideo.srcObject = state.stream;
    await el.webcamVideo.play();
    el.cameraPlaceholder.classList.add("hidden");
    el.webcamVideo.classList.remove("hidden");

    state.ws = new WebSocket(api.getWsUrl("/ws/detect"));
    state.ws.onopen = () => {
      state.isRunning = true;
      state.waitingResponse = false;
      el.liveDot.className = "w-2 h-2 rounded-full bg-emerald-400 animate-pulse";
      el.btnToggleDetect.textContent = "⏹ Dừng";
      el.btnToggleDetect.className = "px-5 py-2 rounded-xl bg-rose-600 hover:bg-rose-500 text-white font-semibold text-sm transition";
      state.frameTimer = setInterval(captureFrame, FRAME_INTERVAL_MS);
    };
    state.ws.onmessage = (e) => {
      state.waitingResponse = false;
      try {
        handleResult(JSON.parse(e.data));
      } catch (_) {}
    };
    state.ws.onclose = () => state.isRunning && stopDetection();
  }

  function stopDetection() {
    state.isRunning = false;
    clearInterval(state.frameTimer);
    if (state.ws) try { state.ws.close(); } catch (_) {}
    if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
    state.ws = null;
    state.stream = null;
    el.webcamVideo.srcObject = null;
    el.webcamVideo.classList.add("hidden");
    el.cameraPlaceholder.classList.remove("hidden");
    el.overlayCanvas.getContext("2d").clearRect(0, 0, el.overlayCanvas.width, el.overlayCanvas.height);
    el.screenAlertOverlay.classList.add("hidden");
    el.drowsyBanner.classList.add("hidden");
    el.liveDot.className = "w-2 h-2 rounded-full bg-slate-600";
    el.statePill.textContent = "Đã dừng";
    el.btnToggleDetect.textContent = "▶ Bắt đầu";
    el.btnToggleDetect.className = "px-5 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-semibold text-sm transition";
  }

  function captureFrame() {
    if (!state.isRunning || !state.ws || state.ws.readyState !== WebSocket.OPEN || state.waitingResponse) return;
    const v = el.webcamVideo;
    if (v.readyState < 2 || !v.videoWidth) return;
    const w = 480;
    const h = Math.round((v.videoHeight / v.videoWidth) * w);
    el.captureCanvas.width = w;
    el.captureCanvas.height = h;
    el.captureCanvas.getContext("2d").drawImage(v, 0, 0, w, h);
    state.waitingResponse = true;
    state.ws.send(JSON.stringify({ image: el.captureCanvas.toDataURL("image/jpeg", 0.72), model: el.modelSelect.value || null }));
  }

  function drawBbox(bbox, faceDetected, isDrowsy) {
    const c = el.overlayCanvas;
    const v = el.webcamVideo;
    const r = c.getBoundingClientRect();
    c.width = Math.round(r.width);
    c.height = Math.round(r.height);
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
    if (!faceDetected || !bbox || !v.videoWidth) return;

    const va = v.videoWidth / v.videoHeight;
    const ca = c.width / c.height;
    let dw = c.width, dh = c.height, ox = 0, oy = 0;
    if (va > ca) { dh = c.width / va; oy = (c.height - dh) / 2; }
    else { dw = c.height * va; ox = (c.width - dw) / 2; }

    const [nx1, ny1, nx2, ny2] = bbox;
    ctx.strokeStyle = isDrowsy ? "#f43f5e" : "#10b981";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.roundRect(ox + (1 - nx2) * dw, oy + ny1 * dh, (nx2 - nx1) * dw, (ny2 - ny1) * dh, 10);
    ctx.stroke();
  }

  function handleResult(res) {
    const ear = Number(res.ear ?? 0);
    const mar = Number(res.mar ?? 0);
    const prob = Number(res.drowsy_prob ?? 0);

    el.metricFps.textContent = Number(res.fps ?? 0).toFixed(1);
    el.metricEar.textContent = ear.toFixed(3);
    el.metricMar.textContent = mar.toFixed(3);
    el.metricProb.textContent = `${(prob * 100).toFixed(1)}%`;

    const focusPct = res.face_detected ? Math.round((1 - prob) * 100) : 0;
    el.focusPercentText.textContent = res.face_detected ? `${focusPct}%` : "--%";
    el.focusBarFill.style.width = `${focusPct}%`;
    drawBbox(res.bbox, res.face_detected, prob >= DROWSY_THRESHOLD);

    if (state.pomodoroMode === "break") {
      el.statePill.textContent = "☕ Đang nghỉ giải lao";
      el.screenAlertOverlay.classList.add("hidden");
      el.drowsyBanner.classList.add("hidden");
      return;
    }

    if (!res.face_detected) {
      state.drowsyStartTs = null;
      el.statePill.textContent = "Không thấy khuôn mặt";
      el.screenAlertOverlay.classList.add("hidden");
      el.drowsyBanner.classList.add("hidden");
      return;
    }

    if (mar >= MAR_YAWN_THRESHOLD) {
      if (!state.yawnStartTs) state.yawnStartTs = Date.now();
      if (Date.now() - state.yawnStartTs >= 800 && !state.yawnCounted) {
        state.yawnCounted = true;
        state.yawnCount += 1;
        el.liveYawnsDetected.textContent = String(state.yawnCount);
      }
    } else if (mar < MAR_YAWN_RESET_THRESHOLD) {
      state.yawnStartTs = null;
      state.yawnCounted = false;
    }

    const isDrowsy = res.model_ready && prob >= DROWSY_THRESHOLD;
    if (isDrowsy) {
      if (!state.drowsyStartTs) { state.drowsyStartTs = Date.now(); state.episodeLogged = false; }
      const sec = (Date.now() - state.drowsyStartTs) / 1000;
      if (sec >= state.alertThresholdSec) {
        el.statePill.textContent = "⚠️ Ngủ gật!";
        el.screenAlertOverlay.classList.remove("hidden");
        el.drowsyBanner.classList.remove("hidden");
        if (!state.episodeLogged) {
          state.episodeLogged = true;
          state.drowsyCount += 1;
          el.liveTotalAlerts.textContent = String(state.drowsyCount);
        }
        if (Date.now() - state.lastAlarmTs >= ALARM_REPEAT_MS) {
          state.lastAlarmTs = Date.now();
          playChime();
        }
      } else {
        el.statePill.textContent = `Buồn ngủ (${sec.toFixed(1)}s)`;
      }
    } else {
      state.drowsyStartTs = null;
      el.screenAlertOverlay.classList.add("hidden");
      el.drowsyBanner.classList.add("hidden");
      el.statePill.textContent = res.model_ready ? "✅ Tỉnh táo" : "👀 Đang theo dõi EAR/MAR";
    }
  }

  // Pomodoro gọn nhẹ
  function renderPomodoro() {
    const m = String(Math.floor(state.pomodoroRemainingSec / 60)).padStart(2, "0");
    const s = String(state.pomodoroRemainingSec % 60).padStart(2, "0");
    el.pomodoroDisplay.textContent = `${m}:${s}`;
  }
  function setPomodoroMode(mode) {
    clearInterval(state.pomodoroTimer);
    state.pomodoroRunning = false;
    state.pomodoroMode = mode;
    state.pomodoroRemainingSec = (mode === "study" ? 25 : 5) * 60;
    el.btnPomodoroStartPause.textContent = "▶ Bắt đầu";
    el.btnModeStudy.className = mode === "study" ? "px-2 py-0.5 rounded bg-indigo-600/30 text-indigo-300 font-medium" : "px-2 py-0.5 rounded bg-slate-800 text-slate-400";
    el.btnModeBreak.className = mode === "break" ? "px-2 py-0.5 rounded bg-emerald-600/30 text-emerald-300 font-medium" : "px-2 py-0.5 rounded bg-slate-800 text-slate-400";
    renderPomodoro();
  }

  el.btnPomodoroStartPause.addEventListener("click", () => {
    if (state.pomodoroRunning) {
      clearInterval(state.pomodoroTimer);
      state.pomodoroRunning = false;
      el.btnPomodoroStartPause.textContent = "▶ Tiếp tục";
    } else {
      state.pomodoroRunning = true;
      el.btnPomodoroStartPause.textContent = "⏸ Tạm dừng";
      state.pomodoroTimer = setInterval(() => {
        if (state.pomodoroRemainingSec > 0) {
          state.pomodoroRemainingSec -= 1;
          renderPomodoro();
        } else {
          playChime();
          setPomodoroMode(state.pomodoroMode === "study" ? "break" : "study");
        }
      }, 1000);
    }
  });
  el.btnPomodoroReset.addEventListener("click", () => setPomodoroMode(state.pomodoroMode));
  el.btnModeStudy.addEventListener("click", () => setPomodoroMode("study"));
  el.btnModeBreak.addEventListener("click", () => setPomodoroMode("break"));

  el.btnToggleDetect.addEventListener("click", () => (state.isRunning ? stopDetection() : startDetection()));
  el.btnToggleSound.addEventListener("click", () => {
    state.soundEnabled = !state.soundEnabled;
    el.btnToggleSound.textContent = state.soundEnabled ? "🔊" : "🔇";
  });
  el.alertDelaySlider.addEventListener("input", (e) => {
    state.alertThresholdSec = parseFloat(e.target.value);
    el.alertDelayValue.textContent = `${state.alertThresholdSec.toFixed(1)}s`;
  });

  renderPomodoro();
})();
