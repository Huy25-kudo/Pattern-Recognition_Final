/**
 * Logic Frontend cho hệ thống Study Focus & Drowsiness Detection.
 *
 * Tính năng chính:
 * 1. Kết nối Webcam & gửi frame (~12 FPS) qua WebSocket /ws/detect.
 * 2. Tự động đồng bộ danh sách 3 mô hình Plug-and-Play từ /api/models.
 * 3. Đồng hồ Pomodoro tùy chỉnh thời gian tập trung / nghỉ, tự động thu gọn
 *    khi bắt đầu và tự động mở rộng đầy đủ khi hết giờ.
 * 4. Live Stats real-time: Model Status, Eye Detection, Alert, Total Alerts, Yawns Detected.
 * 5. Cảnh báo đa lớp (Web Audio API, Browser Push Notification, nháy viền đỏ toàn màn hình)
 *    & Focus Dashboard với bảng nhật ký cuộn nội bộ.
 */

(() => {
  // ===========================================================================
  // CẤU HÌNH & TRẠNG THÁI TOÀN CỤC
  // ===========================================================================
  const TARGET_FPS = 12;
  const FRAME_INTERVAL_MS = Math.round(1000 / TARGET_FPS);
  const DROWSY_THRESHOLD = window.APP_CONFIG?.drowsyThreshold ?? 0.5;
  const NOTIFICATION_COOLDOWN_MS = 10000;
  const ALARM_REPEAT_MS = 1800;

  // Ngưỡng nhận diện trạng thái mắt (EAR) và ngáp (MAR) cho Live Stats
  const EYE_CLOSED_EAR = 0.21;
  const EYE_HEAVY_EAR = 0.25;
  const YAWN_MAR_HIGH = 0.55;
  const YAWN_MAR_LOW = 0.42;
  const YAWN_MIN_DURATION_MS = 800;

  const state = {
    isRunning: false,
    stream: null,
    ws: null,
    frameTimer: null,
    waitingResponse: false,

    soundEnabled: true,
    alertThresholdSec: window.APP_CONFIG?.defaultAlertSeconds ?? 2.0,

    // Theo dõi trạng thái buồn ngủ liên tục
    drowsyStartTs: null,
    isAlertActive: false,
    lastAlarmTs: 0,
    lastNotificationTs: 0,
    episodeLogged: false,

    // Theo dõi ngáp liên tục (Yawn detection dựa trên MAR)
    yawnStartTs: null,
    yawnEpisodeCounted: false,
    isYawningNow: false,
    yawnCount: 0,

    // Pomodoro (cho phép tùy chỉnh thời gian & thu gọn/mở rộng)
    pomodoroMode: "study", // "study" | "break"
    studyDurationSec: 25 * 60,
    breakDurationSec: 5 * 60,
    pomodoroRemainingSec: 25 * 60,
    pomodoroRunning: false,
    pomodoroCollapsed: false,
    pomodoroTimer: null,

    // Thống kê phiên học (Focus Dashboard)
    studySeconds: 0,
    focusedFrames: 0,
    totalValidFrames: 0,
    drowsyCount: 0,
    logs: [],
    statsTimer: null,
    modelLabels: {},
  };

  // ===========================================================================
  // THAM CHIẾU DOM
  // ===========================================================================
  const el = {
    screenAlertOverlay: document.getElementById("screenAlertOverlay"),
    wsStatusDot: document.getElementById("wsStatusDot"),
    wsStatusText: document.getElementById("wsStatusText"),
    notifStatusText: document.getElementById("notifStatusText"),

    liveDot: document.getElementById("liveDot"),
    statePill: document.getElementById("statePill"),
    webcamVideo: document.getElementById("webcamVideo"),
    overlayCanvas: document.getElementById("overlayCanvas"),
    captureCanvas: document.getElementById("captureCanvas"),
    cameraPlaceholder: document.getElementById("cameraPlaceholder"),
    drowsyBanner: document.getElementById("drowsyBanner"),
    breakOverlayBanner: document.getElementById("breakOverlayBanner"),

    focusBarFill: document.getElementById("focusBarFill"),
    focusPercentText: document.getElementById("focusPercentText"),
    drowsyTimerText: document.getElementById("drowsyTimerText"),
    metricFps: document.getElementById("metricFps"),
    metricEar: document.getElementById("metricEar"),
    metricMar: document.getElementById("metricMar"),
    metricProb: document.getElementById("metricProb"),
    modelWarningBox: document.getElementById("modelWarningBox"),

    modelSelect: document.getElementById("modelSelect"),
    btnReloadModels: document.getElementById("btnReloadModels"),
    btnToggleDetect: document.getElementById("btnToggleDetect"),
    btnToggleSound: document.getElementById("btnToggleSound"),
    alertDelaySlider: document.getElementById("alertDelaySlider"),
    alertDelayValue: document.getElementById("alertDelayValue"),
    btnTestAlarm: document.getElementById("btnTestAlarm"),

    // Pomodoro (Full + Compact + Custom Duration)
    pomodoroCompactBar: document.getElementById("pomodoroCompactBar"),
    pomodoroFullBody: document.getElementById("pomodoroFullBody"),
    pomodoroCompactBadge: document.getElementById("pomodoroCompactBadge"),
    pomodoroCompactDisplay: document.getElementById("pomodoroCompactDisplay"),
    pomodoroCompactStatus: document.getElementById("pomodoroCompactStatus"),
    btnPomodoroCompactToggle: document.getElementById("btnPomodoroCompactToggle"),
    btnPomodoroCompactReset: document.getElementById("btnPomodoroCompactReset"),
    btnPomodoroExpand: document.getElementById("btnPomodoroExpand"),
    btnPomodoroCollapse: document.getElementById("btnPomodoroCollapse"),

    pomodoroModeBadge: document.getElementById("pomodoroModeBadge"),
    pomodoroDisplay: document.getElementById("pomodoroDisplay"),
    pomodoroHint: document.getElementById("pomodoroHint"),
    btnPomodoroStartPause: document.getElementById("btnPomodoroStartPause"),
    btnPomodoroReset: document.getElementById("btnPomodoroReset"),
    btnModeStudy: document.getElementById("btnModeStudy"),
    btnModeBreak: document.getElementById("btnModeBreak"),
    inputStudyMinutes: document.getElementById("inputStudyMinutes"),
    inputBreakMinutes: document.getElementById("inputBreakMinutes"),
    presetButtons: document.querySelectorAll("#studyPresetGroup .preset-btn"),

    // Live Stats
    liveStatsModelTag: document.getElementById("liveStatsModelTag"),
    liveModelStatus: document.getElementById("liveModelStatus"),
    liveEyeDetection: document.getElementById("liveEyeDetection"),
    liveAlertText: document.getElementById("liveAlertText"),
    liveTotalAlerts: document.getElementById("liveTotalAlerts"),
    liveYawnsDetected: document.getElementById("liveYawnsDetected"),

    // Focus Dashboard
    btnResetStats: document.getElementById("btnResetStats"),
    statStudyTime: document.getElementById("statStudyTime"),
    statFocusRate: document.getElementById("statFocusRate"),
    statDrowsyCount: document.getElementById("statDrowsyCount"),
    logCountBadge: document.getElementById("logCountBadge"),
    drowsyLogBody: document.getElementById("drowsyLogBody"),
  };

  // ===========================================================================
  // 1. WEB AUDIO API — CHUÔNG ĐÁNH THỨC KHÔNG CẦN FILE .MP3
  // ===========================================================================
  let audioCtx = null;

  function ensureAudioContext() {
    if (!audioCtx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) {
        audioCtx = new AudioCtx();
      }
    }
    if (audioCtx && audioCtx.state === "suspended") {
      audioCtx.resume().catch(() => {});
    }
  }

  function playWakeUpChime() {
    if (!state.soundEnabled) return;
    ensureAudioContext();
    if (!audioCtx) return;

    const now = audioCtx.currentTime;
    const notes = [880, 1174.66, 880, 1318.51];

    notes.forEach((freq, idx) => {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      const start = now + idx * 0.14;
      const dur = 0.12;

      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq, start);

      gain.gain.setValueAtTime(0.001, start);
      gain.gain.exponentialRampToValueAtTime(0.32, start + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, start + dur);

      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(start);
      osc.stop(start + dur + 0.01);
    });
  }

  function playPomodoroBell() {
    if (!state.soundEnabled) return;
    ensureAudioContext();
    if (!audioCtx) return;

    const now = audioCtx.currentTime;
    [523.25, 659.25, 783.99].forEach((freq, idx) => {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      const start = now + idx * 0.18;
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, start);
      gain.gain.setValueAtTime(0.001, start);
      gain.gain.exponentialRampToValueAtTime(0.25, start + 0.03);
      gain.gain.exponentialRampToValueAtTime(0.001, start + 0.4);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(start);
      osc.stop(start + 0.42);
    });
  }

  // ===========================================================================
  // 2. BROWSER PUSH NOTIFICATION (THÔNG BÁO KHI CHUYỂN TAB)
  // ===========================================================================
  function updateNotificationBadge() {
    if (!("Notification" in window)) {
      el.notifStatusText.textContent = "Không hỗ trợ";
      return;
    }
    const permMap = {
      granted: "Đã bật",
      denied: "Đã chặn",
      default: "Chưa cấp quyền",
    };
    el.notifStatusText.textContent = permMap[Notification.permission] || Notification.permission;
  }

  async function requestNotificationPermission() {
    if (!("Notification" in window)) return;
    if (Notification.permission === "default") {
      try {
        await Notification.requestPermission();
      } catch (_) {}
    }
    updateNotificationBadge();
  }

  function sendBrowserNotification(title, body, bypassCooldown = false) {
    if (!("Notification" in window) || Notification.permission !== "granted") return;
    const now = Date.now();
    if (!bypassCooldown && now - state.lastNotificationTs < NOTIFICATION_COOLDOWN_MS) return;
    state.lastNotificationTs = now;

    try {
      new Notification(title, {
        body,
        requireInteraction: false,
      });
    } catch (_) {}
  }

  // ===========================================================================
  // 3. NẠP DANH SÁCH 3 MÔ HÌNH PLUG-AND-PLAY TỪ BACKEND
  // ===========================================================================
  async function loadModelsCatalog(reload = false) {
    const endpoint = reload ? "/api/models/reload" : "/api/models";
    const options = reload ? { method: "POST" } : { method: "GET" };

    try {
      const resp = await fetch(endpoint, options);
      const data = await resp.json();
      const prevSelected = el.modelSelect.value;

      el.modelSelect.innerHTML = "";
      state.modelLabels = {};
      let anyAvailable = false;

      data.models.forEach((m) => {
        state.modelLabels[m.id] = m.short_name || m.label;
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.disabled = !m.available;
        opt.textContent = m.available ? `${m.label}` : `${m.label} — (${m.status})`;
        if (m.available) anyAvailable = true;
        el.modelSelect.appendChild(opt);
      });

      if (prevSelected && data.models.some((m) => m.id === prevSelected && m.available)) {
        el.modelSelect.value = prevSelected;
      } else if (data.default_model_id) {
        el.modelSelect.value = data.default_model_id;
      }

      if (!anyAvailable) {
        showModelWarning(
          "Chưa có file model trong saved_models/ — Webcam vẫn theo dõi EAR/MAR/Ngáp bình thường. Khi train xong bấm 🔄."
        );
      } else {
        hideModelWarning();
      }
    } catch (err) {
      showModelWarning(`Không thể kết nối API /api/models: ${err.message}`);
    }
  }

  function showModelWarning(msg) {
    el.modelWarningBox.textContent = msg;
    el.modelWarningBox.classList.remove("hidden");
  }

  function hideModelWarning() {
    el.modelWarningBox.classList.add("hidden");
  }

  // ===========================================================================
  // 4. WEBCAM & WEBSOCKET REAL-TIME (/ws/detect)
  // ===========================================================================
  function setWsBadge(connected, label) {
    el.wsStatusText.textContent = label;
    el.wsStatusDot.className = `w-2 h-2 rounded-full ${
      connected ? "bg-emerald-400 animate-pulse" : "bg-slate-500"
    }`;
  }

  async function startDetection() {
    ensureAudioContext();
    await requestNotificationPermission();

    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
    } catch (err) {
      alert("Không thể mở Webcam. Vui lòng cấp quyền camera trên trình duyệt!\nChi tiết: " + err.message);
      return;
    }

    el.webcamVideo.srcObject = state.stream;
    await el.webcamVideo.play();
    el.webcamVideo.classList.remove("hidden");
    el.cameraPlaceholder.classList.add("hidden");

    const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${wsProtocol}//${window.location.host}/ws/detect`;
    state.ws = new WebSocket(wsUrl);

    state.ws.onopen = () => {
      state.isRunning = true;
      state.waitingResponse = false;
      setWsBadge(true, "Đang giám sát");
      el.liveDot.className = "w-2.5 h-2.5 rounded-full bg-emerald-400 animate-pulse";
      el.btnToggleDetect.textContent = "⏸ Tạm dừng";
      el.btnToggleDetect.className =
        "px-4 py-2 rounded-xl bg-amber-600 hover:bg-amber-500 text-white font-semibold text-xs sm:text-sm shadow-lg shadow-amber-600/20 transition";

      state.frameTimer = setInterval(captureAndSendFrame, FRAME_INTERVAL_MS);
      startStudyTimer();
    };

    state.ws.onmessage = (event) => {
      state.waitingResponse = false;
      try {
        const result = JSON.parse(event.data);
        handleDetectionResult(result);
      } catch (_) {}
    };

    state.ws.onerror = () => {
      setWsBadge(false, "Lỗi WebSocket");
    };

    state.ws.onclose = () => {
      if (state.isRunning) {
        stopDetection();
      }
      setWsBadge(false, "Đã ngắt kết nối");
    };
  }

  function stopDetection() {
    state.isRunning = false;
    state.waitingResponse = false;

    if (state.frameTimer) {
      clearInterval(state.frameTimer);
      state.frameTimer = null;
    }
    stopStudyTimer();

    if (state.ws) {
      try {
        state.ws.close();
      } catch (_) {}
      state.ws = null;
    }

    if (state.stream) {
      state.stream.getTracks().forEach((t) => t.stop());
      state.stream = null;
    }

    el.webcamVideo.srcObject = null;
    el.webcamVideo.classList.add("hidden");
    el.cameraPlaceholder.classList.remove("hidden");
    clearOverlayCanvas();

    deactivateAlert();
    state.drowsyStartTs = null;
    state.episodeLogged = false;
    state.yawnStartTs = null;
    state.yawnEpisodeCounted = false;
    state.isYawningNow = false;

    el.liveDot.className = "w-2.5 h-2.5 rounded-full bg-slate-600";
    el.statePill.textContent = "Đã tạm dừng";
    el.statePill.className =
      "px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-slate-800 text-slate-300 border border-slate-700";

    updateLiveStats({
      modelTag: "Standby",
      statusText: "No face — move closer to camera",
      statusTone: "neutral",
      eyeText: "—",
      eyeTone: "neutral",
      alertText: "None",
      alertTone: "neutral",
    });

    el.btnToggleDetect.textContent = "▶ Bắt đầu học";
    el.btnToggleDetect.className =
      "px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-semibold text-xs sm:text-sm shadow-lg shadow-indigo-600/25 transition";
  }

  function captureAndSendFrame() {
    if (!state.isRunning || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
    if (state.waitingResponse) return;

    const video = el.webcamVideo;
    if (video.readyState < 2 || video.videoWidth === 0) return;

    const targetW = 480;
    const targetH = Math.round((video.videoHeight / video.videoWidth) * targetW);
    el.captureCanvas.width = targetW;
    el.captureCanvas.height = targetH;

    const ctx = el.captureCanvas.getContext("2d");
    ctx.drawImage(video, 0, 0, targetW, targetH);
    const dataUrl = el.captureCanvas.toDataURL("image/jpeg", 0.72);

    state.waitingResponse = true;
    state.ws.send(
      JSON.stringify({
        image: dataUrl,
        model: el.modelSelect.value || null,
      })
    );
  }

  // ===========================================================================
  // 5. XỬ LÝ KẾT QUẢ SUY LUẬN, LIVE STATS & CẢNH BÁO ĐA LỚP
  // ===========================================================================
  const LIVE_BOX_TONES = {
    neutral:
      "w-full rounded-lg bg-slate-950/90 border border-slate-700/80 px-3 py-2 text-xs text-slate-200 transition-colors truncate",
    success:
      "w-full rounded-lg bg-emerald-950/40 border border-emerald-500/40 px-3 py-2 text-xs text-emerald-300 font-medium transition-colors truncate",
    warning:
      "w-full rounded-lg bg-amber-950/40 border border-amber-500/40 px-3 py-2 text-xs text-amber-300 font-medium transition-colors truncate",
    danger:
      "w-full rounded-lg bg-rose-950/60 border border-rose-500/60 px-3 py-2 text-xs text-rose-300 font-semibold transition-colors truncate",
  };

  function updateLiveStats({
    modelTag,
    statusText,
    statusTone = "neutral",
    eyeText,
    eyeTone = "neutral",
    alertText,
    alertTone = "neutral",
  }) {
    if (modelTag !== undefined) el.liveStatsModelTag.textContent = modelTag;
    if (statusText !== undefined) {
      el.liveModelStatus.textContent = statusText;
      el.liveModelStatus.title = statusText;
      el.liveModelStatus.className = LIVE_BOX_TONES[statusTone] || LIVE_BOX_TONES.neutral;
    }
    if (eyeText !== undefined) {
      el.liveEyeDetection.textContent = eyeText;
      el.liveEyeDetection.title = eyeText;
      el.liveEyeDetection.className = LIVE_BOX_TONES[eyeTone] || LIVE_BOX_TONES.neutral;
    }
    if (alertText !== undefined) {
      el.liveAlertText.textContent = alertText;
      el.liveAlertText.title = alertText;
      el.liveAlertText.className = LIVE_BOX_TONES[alertTone] || LIVE_BOX_TONES.neutral;
    }
    el.liveTotalAlerts.textContent = String(state.drowsyCount);
    el.liveYawnsDetected.textContent = String(state.yawnCount);
  }

  function updateYawnDetector(faceDetected, mar) {
    if (!faceDetected) {
      state.yawnStartTs = null;
      state.yawnEpisodeCounted = false;
      state.isYawningNow = false;
      return;
    }

    if (mar >= YAWN_MAR_HIGH) {
      if (state.yawnStartTs === null) {
        state.yawnStartTs = Date.now();
        state.yawnEpisodeCounted = false;
      }
      if (Date.now() - state.yawnStartTs >= YAWN_MIN_DURATION_MS) {
        state.isYawningNow = true;
        if (!state.yawnEpisodeCounted) {
          state.yawnEpisodeCounted = true;
          state.yawnCount += 1;
        }
      }
    } else if (mar < YAWN_MAR_LOW) {
      state.yawnStartTs = null;
      state.yawnEpisodeCounted = false;
      state.isYawningNow = false;
    }
  }

  function describeEyes(ear) {
    if (ear < EYE_CLOSED_EAR) {
      return { text: `Eyes Closed (${ear.toFixed(2)})`, tone: "danger" };
    }
    if (ear < EYE_HEAVY_EAR) {
      return { text: `Half-Closed (${ear.toFixed(2)})`, tone: "warning" };
    }
    return { text: `Eyes Open (${ear.toFixed(2)})`, tone: "success" };
  }

  function handleDetectionResult(res) {
    if (res.error) {
      showModelWarning("Lỗi backend: " + res.error);
      return;
    }

    const ear = Number(res.ear ?? 0);
    const mar = Number(res.mar ?? 0);
    const prob = Number(res.drowsy_prob ?? 0);
    const modelName = state.modelLabels[res.model_id] || (res.model_ready ? res.model_id : "No Model");

    el.metricFps.textContent = (res.fps ?? 0).toFixed(1);
    el.metricEar.textContent = ear.toFixed(3);
    el.metricMar.textContent = mar.toFixed(3);
    el.metricProb.textContent = `${(prob * 100).toFixed(1)}%`;

    if (res.warning && !res.model_ready) {
      showModelWarning(res.warning);
    } else if (res.model_ready) {
      hideModelWarning();
    }

    const focusPct = Math.round(Math.max(0, Math.min(100, (1 - prob) * 100)));
    updateFocusBar(focusPct, res.face_detected);
    drawFaceOverlay(res.bbox, res.face_detected, prob >= DROWSY_THRESHOLD);

    // Chế độ Nghỉ giải lao (Pomodoro Break): Tự động tạm tắt cảnh báo buồn ngủ
    if (state.pomodoroMode === "break") {
      state.drowsyStartTs = null;
      state.episodeLogged = false;
      state.isYawningNow = false;
      deactivateAlert();
      el.drowsyTimerText.textContent = "Đang nghỉ giải lao";
      el.statePill.textContent = "☕ Nghỉ giải lao";
      el.statePill.className =
        "px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-500/40";

      const eyeInfo = res.face_detected ? describeEyes(ear) : { text: "—", tone: "neutral" };
      updateLiveStats({
        modelTag: "Break",
        statusText: "Pomodoro Break — Alerts paused",
        statusTone: "success",
        eyeText: eyeInfo.text,
        eyeTone: eyeInfo.tone,
        alertText: "Paused (Break)",
        alertTone: "neutral",
      });
      return;
    }

    if (!res.face_detected) {
      state.drowsyStartTs = null;
      state.episodeLogged = false;
      updateYawnDetector(false, mar);
      deactivateAlert();
      el.drowsyTimerText.textContent = "Không thấy khuôn mặt";
      el.statePill.textContent = "Không thấy mặt";
      el.statePill.className =
        "px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-slate-800 text-amber-300 border border-amber-500/40";

      updateLiveStats({
        modelTag: modelName,
        statusText: "No face — move closer to camera",
        statusTone: "neutral",
        eyeText: "—",
        eyeTone: "neutral",
        alertText: "None",
        alertTone: "neutral",
      });
      return;
    }

    updateYawnDetector(true, mar);
    const eyeInfo = describeEyes(ear);

    state.totalValidFrames += 1;
    const isDrowsyNow = res.model_ready && prob >= DROWSY_THRESHOLD;
    if (!isDrowsyNow) {
      state.focusedFrames += 1;
    }
    renderFocusStats();

    if (isDrowsyNow) {
      if (state.drowsyStartTs === null) {
        state.drowsyStartTs = Date.now();
        state.episodeLogged = false;
      }
      const elapsedSec = (Date.now() - state.drowsyStartTs) / 1000;
      el.drowsyTimerText.textContent = `Buồn ngủ liên tục: ${elapsedSec.toFixed(1)}s`;

      if (elapsedSec >= state.alertThresholdSec) {
        activateAlert();
        el.statePill.textContent = "⚠️ NGỦ GẬT";
        el.statePill.className =
          "px-2.5 py-0.5 rounded-full text-[11px] font-bold bg-rose-600 text-white border border-rose-400";

        if (!state.episodeLogged) {
          state.episodeLogged = true;
          state.drowsyCount += 1;
          addDrowsyLog({
            time: new Date().toLocaleTimeString("vi-VN", { hour12: false }),
            model: modelName,
            prob,
            ear,
            mar,
          });
          renderFocusStats();
        }

        const now = Date.now();
        if (now - state.lastAlarmTs >= ALARM_REPEAT_MS) {
          state.lastAlarmTs = now;
          playWakeUpChime();
        }

        sendBrowserNotification(
          "Cảnh báo buồn ngủ!",
          "Cảnh báo buồn ngủ! Hãy tập trung học tập."
        );

        updateLiveStats({
          modelTag: modelName,
          statusText: `DROWSY (${(prob * 100).toFixed(1)}% · ${elapsedSec.toFixed(1)}s)`,
          statusTone: "danger",
          eyeText: eyeInfo.text,
          eyeTone: eyeInfo.tone,
          alertText: "DROWSINESS ALERT!",
          alertTone: "danger",
        });
      } else {
        el.statePill.textContent = `Buồn ngủ (${elapsedSec.toFixed(1)}s)`;
        el.statePill.className =
          "px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-amber-500/20 text-amber-300 border border-amber-500/40";

        updateLiveStats({
          modelTag: modelName,
          statusText: `Drowsy signs (${(prob * 100).toFixed(1)}% · ${elapsedSec.toFixed(1)}s)`,
          statusTone: "warning",
          eyeText: eyeInfo.text,
          eyeTone: eyeInfo.tone,
          alertText: state.isYawningNow ? `Yawning (${mar.toFixed(2)})` : "Warning — Eyes heavy",
          alertTone: "warning",
        });
      }
    } else {
      state.drowsyStartTs = null;
      state.episodeLogged = false;
      deactivateAlert();
      el.drowsyTimerText.textContent = "Buồn ngủ liên tục: 0.0s";
      el.statePill.textContent = res.model_ready ? "✅ Tỉnh táo" : "👀 Theo dõi EAR/MAR";
      el.statePill.className =
        "px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-500/40";

      updateLiveStats({
        modelTag: modelName,
        statusText: res.model_ready
          ? `Alert & Focused (${(prob * 100).toFixed(1)}% drowsy)`
          : "Tracking EAR/MAR (Chưa có file model)",
        statusTone: res.model_ready ? "success" : "neutral",
        eyeText: eyeInfo.text,
        eyeTone: eyeInfo.tone,
        alertText: state.isYawningNow ? `Yawning (${mar.toFixed(2)})` : "None",
        alertTone: state.isYawningNow ? "warning" : "neutral",
      });
    }
  }

  function activateAlert() {
    state.isAlertActive = true;
    el.screenAlertOverlay.classList.remove("hidden");
    el.drowsyBanner.classList.remove("hidden");
  }

  function deactivateAlert() {
    state.isAlertActive = false;
    el.screenAlertOverlay.classList.add("hidden");
    el.drowsyBanner.classList.add("hidden");
  }

  function updateFocusBar(focusPct, faceDetected) {
    if (!faceDetected) {
      el.focusPercentText.textContent = "--%";
      el.focusPercentText.className = "font-bold text-slate-400";
      el.focusBarFill.style.width = "0%";
      return;
    }

    el.focusPercentText.textContent = `${focusPct}%`;
    el.focusBarFill.style.width = `${focusPct}%`;

    if (focusPct >= 65) {
      el.focusPercentText.className = "font-bold text-emerald-400";
      el.focusBarFill.className =
        "h-full bg-gradient-to-r from-emerald-500 to-cyan-400 transition-all duration-150";
    } else if (focusPct >= 45) {
      el.focusPercentText.className = "font-bold text-amber-400";
      el.focusBarFill.className =
        "h-full bg-gradient-to-r from-amber-500 to-yellow-400 transition-all duration-150";
    } else {
      el.focusPercentText.className = "font-bold text-rose-400";
      el.focusBarFill.className =
        "h-full bg-gradient-to-r from-rose-600 to-orange-500 transition-all duration-150";
    }
  }

  function clearOverlayCanvas() {
    const ctx = el.overlayCanvas.getContext("2d");
    ctx.clearRect(0, 0, el.overlayCanvas.width, el.overlayCanvas.height);
  }

  function drawFaceOverlay(normBbox, faceDetected, isDrowsy) {
    const canvas = el.overlayCanvas;
    const video = el.webcamVideo;
    const rect = canvas.getBoundingClientRect();
    if (canvas.width !== Math.round(rect.width) || canvas.height !== Math.round(rect.height)) {
      canvas.width = Math.round(rect.width);
      canvas.height = Math.round(rect.height);
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!faceDetected || !normBbox || !video.videoWidth || !video.videoHeight) return;

    // Tính vùng hiển thị thực tế của object-contain để khung bbox luôn bám sát mặt
    const videoAspect = video.videoWidth / video.videoHeight;
    const canvasAspect = canvas.width / canvas.height;
    let drawW = canvas.width;
    let drawH = canvas.height;
    let offsetX = 0;
    let offsetY = 0;

    if (videoAspect > canvasAspect) {
      drawH = canvas.width / videoAspect;
      offsetY = (canvas.height - drawH) / 2;
    } else {
      drawW = canvas.height * videoAspect;
      offsetX = (canvas.width - drawW) / 2;
    }

    const [nx1, ny1, nx2, ny2] = normBbox;
    const x1 = offsetX + (1 - nx2) * drawW;
    const x2 = offsetX + (1 - nx1) * drawW;
    const y1 = offsetY + ny1 * drawH;
    const y2 = offsetY + ny2 * drawH;

    ctx.strokeStyle = isDrowsy ? "#f43f5e" : "#10b981";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.roundRect(x1, y1, x2 - x1, y2 - y1, 12);
    ctx.stroke();
  }

  // ===========================================================================
  // 6. ĐỒNG HỒ POMODORO (TÙY CHỈNH THỜI GIAN + TỰ THU GỌN KHI BẮT ĐẦU / MỞ KHI HẾT)
  // ===========================================================================
  function formatMMSS(sec) {
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  function updatePomodoroDisplays() {
    const formatted = formatMMSS(state.pomodoroRemainingSec);
    el.pomodoroDisplay.textContent = formatted;
    el.pomodoroCompactDisplay.textContent = formatted;
  }

  function setPomodoroCollapsed(collapsed) {
    state.pomodoroCollapsed = collapsed;
    if (collapsed) {
      el.pomodoroFullBody.classList.add("hidden");
      el.pomodoroCompactBar.classList.remove("hidden");
    } else {
      el.pomodoroCompactBar.classList.add("hidden");
      el.pomodoroFullBody.classList.remove("hidden");
    }
  }

  function syncPomodoroButtons() {
    if (state.pomodoroRunning) {
      el.btnPomodoroStartPause.textContent = "⏸ Tạm dừng";
      el.btnPomodoroCompactToggle.textContent = "⏸";
      el.btnPomodoroCompactToggle.className =
        "px-2.5 py-1 rounded-lg bg-amber-600/90 hover:bg-amber-500 text-white text-xs font-semibold transition";
      el.pomodoroCompactStatus.textContent =
        state.pomodoroMode === "study" ? "Đang tập trung..." : "Đang nghỉ giải lao...";
    } else {
      const fullDur =
        state.pomodoroMode === "study" ? state.studyDurationSec : state.breakDurationSec;
      const isMidway = state.pomodoroRemainingSec < fullDur && state.pomodoroRemainingSec > 0;
      el.btnPomodoroStartPause.textContent = isMidway ? "▶ Tiếp tục" : "▶ Bắt đầu Pomodoro";
      el.btnPomodoroCompactToggle.textContent = "▶";
      el.btnPomodoroCompactToggle.className =
        "px-2.5 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold transition";
      el.pomodoroCompactStatus.textContent = "Đã tạm dừng";
    }
  }

  function highlightActiveStudyPreset(minutes) {
    el.presetButtons.forEach((btn) => {
      const val = Number(btn.dataset.studyMin);
      if (val === minutes) {
        btn.className =
          "preset-btn px-2 py-0.5 rounded-md bg-indigo-500/25 border border-indigo-500/60 text-indigo-200 font-semibold transition";
      } else {
        btn.className =
          "preset-btn px-2 py-0.5 rounded-md bg-slate-800 border border-slate-700 text-slate-300 hover:border-indigo-500 transition";
      }
    });
  }

  function applyCustomDurations() {
    const studyMin = Math.max(1, Math.min(180, parseInt(el.inputStudyMinutes.value, 10) || 25));
    const breakMin = Math.max(1, Math.min(60, parseInt(el.inputBreakMinutes.value, 10) || 5));
    el.inputStudyMinutes.value = String(studyMin);
    el.inputBreakMinutes.value = String(breakMin);

    state.studyDurationSec = studyMin * 60;
    state.breakDurationSec = breakMin * 60;
    highlightActiveStudyPreset(studyMin);

    if (!state.pomodoroRunning) {
      state.pomodoroRemainingSec =
        state.pomodoroMode === "study" ? state.studyDurationSec : state.breakDurationSec;
      updatePomodoroDisplays();
      syncPomodoroButtons();
    }
  }

  function setPomodoroMode(mode, customHintHtml = null) {
    state.pomodoroMode = mode;
    state.pomodoroRemainingSec =
      mode === "study" ? state.studyDurationSec : state.breakDurationSec;

    if (mode === "study") {
      el.pomodoroModeBadge.textContent = "📚 Đang học tập";
      el.pomodoroModeBadge.className =
        "px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-indigo-500/20 text-indigo-300 border border-indigo-500/30";
      el.pomodoroCompactBadge.textContent = "📚 Học";
      el.pomodoroCompactBadge.className =
        "px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 shrink-0";
      el.pomodoroHint.innerHTML =
        customHintHtml ||
        'Cảnh báo buồn ngủ đang <span class="text-emerald-400 font-semibold">hoạt động</span>';
      el.breakOverlayBanner.classList.add("hidden");

      el.btnModeStudy.className =
        "px-3 py-1 rounded-lg bg-indigo-500/20 border border-indigo-500/40 text-indigo-300 font-medium transition";
      el.btnModeBreak.className =
        "px-3 py-1 rounded-lg bg-slate-800/80 border border-slate-700 text-slate-400 hover:text-slate-200 font-medium transition";
    } else {
      el.pomodoroModeBadge.textContent = "☕ Nghỉ giải lao";
      el.pomodoroModeBadge.className =
        "px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30";
      el.pomodoroCompactBadge.textContent = "☕ Nghỉ";
      el.pomodoroCompactBadge.className =
        "px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 shrink-0";
      el.pomodoroHint.innerHTML =
        customHintHtml ||
        'Đã <span class="text-amber-300 font-semibold">tự động tạm tắt</span> cảnh báo buồn ngủ';
      el.breakOverlayBanner.classList.remove("hidden");

      deactivateAlert();
      state.drowsyStartTs = null;

      el.btnModeBreak.className =
        "px-3 py-1 rounded-lg bg-emerald-500/20 border border-emerald-500/40 text-emerald-300 font-medium transition";
      el.btnModeStudy.className =
        "px-3 py-1 rounded-lg bg-slate-800/80 border border-slate-700 text-slate-400 hover:text-slate-200 font-medium transition";
    }

    updatePomodoroDisplays();
    syncPomodoroButtons();
  }

  function stopPomodoroInterval() {
    if (state.pomodoroTimer) {
      clearInterval(state.pomodoroTimer);
      state.pomodoroTimer = null;
    }
    state.pomodoroRunning = false;
  }

  function togglePomodoro() {
    ensureAudioContext();
    if (state.pomodoroRunning) {
      stopPomodoroInterval();
      syncPomodoroButtons();
    } else {
      applyCustomDurations();
      state.pomodoroRunning = true;
      // Tự động thu gọn giao diện Pomodoro khi bấm Bắt đầu để tối ưu thao tác
      setPomodoroCollapsed(true);
      syncPomodoroButtons();

      state.pomodoroTimer = setInterval(() => {
        if (state.pomodoroRemainingSec > 0) {
          state.pomodoroRemainingSec -= 1;
          updatePomodoroDisplays();
        } else {
          // Hết giờ: dừng timer, phát chuông, chuyển phiên và TỰ ĐỘNG HIỆN ĐẦY ĐỦ GIAO DIỆN POMODORO
          stopPomodoroInterval();
          playPomodoroBell();

          const finishedMode = state.pomodoroMode;
          const nextMode = finishedMode === "study" ? "break" : "study";
          const finishHint =
            finishedMode === "study"
              ? '<span class="text-emerald-400 font-semibold">🎉 Hết giờ tập trung! Bấm Bắt đầu để nghỉ giải lao.</span>'
              : '<span class="text-indigo-300 font-semibold">🔔 Hết giờ nghỉ! Chọn thời gian và bắt đầu phiên học mới.</span>';

          setPomodoroMode(nextMode, finishHint);
          setPomodoroCollapsed(false);

          sendBrowserNotification(
            nextMode === "break" ? "Hoàn thành phiên học!" : "Hết giờ nghỉ giải lao!",
            nextMode === "break"
              ? `Bạn đã tập trung trọn vẹn ${Math.round(state.studyDurationSec / 60)} phút. Nghỉ ngơi nhé!`
              : "Sẵn sàng quay lại phiên tập trung tiếp theo!",
            true
          );
        }
      }, 1000);
    }
  }

  function resetPomodoro() {
    stopPomodoroInterval();
    applyCustomDurations();
    setPomodoroMode(state.pomodoroMode);
    // Mở rộng lại để người dùng dễ điều chỉnh thời gian mới
    setPomodoroCollapsed(false);
  }

  // ===========================================================================
  // 7. THỐNG KÊ PHIÊN HỌC & NHẬT KÝ MẤT TẬP TRUNG
  // ===========================================================================
  function formatHHMMSS(totalSec) {
    const h = Math.floor(totalSec / 3600);
    const m = Math.floor((totalSec % 3600) / 60);
    const s = totalSec % 60;
    return [h, m, s].map((v) => String(v).padStart(2, "0")).join(":");
  }

  function startStudyTimer() {
    if (state.statsTimer) return;
    state.statsTimer = setInterval(() => {
      if (state.isRunning && state.pomodoroMode === "study") {
        state.studySeconds += 1;
        el.statStudyTime.textContent = formatHHMMSS(state.studySeconds);
      }
    }, 1000);
  }

  function stopStudyTimer() {
    if (state.statsTimer) {
      clearInterval(state.statsTimer);
      state.statsTimer = null;
    }
  }

  function renderFocusStats() {
    el.statStudyTime.textContent = formatHHMMSS(state.studySeconds);
    const rate =
      state.totalValidFrames > 0
        ? Math.round((state.focusedFrames / state.totalValidFrames) * 100)
        : 100;
    el.statFocusRate.textContent = `${rate}%`;
    el.statDrowsyCount.textContent = String(state.drowsyCount);
    el.logCountBadge.textContent = `${state.logs.length} sự kiện`;
    el.liveTotalAlerts.textContent = String(state.drowsyCount);
    el.liveYawnsDetected.textContent = String(state.yawnCount);
  }

  function addDrowsyLog(entry) {
    state.logs.unshift(entry);
    el.drowsyLogBody.innerHTML = "";

    state.logs.slice(0, 50).forEach((item) => {
      const tr = document.createElement("tr");
      tr.className = "hover:bg-slate-900/70";
      tr.innerHTML = `
        <td class="px-3 py-1.5 font-mono text-rose-300">${item.time}</td>
        <td class="px-3 py-1.5 text-slate-200">${item.model}</td>
        <td class="px-3 py-1.5 font-semibold text-rose-400">${(item.prob * 100).toFixed(0)}%</td>
        <td class="px-3 py-1.5 font-mono text-slate-400">${item.ear.toFixed(2)} / ${item.mar.toFixed(2)}</td>
      `;
      el.drowsyLogBody.appendChild(tr);
    });
  }

  function resetStats() {
    state.studySeconds = 0;
    state.focusedFrames = 0;
    state.totalValidFrames = 0;
    state.drowsyCount = 0;
    state.yawnCount = 0;
    state.yawnStartTs = null;
    state.yawnEpisodeCounted = false;
    state.isYawningNow = false;
    state.logs = [];
    el.drowsyLogBody.innerHTML = `
      <tr>
        <td colspan="4" class="px-3 py-5 text-center text-slate-500 text-xs">
          Chưa ghi nhận lần mất tập trung nào. Giữ vững phong độ nhé!
        </td>
      </tr>
    `;
    renderFocusStats();
  }

  // ===========================================================================
  // 8. GẮN SỰ KIỆN GIAO DIỆN & KHỞI CHẠY
  // ===========================================================================
  el.btnToggleDetect.addEventListener("click", () => {
    if (state.isRunning) {
      stopDetection();
    } else {
      startDetection();
    }
  });

  el.btnReloadModels.addEventListener("click", () => loadModelsCatalog(true));

  el.btnToggleSound.addEventListener("click", () => {
    state.soundEnabled = !state.soundEnabled;
    if (state.soundEnabled) {
      el.btnToggleSound.textContent = "🔊 Bật";
      el.btnToggleSound.className =
        "px-3 py-2 rounded-xl bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/40 text-emerald-300 font-medium text-xs sm:text-sm transition";
    } else {
      el.btnToggleSound.textContent = "🔇 Tắt";
      el.btnToggleSound.className =
        "px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-400 font-medium text-xs sm:text-sm transition";
    }
  });

  el.alertDelaySlider.addEventListener("input", (e) => {
    state.alertThresholdSec = parseFloat(e.target.value);
    el.alertDelayValue.textContent = `${state.alertThresholdSec.toFixed(1)}s`;
  });

  el.btnTestAlarm.addEventListener("click", () => {
    playWakeUpChime();
  });

  // Sự kiện Pomodoro (Full, Compact, Preset & Custom Input)
  el.btnPomodoroStartPause.addEventListener("click", togglePomodoro);
  el.btnPomodoroCompactToggle.addEventListener("click", togglePomodoro);
  el.btnPomodoroReset.addEventListener("click", resetPomodoro);
  el.btnPomodoroCompactReset.addEventListener("click", resetPomodoro);
  el.btnPomodoroCollapse.addEventListener("click", () => setPomodoroCollapsed(true));
  el.btnPomodoroExpand.addEventListener("click", () => setPomodoroCollapsed(false));

  el.btnModeStudy.addEventListener("click", () => {
    stopPomodoroInterval();
    setPomodoroMode("study");
  });
  el.btnModeBreak.addEventListener("click", () => {
    stopPomodoroInterval();
    setPomodoroMode("break");
  });

  el.presetButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      el.inputStudyMinutes.value = btn.dataset.studyMin;
      stopPomodoroInterval();
      applyCustomDurations();
      setPomodoroMode("study");
    });
  });

  el.inputStudyMinutes.addEventListener("change", () => {
    stopPomodoroInterval();
    applyCustomDurations();
  });
  el.inputBreakMinutes.addEventListener("change", () => {
    stopPomodoroInterval();
    applyCustomDurations();
  });

  el.btnResetStats.addEventListener("click", resetStats);

  // Khởi tạo trạng thái ban đầu
  updateNotificationBadge();
  applyCustomDurations();
  setPomodoroMode("study");
  setPomodoroCollapsed(false);
  renderFocusStats();
  loadModelsCatalog(false);
})();
