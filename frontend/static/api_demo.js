/**
 * Logic giao diện tối giản kiểu Hugging Face Space cho Project 2:
 * - Tab 1: Phân tích ảnh mẫu qua POST /api/v1/predict/image & /predict/compare
 * - Tab 3: Mô phỏng chỉ số qua POST /api/v1/predict/features
 * - Header tối giản với cấu hình Backend API thu gọn.
 */

(() => {
  const api = window.ApiClient;

  const headerEl = {
    btnToggleApiSettings: document.getElementById("btnToggleApiSettings"),
    apiSettingsBar: document.getElementById("apiSettingsBar"),
    apiBaseUrlInput: document.getElementById("apiBaseUrlInput"),
    btnConnectApi: document.getElementById("btnConnectApi"),
    btnGlobalReload: document.getElementById("btnGlobalReload"),
    linkSwaggerDocs: document.getElementById("linkSwaggerDocs"),
    apiStatusDot: document.getElementById("apiStatusDot"),
    apiStatusText: document.getElementById("apiStatusText"),
    tabButtons: document.querySelectorAll("[data-tab-target]"),
    tabPanels: document.querySelectorAll("[data-tab-panel]"),
  };

  const imgEl = {
    dropZone: document.getElementById("imageDropZone"),
    fileInput: document.getElementById("sampleImageInput"),
    btnOpenSnapCam: document.getElementById("btnOpenSnapCam"),
    snapModal: document.getElementById("snapCamModal"),
    snapVideo: document.getElementById("snapCamVideo"),
    btnTakeSnap: document.getElementById("btnTakeSnap"),
    btnCloseSnap: document.getElementById("btnCloseSnap"),

    previewContainer: document.getElementById("imagePreviewContainer"),
    previewImg: document.getElementById("samplePreviewImg"),
    previewCanvas: document.getElementById("sampleOverlayCanvas"),
    previewEmpty: document.getElementById("imagePreviewEmpty"),

    modelSelect: document.getElementById("demoModelSelect"),
    thresholdSlider: document.getElementById("demoThresholdSlider"),
    thresholdValue: document.getElementById("demoThresholdValue"),
    fallbackCheckbox: document.getElementById("demoFallbackCheckbox"),
    btnPredict: document.getElementById("btnRunImagePredict"),
    btnClear: document.getElementById("btnClearImageSample"),

    resultEmpty: document.getElementById("imageResultEmpty"),
    resultSingleBox: document.getElementById("imageResultSingle"),
    resultCompareBox: document.getElementById("imageResultCompare"),
    verdictBadge: document.getElementById("demoVerdictBadge"),
    latencyTag: document.getElementById("demoLatencyTag"),
    barDrowsyFill: document.getElementById("demoBarDrowsy"),
    barDrowsyText: document.getElementById("demoBarDrowsyText"),
    barAlertFill: document.getElementById("demoBarAlert"),
    barAlertText: document.getElementById("demoBarAlertText"),
    warningBox: document.getElementById("demoWarningBox"),

    metricsRow: document.getElementById("demoMetricsRow"),
    metricEar: document.getElementById("demoMetricEar"),
    metricMar: document.getElementById("demoMetricMar"),
    metricPitch: document.getElementById("demoMetricPitch"),

    compareConsensus: document.getElementById("compareConsensusText"),
    compareCards: document.getElementById("compareCardsGrid"),

    jsonOutput: document.getElementById("demoJsonOutput"),
    btnCopyJson: document.getElementById("btnCopyDemoJson"),
  };

  const tabEl = {
    earLeft: document.getElementById("simEarLeft"),
    earRight: document.getElementById("simEarRight"),
    mar: document.getElementById("simMar"),
    pitch: document.getElementById("simPitch"),
    valEarLeft: document.getElementById("valSimEarLeft"),
    valEarRight: document.getElementById("valSimEarRight"),
    valMar: document.getElementById("valSimMar"),
    valPitch: document.getElementById("valSimPitch"),
    presetButtons: document.querySelectorAll("[data-sim-preset]"),

    verdictBadge: document.getElementById("simVerdictBadge"),
    modeTag: document.getElementById("simModeTag"),
    latencyTag: document.getElementById("simLatencyTag"),
    barDrowsy: document.getElementById("simBarDrowsy"),
    barDrowsyText: document.getElementById("simBarDrowsyText"),
    barAlert: document.getElementById("simBarAlert"),
    barAlertText: document.getElementById("simBarAlertText"),
    warningBox: document.getElementById("simWarningBox"),
    reqJsonPre: document.getElementById("simRequestJson"),
    resJsonPre: document.getElementById("simResponseJson"),
  };

  let selectedFile = null;
  let previewObjectUrl = null;
  let snapStream = null;
  let simTimer = null;

  // ===========================================================================
  // HEADER & TABS
  // ===========================================================================
  function switchTab(name) {
    headerEl.tabButtons.forEach((btn) => {
      const active = btn.dataset.tabTarget === name;
      btn.className = active
        ? "px-4 py-1.5 rounded-lg text-xs sm:text-sm font-semibold bg-indigo-600 text-white transition"
        : "px-4 py-1.5 rounded-lg text-xs sm:text-sm font-medium text-slate-400 hover:text-white transition";
    });
    headerEl.tabPanels.forEach((panel) => {
      panel.classList.toggle("hidden", panel.dataset.tabPanel !== name);
    });
  }

  headerEl.tabButtons.forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tabTarget)));
  headerEl.btnToggleApiSettings.addEventListener("click", () => headerEl.apiSettingsBar.classList.toggle("hidden"));

  api.subscribe(({ baseUrl, health, catalog }) => {
    headerEl.apiBaseUrlInput.value = baseUrl;
    headerEl.linkSwaggerDocs.href = `${baseUrl}/docs`;

    if (health) {
      headerEl.apiStatusDot.className = "w-2 h-2 rounded-full bg-emerald-400";
      headerEl.apiStatusText.textContent = `API Online (${health.loaded_models_count ?? 0}/3)`;
    } else {
      headerEl.apiStatusDot.className = "w-2 h-2 rounded-full bg-rose-500";
      headerEl.apiStatusText.textContent = "API Offline";
    }

    if (catalog && Array.isArray(catalog.models)) {
      const prev = imgEl.modelSelect.value;
      imgEl.modelSelect.innerHTML = "";

      const autoOpt = document.createElement("option");
      autoOpt.value = "";
      autoOpt.textContent = catalog.default_model_id
        ? `Tự động (${catalog.default_model_id.toUpperCase()})`
        : "Tự động (EAR/MAR khi chưa có trọng số)";
      imgEl.modelSelect.appendChild(autoOpt);

      catalog.models.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = m.available ? m.short_name : `${m.short_name} (${m.status})`;
        imgEl.modelSelect.appendChild(opt);
      });

      const cmpOpt = document.createElement("option");
      cmpOpt.value = "compare";
      cmpOpt.textContent = "⚡ So sánh cả 3 mô hình";
      imgEl.modelSelect.appendChild(cmpOpt);

      if (prev && Array.from(imgEl.modelSelect.options).some((o) => o.value === prev)) {
        imgEl.modelSelect.value = prev;
      }
    }
  });

  headerEl.btnConnectApi.addEventListener("click", async () => {
    api.setBaseUrl(headerEl.apiBaseUrlInput.value);
    await api.refreshBackendStatus(false);
  });
  headerEl.btnGlobalReload.addEventListener("click", () => api.refreshBackendStatus(true));

  // ===========================================================================
  // TAB 1 — PHÂN TÍCH ẢNH
  // ===========================================================================
  function clearSampleOverlay() {
    imgEl.previewCanvas.getContext("2d").clearRect(0, 0, imgEl.previewCanvas.width, imgEl.previewCanvas.height);
  }

  function setSampleImageFile(file) {
    if (!file) return;
    selectedFile = file;
    if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = URL.createObjectURL(file);
    imgEl.previewImg.src = previewObjectUrl;
    imgEl.previewImg.classList.remove("hidden");
    imgEl.previewEmpty.classList.add("hidden");
    clearSampleOverlay();
  }

  function drawSampleBbox(normBbox, isDrowsy) {
    const img = imgEl.previewImg;
    const canvas = imgEl.previewCanvas;
    if (!img || !normBbox || !img.naturalWidth) {
      clearSampleOverlay();
      return;
    }
    const rect = img.getBoundingClientRect();
    const cRect = imgEl.previewContainer.getBoundingClientRect();
    canvas.width = Math.round(cRect.width);
    canvas.height = Math.round(cRect.height);

    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const [nx1, ny1, nx2, ny2] = normBbox;
    ctx.strokeStyle = isDrowsy ? "#f43f5e" : "#10b981";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.roundRect(
      rect.left - cRect.left + nx1 * rect.width,
      rect.top - cRect.top + ny1 * rect.height,
      (nx2 - nx1) * rect.width,
      (ny2 - ny1) * rect.height,
      10
    );
    ctx.stroke();
  }

  function renderMetrics(metrics) {
    if (!metrics) return;
    imgEl.metricsRow.classList.remove("hidden");
    imgEl.metricEar.textContent = Number(metrics.ear_avg ?? 0).toFixed(3);
    imgEl.metricMar.textContent = Number(metrics.mar ?? 0).toFixed(3);
    imgEl.metricPitch.textContent = `${Number(metrics.pitch ?? 0).toFixed(1)}°`;
  }

  async function runImagePredict() {
    if (!selectedFile) {
      alert("Vui lòng chọn hoặc chụp một ảnh khuôn mặt trước.");
      return;
    }
    const mode = imgEl.modelSelect.value;
    const fd = new FormData();
    fd.append("file", selectedFile);
    fd.append("threshold", String(Number(imgEl.thresholdSlider.value)));

    let endpoint = "/api/v1/predict/image";
    if (mode === "compare") {
      endpoint = "/api/v1/predict/compare";
    } else {
      if (mode) fd.append("model_id", mode);
      fd.append("allow_heuristic_fallback", imgEl.fallbackCheckbox.checked ? "true" : "false");
    }

    imgEl.btnPredict.disabled = true;
    imgEl.btnPredict.textContent = "Đang phân tích...";

    try {
      const res = await api.apiFetch(endpoint, { method: "POST", body: fd });
      imgEl.resultEmpty.classList.add("hidden");
      imgEl.jsonOutput.textContent = JSON.stringify(res, null, 2);

      if (res.warning) {
        imgEl.warningBox.textContent = res.warning;
        imgEl.warningBox.classList.remove("hidden");
      } else {
        imgEl.warningBox.classList.add("hidden");
      }

      if (mode === "compare") {
        imgEl.resultSingleBox.classList.add("hidden");
        imgEl.resultCompareBox.classList.remove("hidden");
        imgEl.compareConsensus.textContent = res.consensus_label;
        imgEl.compareCards.innerHTML = (res.results || [])
          .map(
            (r) => `
          <div class="flex items-center justify-between rounded-xl bg-slate-950 border border-slate-800 px-3 py-2 text-xs">
            <span class="font-semibold text-slate-200">${r.model_id.toUpperCase()}</span>
            <span class="text-slate-400">${r.drowsy_prob !== null && r.drowsy_prob !== undefined ? `P(Ngủ) ${(r.drowsy_prob * 100).toFixed(1)}%` : r.status}</span>
          </div>`
          )
          .join("");
        renderMetrics(res.metrics);
        drawSampleBbox(res.metrics?.bbox, (res.results || []).some((r) => r.prediction_class === 1));
      } else {
        imgEl.resultCompareBox.classList.add("hidden");
        imgEl.resultSingleBox.classList.remove("hidden");

        const isDrowsy = res.prediction_class === 1;
        const dp = (Number(res.drowsy_prob ?? 0) * 100).toFixed(1);
        const ap = (Number(res.alert_prob ?? 0) * 100).toFixed(1);

        imgEl.verdictBadge.textContent = res.prediction_label;
        imgEl.verdictBadge.className = !res.face_detected
          ? "px-3.5 py-1.5 rounded-full text-sm font-bold bg-slate-800 text-amber-300"
          : isDrowsy
          ? "px-3.5 py-1.5 rounded-full text-sm font-bold bg-rose-600 text-white"
          : "px-3.5 py-1.5 rounded-full text-sm font-bold bg-emerald-600 text-white";
        imgEl.latencyTag.textContent = `${Number(res.latency_ms ?? 0).toFixed(1)} ms`;
        imgEl.barDrowsyFill.style.width = `${dp}%`;
        imgEl.barDrowsyText.textContent = `${dp}%`;
        imgEl.barAlertFill.style.width = `${ap}%`;
        imgEl.barAlertText.textContent = `${ap}%`;
        renderMetrics(res.metrics);
        drawSampleBbox(res.metrics?.bbox, isDrowsy);
      }
    } catch (err) {
      imgEl.warningBox.textContent = `Lỗi kết nối API: ${err.message}`;
      imgEl.warningBox.classList.remove("hidden");
    } finally {
      imgEl.btnPredict.disabled = false;
      imgEl.btnPredict.textContent = "Phân tích buồn ngủ";
    }
  }

  imgEl.dropZone.addEventListener("click", () => imgEl.fileInput.click());
  imgEl.fileInput.addEventListener("change", (e) => e.target.files?.[0] && setSampleImageFile(e.target.files[0]));
  imgEl.dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    imgEl.dropZone.classList.add("border-indigo-400");
  });
  imgEl.dropZone.addEventListener("dragleave", () => imgEl.dropZone.classList.remove("border-indigo-400"));
  imgEl.dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    imgEl.dropZone.classList.remove("border-indigo-400");
    if (e.dataTransfer.files?.[0]) setSampleImageFile(e.dataTransfer.files[0]);
  });

  imgEl.thresholdSlider.addEventListener("input", () => {
    imgEl.thresholdValue.textContent = Number(imgEl.thresholdSlider.value).toFixed(2);
  });
  imgEl.btnPredict.addEventListener("click", runImagePredict);
  imgEl.btnClear.addEventListener("click", () => {
    selectedFile = null;
    imgEl.fileInput.value = "";
    imgEl.previewImg.classList.add("hidden");
    imgEl.previewEmpty.classList.remove("hidden");
    clearSampleOverlay();
    imgEl.resultSingleBox.classList.add("hidden");
    imgEl.resultCompareBox.classList.add("hidden");
    imgEl.metricsRow.classList.add("hidden");
    imgEl.warningBox.classList.add("hidden");
    imgEl.resultEmpty.classList.remove("hidden");
    imgEl.jsonOutput.textContent = "// Chưa có dữ liệu";
  });

  imgEl.btnCopyJson.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(imgEl.jsonOutput.textContent);
      imgEl.btnCopyJson.textContent = "Đã chép ✓";
      setTimeout(() => (imgEl.btnCopyJson.textContent = "Copy JSON"), 1200);
    } catch (_) {}
  });

  async function closeSnapModal() {
    if (snapStream) {
      snapStream.getTracks().forEach((t) => t.stop());
      snapStream = null;
    }
    imgEl.snapVideo.srcObject = null;
    imgEl.snapModal.classList.add("hidden");
  }

  imgEl.btnOpenSnapCam.addEventListener("click", async () => {
    try {
      snapStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
      imgEl.snapVideo.srcObject = snapStream;
      imgEl.snapModal.classList.remove("hidden");
    } catch (err) {
      alert(`Không mở được webcam: ${err.message}`);
    }
  });
  imgEl.btnCloseSnap.addEventListener("click", closeSnapModal);
  imgEl.btnTakeSnap.addEventListener("click", () => {
    const v = imgEl.snapVideo;
    if (!v.videoWidth) return;
    const c = document.createElement("canvas");
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext("2d").drawImage(v, 0, 0);
    c.toBlob((blob) => {
      if (blob) setSampleImageFile(new File([blob], "webcam_sample.jpg", { type: "image/jpeg" }));
      closeSnapModal();
    }, "image/jpeg", 0.9);
  });

  // ===========================================================================
  // TAB 3 — MÔ PHỎNG CHỈ SỐ (TABULAR API)
  // ===========================================================================
  const PRESETS = {
    alert: { l: 0.31, r: 0.32, m: 0.01, p: 1.5 },
    drowsy_eyes: { l: 0.14, r: 0.15, m: 0.02, p: 10.0 },
    yawning: { l: 0.21, r: 0.22, m: 0.28, p: 6.0 },
    head_nod: { l: 0.17, r: 0.16, m: 0.08, p: 28.0 },
  };

  async function runFeaturePredict() {
    const l = parseFloat(tabEl.earLeft.value);
    const r = parseFloat(tabEl.earRight.value);
    const m = parseFloat(tabEl.mar.value);
    const p = parseFloat(tabEl.pitch.value);
    tabEl.valEarLeft.textContent = l.toFixed(2);
    tabEl.valEarRight.textContent = r.toFixed(2);
    tabEl.valMar.textContent = m.toFixed(2);
    tabEl.valPitch.textContent = `${p.toFixed(1)}°`;

    const payload = {
      EAR_left: l,
      EAR_right: r,
      EAR_avg: Number(((l + r) / 2).toFixed(4)),
      MAR: m,
      Pitch: p,
      Yaw: 0.0,
      Roll: 0.0,
      threshold: 0.5,
      allow_heuristic_fallback: true,
    };
    tabEl.reqJsonPre.textContent = JSON.stringify(payload, null, 2);

    try {
      const res = await api.apiFetch("/api/v1/predict/features", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const isDrowsy = res.prediction_class === 1;
      const dp = (Number(res.drowsy_prob ?? 0) * 100).toFixed(1);
      const ap = (Number(res.alert_prob ?? 0) * 100).toFixed(1);

      tabEl.verdictBadge.textContent = res.prediction_label;
      tabEl.verdictBadge.className = isDrowsy
        ? "px-3.5 py-1.5 rounded-full text-sm font-bold bg-rose-600 text-white"
        : "px-3.5 py-1.5 rounded-full text-sm font-bold bg-emerald-600 text-white";
      tabEl.modeTag.textContent = res.inference_mode === "ml_model" ? "XGBoost" : "Heuristic EAR/MAR";
      tabEl.latencyTag.textContent = `${Number(res.latency_ms ?? 0).toFixed(1)} ms`;
      tabEl.barDrowsy.style.width = `${dp}%`;
      tabEl.barDrowsyText.textContent = `${dp}%`;
      tabEl.barAlert.style.width = `${ap}%`;
      tabEl.barAlertText.textContent = `${ap}%`;

      if (res.warning) {
        tabEl.warningBox.textContent = res.warning;
        tabEl.warningBox.classList.remove("hidden");
      } else {
        tabEl.warningBox.classList.add("hidden");
      }
      tabEl.resJsonPre.textContent = JSON.stringify(res, null, 2);
    } catch (err) {
      tabEl.warningBox.textContent = `Lỗi API: ${err.message}`;
      tabEl.warningBox.classList.remove("hidden");
    }
  }

  [tabEl.earLeft, tabEl.earRight, tabEl.mar, tabEl.pitch].forEach((input) =>
    input.addEventListener("input", () => {
      clearTimeout(simTimer);
      simTimer = setTimeout(runFeaturePredict, 150);
    })
  );
  tabEl.presetButtons.forEach((btn) =>
    btn.addEventListener("click", () => {
      const pr = PRESETS[btn.dataset.simPreset];
      if (!pr) return;
      tabEl.earLeft.value = String(pr.l);
      tabEl.earRight.value = String(pr.r);
      tabEl.mar.value = String(pr.m);
      tabEl.pitch.value = String(pr.p);
      runFeaturePredict();
    })
  );

  switchTab("image-demo");
  api.refreshBackendStatus(false).then(({ ok }) => {
    if (ok) runFeaturePredict();
  });
})();
