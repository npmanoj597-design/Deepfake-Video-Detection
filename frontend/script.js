/**
 * DeepGuard Frontend Controller (Stage 1)
 *
 * Responsibilities:
 * - Client-side SPA navigation across Home, Detect, Analysis, Results, and About views
 * - Live backend health check (GET /health)
 * - Drag-and-drop & browse video validation with local preview
 * - Real XMLHttpRequest upload with progress tracking (POST /upload)
 * - Honest handling of POST /analyze (displays real 501 Stage 1 status without fake scores)
 * - Ready-to-use results renderer for real backend predictions once Stages 2–5 are active
 */

(function () {
  "use strict";

  const ALLOWED_EXTENSIONS = new Set([".mp4", ".avi", ".mov"]);
  const VALID_VIEWS = new Set(["home", "detect", "analysis", "results", "about"]);

  const state = {
    maxUploadMb: 100,
    selectedFile: null,
    previewUrl: null,
    activeTask: null,
    isUploading: false,
  };

  // DOM References
  const dom = {
    navLinks: document.getElementById("navLinks"),
    navToggle: document.getElementById("navToggle"),
    navButtons: document.querySelectorAll(".nav-btn"),
    navTriggers: document.querySelectorAll("[data-nav]"),
    views: document.querySelectorAll(".view"),

    backendStatusDot: document.getElementById("backendStatusDot"),
    backendStatusText: document.getElementById("backendStatusText"),
    homeReadinessValue: document.getElementById("homeReadinessValue"),
    homeStageBadge: document.getElementById("homeStageBadge"),
    maxSizeTag: document.getElementById("maxSizeTag"),

    dropzone: document.getElementById("dropzone"),
    videoInput: document.getElementById("videoInput"),
    browseBtn: document.getElementById("browseBtn"),
    previewPanel: document.getElementById("previewPanel"),
    videoPreview: document.getElementById("videoPreview"),
    fileNameLabel: document.getElementById("fileNameLabel"),
    fileDetailsLabel: document.getElementById("fileDetailsLabel"),
    removeFileBtn: document.getElementById("removeFileBtn"),

    uploadProgressBlock: document.getElementById("uploadProgressBlock"),
    uploadProgressLabel: document.getElementById("uploadProgressLabel"),
    uploadProgressPercent: document.getElementById("uploadProgressPercent"),
    uploadProgressFill: document.getElementById("uploadProgressFill"),
    uploadErrorBox: document.getElementById("uploadErrorBox"),
    uploadSuccessBox: document.getElementById("uploadSuccessBox"),

    numFramesSelect: document.getElementById("numFramesSelect"),
    aggregationSelect: document.getElementById("aggregationSelect"),
    analyzeBtn: document.getElementById("analyzeBtn"),

    analysisTaskId: document.getElementById("analysisTaskId"),
    analysisOverallBadge: document.getElementById("analysisOverallBadge"),
    analysisNoticeBox: document.getElementById("analysisNoticeBox"),
    stagesList: document.getElementById("stagesList"),

    resultsEmptyState: document.getElementById("resultsEmptyState"),
    resultsEmptyMessage: document.getElementById("resultsEmptyMessage"),
    uploadedSummaryCard: document.getElementById("uploadedSummaryCard"),
    resTaskId: document.getElementById("resTaskId"),
    resFilename: document.getElementById("resFilename"),
    resFormat: document.getElementById("resFormat"),
    resFilesize: document.getElementById("resFilesize"),

    resultsDataPanel: document.getElementById("resultsDataPanel"),
    verdictCard: document.getElementById("verdictCard"),
    verdictLabel: document.getElementById("verdictLabel"),
    confidencePercent: document.getElementById("confidencePercent"),
    realProbText: document.getElementById("realProbText"),
    realProbBar: document.getElementById("realProbBar"),
    fakeProbText: document.getElementById("fakeProbText"),
    fakeProbBar: document.getElementById("fakeProbBar"),
    statFrames: document.getElementById("statFrames"),
    statFaces: document.getElementById("statFaces"),
    statTime: document.getElementById("statTime"),
    statAggregation: document.getElementById("statAggregation"),
    resultSummaryText: document.getElementById("resultSummaryText"),
  };

  // -------------------------------------------------------------------------
  // Formatting Utilities
  // -------------------------------------------------------------------------
  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
    const val = bytes / Math.pow(1024, idx);
    return `${val.toFixed(idx === 0 ? 0 : 2)} ${units[idx]}`;
  }

  function getFileExtension(name) {
    const dotIdx = name.lastIndexOf(".");
    return dotIdx >= 0 ? name.slice(dotIdx).toLowerCase() : "";
  }

  function hide(el) {
    el.classList.add("hidden");
  }

  function show(el) {
    el.classList.remove("hidden");
  }

  function setAlert(el, message) {
    if (!message) {
      el.textContent = "";
      hide(el);
      return;
    }
    el.textContent = message;
    show(el);
  }

  // -------------------------------------------------------------------------
  // Navigation
  // -------------------------------------------------------------------------
  function navigateTo(viewName, updateHash = true) {
    const target = VALID_VIEWS.has(viewName) ? viewName : "home";

    dom.views.forEach((section) => {
      section.classList.toggle("active", section.id === `view-${target}`);
    });

    dom.navButtons.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.nav === target);
    });

    // Close mobile menu after navigation
    dom.navLinks.classList.remove("open");
    dom.navToggle.setAttribute("aria-expanded", "false");

    if (updateHash && window.location.hash !== `#${target}`) {
      history.replaceState(null, "", `#${target}`);
    }

    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function initNavigation() {
    dom.navTriggers.forEach((el) => {
      el.addEventListener("click", (event) => {
        const target = el.dataset.nav;
        if (!target) return;
        event.preventDefault();
        navigateTo(target);
      });
    });

    dom.navToggle.addEventListener("click", () => {
      const isOpen = dom.navLinks.classList.toggle("open");
      dom.navToggle.setAttribute("aria-expanded", String(isOpen));
    });

    window.addEventListener("hashchange", () => {
      const hashView = window.location.hash.replace("#", "").toLowerCase();
      navigateTo(hashView || "home", false);
    });

    const initialHash = window.location.hash.replace("#", "").toLowerCase();
    if (VALID_VIEWS.has(initialHash)) {
      navigateTo(initialHash, false);
    }
  }

  // -------------------------------------------------------------------------
  // Backend Health Check
  // -------------------------------------------------------------------------
  async function checkBackendHealth() {
    try {
      const res = await fetch("/health", { headers: { Accept: "application/json" } });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      state.maxUploadMb = Number(data.max_upload_mb) || 100;
      dom.maxSizeTag.textContent = `Max ${state.maxUploadMb} MB`;

      dom.backendStatusDot.className = "status-dot online";
      dom.backendStatusText.textContent = data.inference_ready
        ? "API Online · AI Ready"
        : "API Online · Models Missing";

      dom.homeReadinessValue.textContent = data.inference_ready
        ? "Inference Ready"
        : "Pipeline Ready (Checkpoints Needed)";

      dom.homeStageBadge.textContent = data.inference_ready ? "AI Ready" : "Stage 5";
    } catch (_err) {
      dom.backendStatusDot.className = "status-dot offline";
      dom.backendStatusText.textContent = "API Unreachable";
      dom.homeReadinessValue.textContent = "Server Offline";
    }
  }

  // -------------------------------------------------------------------------
  // Video Selection & Preview
  // -------------------------------------------------------------------------
  function clearSelectedFile() {
    state.selectedFile = null;
    dom.videoInput.value = "";

    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }

    dom.videoPreview.removeAttribute("src");
    dom.videoPreview.load();

    hide(dom.previewPanel);
    hide(dom.uploadProgressBlock);
    setAlert(dom.uploadErrorBox, "");
    setAlert(dom.uploadSuccessBox, "");
    dom.analyzeBtn.disabled = true;
  }

  function handleSelectedFile(file) {
    setAlert(dom.uploadErrorBox, "");
    setAlert(dom.uploadSuccessBox, "");

    if (!file) return;

    const ext = getFileExtension(file.name);
    if (!ALLOWED_EXTENSIONS.has(ext)) {
      clearSelectedFile();
      setAlert(
        dom.uploadErrorBox,
        "Unsupported file format. Please choose an MP4, AVI, or MOV video file."
      );
      return;
    }

    if (file.size === 0) {
      clearSelectedFile();
      setAlert(dom.uploadErrorBox, "The selected file is empty.");
      return;
    }

    const maxBytes = state.maxUploadMb * 1024 * 1024;
    if (file.size > maxBytes) {
      clearSelectedFile();
      setAlert(
        dom.uploadErrorBox,
        `File is too large (${formatBytes(file.size)}). Maximum allowed size is ${state.maxUploadMb} MB.`
      );
      return;
    }

    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
    }

    state.selectedFile = file;
    state.previewUrl = URL.createObjectURL(file);

    dom.videoPreview.src = state.previewUrl;
    dom.fileNameLabel.textContent = file.name;
    dom.fileDetailsLabel.textContent = `${formatBytes(file.size)} · ${ext.slice(1).toUpperCase()}`;

    show(dom.previewPanel);
    dom.analyzeBtn.disabled = false;
  }

  function initUploadZone() {
    dom.browseBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      dom.videoInput.click();
    });

    dom.dropzone.addEventListener("click", () => {
      dom.videoInput.click();
    });

    dom.dropzone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        dom.videoInput.click();
      }
    });

    dom.videoInput.addEventListener("change", (event) => {
      const file = event.target.files && event.target.files[0];
      handleSelectedFile(file);
    });

    ["dragenter", "dragover"].forEach((eventName) => {
      dom.dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        dom.dropzone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach((eventName) => {
      dom.dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        dom.dropzone.classList.remove("dragover");
      });
    });

    dom.dropzone.addEventListener("drop", (event) => {
      const file = event.dataTransfer && event.dataTransfer.files[0];
      handleSelectedFile(file);
    });

    dom.removeFileBtn.addEventListener("click", clearSelectedFile);
    dom.analyzeBtn.addEventListener("click", startUploadAndAnalyze);
  }

  // -------------------------------------------------------------------------
  // Analysis Stage UI Helpers
  // -------------------------------------------------------------------------
  function setStageState(stageId, statusKey, labelText) {
    const item = dom.stagesList.querySelector(`[data-stage="${stageId}"]`);
    if (!item) return;

    item.classList.remove("completed", "active", "pending", "error");
    if (statusKey !== "idle") {
      item.classList.add(statusKey);
    }

    const badge = item.querySelector(".stage-status");
    if (badge) {
      badge.className = `stage-status status-${statusKey}`;
      badge.textContent = labelText;
    }
  }

  function resetStages() {
    ["upload", "frames", "faces", "features", "attention", "classify"].forEach((id) => {
      setStageState(id, "idle", "Idle");
    });
    setAlert(dom.analysisNoticeBox, "");
    dom.analysisOverallBadge.className = "badge badge-neutral";
    dom.analysisOverallBadge.textContent = "Idle";
  }

  function updateUploadedSummary(task) {
    state.activeTask = task;
    dom.analysisTaskId.textContent = task.task_id;

    dom.resTaskId.textContent = task.task_id;
    dom.resFilename.textContent = task.filename;
    dom.resFormat.textContent = task.format;
    dom.resFilesize.textContent = formatBytes(task.size_bytes);
    show(dom.uploadedSummaryCard);
  }

  /**
   * Populate the Results panel when a real backend inference payload is returned.
   * Never invoked with fabricated data.
   */
  function renderResults(result) {
    const isReal = result.prediction === "REAL";
    const realProb = Number(result.real_probability);
    const fakeProb = Number(result.deepfake_probability);
    const confidence = Number(result.confidence) * 100;

    hide(dom.resultsEmptyState);
    show(dom.resultsDataPanel);

    dom.verdictCard.classList.toggle("is-real", isReal);
    dom.verdictCard.classList.toggle("is-fake", !isReal);
    dom.verdictLabel.textContent = result.prediction;
    dom.confidencePercent.textContent = `${confidence.toFixed(1)}%`;

    dom.realProbText.textContent = realProb.toFixed(4);
    dom.fakeProbText.textContent = fakeProb.toFixed(4);
    dom.realProbBar.style.width = `${Math.max(0, Math.min(100, realProb * 100))}%`;
    dom.fakeProbBar.style.width = `${Math.max(0, Math.min(100, fakeProb * 100))}%`;

    dom.statFrames.textContent = String(result.frames_analyzed ?? "—");
    dom.statFaces.textContent = String(result.faces_detected ?? "—");
    dom.statTime.textContent =
      result.processing_time_seconds != null
        ? `${Number(result.processing_time_seconds).toFixed(2)}s`
        : "—";
    dom.statAggregation.textContent = String(result.aggregation ?? "—").toUpperCase();
    dom.resultSummaryText.textContent = result.summary || "Analysis completed.";
  }

  // -------------------------------------------------------------------------
  // Real Upload + Analysis API Calls
  // -------------------------------------------------------------------------
  function uploadVideoWithProgress(file) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      const formData = new FormData();
      formData.append("file", file);

      xhr.open("POST", "/upload", true);

      xhr.upload.addEventListener("progress", (event) => {
        if (!event.lengthComputable) return;
        const pct = Math.round((event.loaded / event.total) * 100);
        dom.uploadProgressFill.style.width = `${pct}%`;
        dom.uploadProgressPercent.textContent = `${pct}%`;
      });

      xhr.addEventListener("load", () => {
        let data = {};
        try {
          data = JSON.parse(xhr.responseText || "{}");
        } catch (_err) {
          data = {};
        }

        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(data);
        } else {
          reject(new Error(data.detail || `Upload failed (HTTP ${xhr.status}).`));
        }
      });

      xhr.addEventListener("error", () => {
        reject(new Error("Network error occurred while uploading the video."));
      });

      xhr.send(formData);
    });
  }

  async function startUploadAndAnalyze() {
    if (!state.selectedFile || state.isUploading) return;

    state.isUploading = true;
    dom.analyzeBtn.disabled = true;
    setAlert(dom.uploadErrorBox, "");
    setAlert(dom.uploadSuccessBox, "");
    resetStages();

    dom.uploadProgressFill.style.width = "0%";
    dom.uploadProgressPercent.textContent = "0%";
    dom.uploadProgressLabel.textContent = "Uploading and validating video…";
    show(dom.uploadProgressBlock);

    try {
      // 1. Real upload & server-side validation
      const uploadTask = await uploadVideoWithProgress(state.selectedFile);
      dom.uploadProgressFill.style.width = "100%";
      dom.uploadProgressPercent.textContent = "100%";
      dom.uploadProgressLabel.textContent = "Upload validated successfully.";
      setAlert(
        dom.uploadSuccessBox,
        `Uploaded as task ${uploadTask.task_id}. Checking analysis pipeline…`
      );

      updateUploadedSummary(uploadTask);
      setStageState("upload", "completed", "Completed");
      navigateTo("analysis");

      // 2. Call real /analyze endpoint
      dom.analysisOverallBadge.className = "badge badge-cyan";
      dom.analysisOverallBadge.textContent = "Checking Pipeline";

      const analyzeRes = await fetch("/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          task_id: uploadTask.task_id,
          num_frames: Number(dom.numFramesSelect.value),
          aggregation: dom.aggregationSelect.value,
        }),
      });

      const analyzeData = await analyzeRes.json();

      if (analyzeRes.status === 501 || analyzeRes.status === 503) {
        // Honest response: never fabricate predictions when checkpoints are absent
        const pendingLabel = analyzeRes.status === 503 ? "No Model" : "Pending";
        ["frames", "faces", "features", "attention", "classify"].forEach((id) => {
          setStageState(id, "pending", pendingLabel);
        });

        dom.analysisOverallBadge.className = "badge badge-warning";
        dom.analysisOverallBadge.textContent =
          analyzeRes.status === 503 ? "Checkpoints Missing" : "Not Ready";

        setAlert(
          dom.analysisNoticeBox,
          analyzeData.message ||
            "Video upload succeeded, but required trained model checkpoints are missing."
        );
        dom.resultsEmptyMessage.textContent =
          "Your video passed backend validation. Real REAL/DEEPFAKE predictions will appear here once both trained checkpoints (models/yolov8_face.pt and models/deepfake_detector.pth) are provided.";
        return;
      }

      if (!analyzeRes.ok) {
        throw new Error(analyzeData.detail || analyzeData.message || `HTTP ${analyzeRes.status}`);
      }

      // Async background processing (HTTP 202): poll GET /result/{task_id}
      if (analyzeRes.status === 202) {
        dom.analysisOverallBadge.className = "badge badge-cyan";
        dom.analysisOverallBadge.textContent = "Processing";
        await pollAnalysisResult(uploadTask.task_id);
        return;
      }

      // Immediate completed payload path
      if (analyzeData.result) {
        ["frames", "faces", "features", "attention", "classify"].forEach((id) => {
          setStageState(id, "completed", "Completed");
        });
        dom.analysisOverallBadge.className = "badge badge-success";
        dom.analysisOverallBadge.textContent = "Completed";
        renderResults(analyzeData.result);
        navigateTo("results");
      }
    } catch (err) {
      setAlert(dom.uploadErrorBox, err.message || "Unexpected error during upload.");
      setStageState("upload", "error", "Failed");
      dom.analysisOverallBadge.className = "badge badge-warning";
      dom.analysisOverallBadge.textContent = "Error";
      setAlert(dom.analysisNoticeBox, err.message || "Analysis request failed.");
    } finally {
      state.isUploading = false;
      dom.analyzeBtn.disabled = !state.selectedFile;
    }
  }

  function applyServerStages(stages) {
    if (!Array.isArray(stages)) return;
    const labels = {
      idle: "Idle",
      active: "Running",
      completed: "Completed",
      pending: "Pending",
      error: "Error",
    };
    stages.forEach((st) => {
      const key = labels[st.status] ? st.status : "idle";
      setStageState(st.id, key, labels[key]);
    });
  }

  async function pollAnalysisResult(taskId) {
    const maxAttempts = 180; // ~3.5 minutes max polling window
    for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 1200));
      const res = await fetch(`/result/${encodeURIComponent(taskId)}`);
      if (!res.ok) {
        throw new Error(`Unable to fetch task status (HTTP ${res.status}).`);
      }
      const data = await res.json();
      applyServerStages(data.stages);

      if (data.status === "completed" && data.result) {
        dom.analysisOverallBadge.className = "badge badge-success";
        dom.analysisOverallBadge.textContent = "Completed";
        renderResults(data.result);
        navigateTo("results");
        return;
      }

      if (data.status === "awaiting_checkpoints") {
        dom.analysisOverallBadge.className = "badge badge-warning";
        dom.analysisOverallBadge.textContent = "Checkpoints Missing";
        setAlert(dom.analysisNoticeBox, data.message || "Model checkpoints are missing.");
        return;
      }

      if (data.status === "error") {
        dom.analysisOverallBadge.className = "badge badge-warning";
        dom.analysisOverallBadge.textContent = "Error";
        setAlert(dom.analysisNoticeBox, data.message || "Analysis failed.");
        return;
      }
    }
    throw new Error("Analysis timed out while waiting for server completion.");
  }

  // Initialize
  initNavigation();
  initUploadZone();
  checkBackendHealth();
})();
