/* ==========================================================================
   ResumeIQ – Interactive Frontend Script
   ========================================================================== */

document.addEventListener("DOMContentLoaded", () => {
  initMobileNav();
  initUploadInterface();
  initProgressAnimations();
  initHistoryFilter();
});

function initMobileNav() {
  const toggleBtn = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");
  if (!toggleBtn || !navLinks) return;

  toggleBtn.addEventListener("click", () => {
    const isOpen = navLinks.classList.toggle("open");
    toggleBtn.setAttribute("aria-expanded", String(isOpen));
  });
}

function formatFileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function initUploadInterface() {
  const form = document.getElementById("resumeUploadForm");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("resumeInput");
  const browseBtn = document.getElementById("browseBtn");
  const removeBtn = document.getElementById("removeFileBtn");
  const previewBox = document.getElementById("filePreviewBox");
  const fileNameEl = document.getElementById("selectedFileName");
  const fileSizeEl = document.getElementById("selectedFileSize");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const clientErrorEl = document.getElementById("clientError");
  const loadingPanel = document.getElementById("loadingPanel");

  if (!form || !dropzone || !fileInput) return;

  const MAX_BYTES = 5 * 1024 * 1024;
  const ALLOWED_EXT = ["pdf", "docx"];
  let selectedFile = null;
  let stepTimer = null;

  function showError(message) {
    if (!clientErrorEl) return;
    clientErrorEl.textContent = message;
    clientErrorEl.style.display = "flex";
  }

  function clearError() {
    if (!clientErrorEl) return;
    clientErrorEl.textContent = "";
    clientErrorEl.style.display = "none";
  }

  function validateFile(file) {
    if (!file) return "Please select a resume file.";
    const parts = file.name.split(".");
    const ext = parts.length > 1 ? parts.pop().toLowerCase() : "";
    if (!ALLOWED_EXT.includes(ext)) {
      return "Unsupported file format. Please upload a PDF or DOCX resume.";
    }
    if (file.size === 0) {
      return "The selected file is empty (0 bytes).";
    }
    if (file.size > MAX_BYTES) {
      return "File size exceeds the 5 MB limit. Please upload a smaller file.";
    }
    return null;
  }

  function setSelectedFile(file) {
    clearError();
    const error = validateFile(file);
    if (error) {
      selectedFile = null;
      fileInput.value = "";
      previewBox.classList.remove("visible");
      analyzeBtn.disabled = true;
      showError(error);
      return;
    }

    selectedFile = file;
    fileNameEl.textContent = file.name;
    fileSizeEl.textContent = `${formatFileSize(file.size)} · Ready for analysis`;
    previewBox.classList.add("visible");
    analyzeBtn.disabled = false;
  }

  function resetSelection() {
    selectedFile = null;
    fileInput.value = "";
    previewBox.classList.remove("visible");
    analyzeBtn.disabled = true;
    clearError();
  }

  if (browseBtn) {
    browseBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      fileInput.click();
    });
  }

  dropzone.addEventListener("click", () => {
    fileInput.click();
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      setSelectedFile(fileInput.files[0]);
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("drag-over");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer?.files;
    if (files && files.length > 0) {
      const dt = new DataTransfer();
      dt.items.add(files[0]);
      fileInput.files = dt.files;
      setSelectedFile(files[0]);
    }
  });

  if (removeBtn) {
    removeBtn.addEventListener("click", resetSelection);
  }

  function startLoadingStages() {
    if (!loadingPanel) return;
    loadingPanel.classList.add("visible");
    const steps = Array.from(loadingPanel.querySelectorAll(".loading-step-item"));
    let idx = 0;

    steps.forEach((el, i) => {
      el.classList.remove("active", "done");
      if (i === 0) el.classList.add("active");
    });

    stepTimer = window.setInterval(() => {
      if (idx < steps.length - 1) {
        steps[idx].classList.remove("active");
        steps[idx].classList.add("done");
        idx += 1;
        steps[idx].classList.add("active");
      }
    }, 1800);
  }

  function stopLoadingStages() {
    if (stepTimer) {
      clearInterval(stepTimer);
      stepTimer = null;
    }
    if (loadingPanel) {
      loadingPanel.classList.remove("visible");
    }
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();

    const fileToSend = selectedFile || (fileInput.files && fileInput.files[0]);
    const validationErr = validateFile(fileToSend);
    if (validationErr) {
      showError(validationErr);
      return;
    }

    const formData = new FormData();
    formData.append("resume", fileToSend);

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing Resume...";
    startLoadingStages();

    try {
      const response = await fetch(form.action, {
        method: "POST",
        headers: {
          "X-Requested-With": "XMLHttpRequest",
          Accept: "application/json",
        },
        body: formData,
      });

      const data = await response.json();
      if (!response.ok || !data.success) {
        throw new Error(data.error || "Failed to analyze the uploaded resume.");
      }

      window.location.href = data.redirect_url;
    } catch (err) {
      stopLoadingStages();
      analyzeBtn.disabled = false;
      analyzeBtn.textContent = "Analyze Resume";
      showError(err.message || "Network error while analyzing resume.");
    }
  });
}

function initProgressAnimations() {
  const bars = document.querySelectorAll("[data-progress]");
  if (!bars.length) return;

  requestAnimationFrame(() => {
    bars.forEach((bar) => {
      const target = bar.getAttribute("data-progress") || "0";
      bar.style.width = `${target}%`;
    });
  });
}

function initHistoryFilter() {
  const searchInput = document.getElementById("historySearch");
  const tableRows = document.querySelectorAll(".history-row");
  if (!searchInput || !tableRows.length) return;

  searchInput.addEventListener("input", () => {
    const query = searchInput.value.trim().toLowerCase();
    tableRows.forEach((row) => {
      const text = row.textContent.toLowerCase();
      row.style.display = text.includes(query) ? "" : "none";
    });
  });
}
