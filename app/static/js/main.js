/* LeafScan front-end: mobile nav, image preview, client-side checks, loading overlay. */
(function () {
  "use strict";

  // Mobile navigation
  var toggle = document.querySelector(".nav-toggle");
  var links = document.getElementById("nav-links");
  if (toggle && links) {
    toggle.addEventListener("click", function () {
      var open = links.classList.toggle("open");
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  // Upload page
  var form = document.getElementById("detect-form");
  if (form) {
    var input = document.getElementById("image");
    var zone = document.getElementById("dropzone");
    var preview = document.getElementById("preview-img");
    var meta = document.getElementById("file-meta");
    var button = document.getElementById("detect-btn");
    var error = document.getElementById("client-error");
    var loading = document.getElementById("loading");
    var maxBytes = parseInt(form.dataset.maxBytes, 10);
    var allowed = ["image/jpeg", "image/png"];

    function showError(msg) {
      error.textContent = msg;
      error.hidden = !msg;
    }

    function clearFile() {
      input.value = "";
      zone.classList.remove("has-file");
      button.disabled = true;
    }

    function handleFile(file) {
      showError("");
      if (!file) { clearFile(); return; }
      if (allowed.indexOf(file.type) === -1) {
        clearFile();
        showError("Unsupported file type. Choose a JPG, JPEG or PNG image.");
        return;
      }
      if (file.size > maxBytes) {
        clearFile();
        showError("That image is larger than " + Math.round(maxBytes / 1048576) + " MB. Choose a smaller one.");
        return;
      }
      var reader = new FileReader();
      reader.onload = function (e) {
        preview.src = e.target.result;
        meta.textContent = file.name + " (" + (file.size / 1024).toFixed(0) + " KB)";
        zone.classList.add("has-file");
        button.disabled = false;
      };
      reader.readAsDataURL(file);
    }

    input.addEventListener("change", function () { handleFile(input.files[0]); });

    ["dragenter", "dragover"].forEach(function (ev) {
      zone.addEventListener(ev, function (e) { e.preventDefault(); zone.classList.add("dragover"); });
    });
    ["dragleave", "drop"].forEach(function (ev) {
      zone.addEventListener(ev, function (e) { e.preventDefault(); zone.classList.remove("dragover"); });
    });
    zone.addEventListener("drop", function (e) {
      if (e.dataTransfer.files.length) {
        input.files = e.dataTransfer.files;
        handleFile(input.files[0]);
      }
    });

    form.addEventListener("submit", function () {
      loading.classList.add("show");
      button.disabled = true;
    });
  }

  // Confirm destructive actions
  document.querySelectorAll("form[data-confirm]").forEach(function (f) {
    f.addEventListener("submit", function (e) {
      if (!window.confirm(f.dataset.confirm)) { e.preventDefault(); }
    });
  });

  // Animate the confidence ring on the result page
  var ring = document.querySelector(".ring-chart .bar");
  if (ring) {
    var target = ring.getAttribute("data-dash");
    ring.setAttribute("stroke-dasharray", "0 326.7");
    requestAnimationFrame(function () {
      requestAnimationFrame(function () { ring.setAttribute("stroke-dasharray", target); });
    });
  }
})();
