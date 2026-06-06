/**
 * app.js — Office-Script-LLM Terminal UI
 * ─────────────────────────────────────────────────────────────────────────
 * 1. Fetch generations.json
 * 2. Populate metric pills (best epoch, val PPL, vocab size)
 * 3. Map slider steps [0, 1, 2] → temperatures [0.3, 0.7, 1.0]
 * 4. On slider change: pull the matching text block and type it into
 *    the terminal with a typewriter effect, preserving [Person]: [Dialogue]
 */

"use strict";

/* ── Constants ───────────────────────────────────────────────────────── */
const TEMP_MAP   = ["0.3", "0.7", "1.0"];   // slider idx -> temperature key
const TEMP_VALS  = [0.3,   0.7,   1.0];

let   generationsData = null;     // parsed generations.json
let   typewriterTimer = null;     // active typewriter interval handle

/* ── Typewriter effect ───────────────────────────────────────────────── */
/**
 * Print `text` into `element` character by character.
 * [Person]: lines receive the .speaker-line CSS class for colouring.
 *
 * @param {HTMLElement} el      target <pre> element
 * @param {string}      text    full text to print
 * @param {number}      delay   ms between characters (default 8)
 */
function typewrite(el, text, delay = 8) {
  // Cancel any in-progress typewriter
  if (typewriterTimer) {
    clearTimeout(typewriterTimer);
    typewriterTimer = null;
  }

  el.innerHTML = "";

  // Build an array of display segments (spans for speaker lines, text for rest)
  const lines = text.split("\n");
  const spans = [];

  lines.forEach((line, lineIdx) => {
    const isSpeaker = /^[A-Z][A-Za-z\s'.-]+:/.test(line.trimStart());
    spans.push({ text: line, isSpeaker });
    if (lineIdx < lines.length - 1) {
      spans.push({ text: "\n", isSpeaker: false });
    }
  });

  // Flatten into characters with their associated style
  const chars = [];
  spans.forEach(({ text, isSpeaker }) => {
    for (const ch of text) {
      chars.push({ ch, isSpeaker });
    }
  });

  let idx = 0;
  // For speaker lines we print them as a whole span
  // For normal chars we append text nodes
  let currentSpan = null;

  function printNext() {
    if (idx >= chars.length) {
      // Done — show cursor after output
      const cursor = document.getElementById("cursor");
      if (cursor) cursor.style.display = "inline";
      return;
    }

    const { ch, isSpeaker } = chars[idx];
    idx++;

    if (isSpeaker) {
      // Ensure we have a speaker-coloured span active
      if (!currentSpan || !currentSpan.classList.contains("speaker-line")) {
        currentSpan = document.createElement("span");
        currentSpan.className = "speaker-line";
        el.appendChild(currentSpan);
      }
    } else {
      // Normal text — use a plain text node via a generic span
      if (!currentSpan || currentSpan.classList.contains("speaker-line")) {
        currentSpan = document.createElement("span");
        el.appendChild(currentSpan);
      }
    }

    if (ch === "\n") {
      currentSpan = null;   // new line resets span context
      el.appendChild(document.createTextNode("\n"));
    } else {
      currentSpan.textContent += ch;
    }

    // Scroll terminal body to follow text
    const body = document.getElementById("terminal-body");
    if (body) body.scrollTop = body.scrollHeight;

    typewriterTimer = setTimeout(printNext, delay);
  }

  // Hide cursor while typing
  const cursor = document.getElementById("cursor");
  if (cursor) cursor.style.display = "none";

  printNext();
}

/* ── Display selected temperature ───────────────────────────────────── */
function displayTemperature(sliderIdx) {
  if (!generationsData) return;

  const tempKey = TEMP_MAP[sliderIdx];
  const tempVal = TEMP_VALS[sliderIdx];

  const tempEntry = generationsData.temperatures[tempKey];
  if (!tempEntry) {
    console.warn(`No generation found for temperature ${tempKey}`);
    return;
  }

  // Update prompt display
  const promptTemp = document.getElementById("prompt-temp");
  if (promptTemp) promptTemp.textContent = tempVal.toFixed(1);

  // Update temp display label
  const tempValueEl = document.getElementById("temp-value");
  if (tempValueEl) tempValueEl.textContent = tempVal.toFixed(1);

  // Update description box
  const descEl = document.getElementById("desc-text");
  if (descEl) descEl.textContent = tempEntry.description || "";

  // Mark active slider label
  document.querySelectorAll(".temp-label").forEach((el) => {
    el.classList.toggle("active", Number(el.dataset.idx) === sliderIdx);
  });

  // Update status line
  const statusEl = document.getElementById("status-text");
  const spinnerEl = document.getElementById("status-spinner");
  if (statusEl)  statusEl.textContent  = `Generating at T=${tempVal.toFixed(1)} …`;
  if (spinnerEl) spinnerEl.classList.remove("done");

  // Clear & type output
  const outputEl = document.getElementById("term-output");
  if (outputEl) {
    outputEl.innerHTML = "";
    // Short delay before typing starts (feels more authentic)
    setTimeout(() => {
      if (statusEl)  statusEl.textContent  = `Script generated at T=${tempVal.toFixed(1)}`;
      if (spinnerEl) spinnerEl.classList.add("done");
      typewrite(outputEl, tempEntry.text, 6);
    }, 320);
  }
}

/* ── Slider event binding ────────────────────────────────────────────── */
function bindSlider() {
  const slider = document.getElementById("temp-slider");
  if (!slider) return;

  slider.addEventListener("input", () => {
    const idx = parseInt(slider.value, 10);
    displayTemperature(idx);
  });

  // Clicking the label text also moves slider
  document.querySelectorAll(".temp-label").forEach((el) => {
    el.addEventListener("click", () => {
      const idx = parseInt(el.dataset.idx, 10);
      slider.value = idx;
      displayTemperature(idx);
    });
  });
}

/* ── Populate metric pills ───────────────────────────────────────────── */
function populatePills(meta) {
  const pplEl   = document.getElementById("val-ppl");
  const epochEl = document.getElementById("val-epoch");
  const vocabEl = document.getElementById("val-vocab");

  if (pplEl && meta.best_val_ppl != null) {
    const ppl = meta.best_val_ppl;
    pplEl.textContent = ppl.toFixed(4);
    // Colour: green if in target, amber otherwise
    const pill = document.getElementById("pill-ppl");
    if (pill) {
      pill.style.borderColor =
        ppl >= 2.5 && ppl <= 3.5 ? "var(--term-green)" : "var(--term-amber)";
    }
    pplEl.style.color =
      ppl >= 2.5 && ppl <= 3.5 ? "var(--term-green)" : "var(--term-amber)";
  }

  if (epochEl && meta.best_epoch != null) {
    epochEl.textContent = meta.best_epoch;
  }
  if (vocabEl && meta.vocab_size != null) {
    vocabEl.textContent = meta.vocab_size;
  }
}

/* ── Main bootstrap ──────────────────────────────────────────────────── */
async function init() {
  // 1. Fetch generations.json
  try {
    const res = await fetch("generations.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    generationsData = await res.json();
  } catch (err) {
    console.error("Failed to load generations.json:", err);
    const statusEl = document.getElementById("status-text");
    const spinnerEl = document.getElementById("status-spinner");
    if (statusEl)  statusEl.textContent = "ERROR: generations.json not found. Run python src/train.py first.";
    if (spinnerEl) spinnerEl.classList.add("done");
    return;
  }

  // 2. Populate pills
  if (generationsData.metadata) {
    populatePills(generationsData.metadata);
  }

  // 3. Bind slider
  bindSlider();

  // 4. Render default temperature (T=0.7, slider index 1)
  const slider = document.getElementById("temp-slider");
  if (slider) slider.value = 1;
  displayTemperature(1);
}

/* ── Bootstrap ───────────────────────────────────────────────────────── */
document.addEventListener("DOMContentLoaded", init);
