import { preparePage, cropLine, normalizeLine, createRecognizer, MAX_SIDE } from "./pipeline.js";
import { TextCorrector } from "./correct.js";
import { ContextFixer, WordPiece, tidyLines, dictionaryFix } from "./context.js";

const $ = (id) => document.getElementById(id);
const tick = () => new Promise((r) => setTimeout(r, 0));

const state = {
  cv: null, ort: null, recognizer: null, corrector: null, bitmap: null, rotation: 0, rawLines: [], busy: false,
  finalText: "", changes: [], contextFixer: null, contextLoading: null, contextResult: null, contextRun: 0, contextFailed: false,
};

function setStatus(key, text, kind) {
  $("st-" + key).textContent = text;
  $("dot-" + key).className = "dot " + (kind || "");
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error("Could not load " + src));
    document.head.appendChild(s);
  });
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

// ---- start-up: load the three parts in parallel ----------------------------------------------

async function loadImageTools() {
  setStatus("cv", "loading…", "busy");
  await loadScript("vendor/opencv.js");
  let cv = window.cv;
  if (cv && typeof cv.then === "function") cv = await cv;
  if (!cv.Mat) await new Promise((resolve) => { cv.onRuntimeInitialized = resolve; });
  state.cv = cv;
  setStatus("cv", "ready", "ok");
}

async function loadRecognizer() {
  setStatus("model", "loading…", "busy");
  const metaResponse = await fetch("model/model.json");
  if (!metaResponse.ok) {
    setStatus("model", "no trained model added yet", "bad");
    $("no-model").hidden = false;
    return;
  }
  const meta = await metaResponse.json();
  const ort = await ensureOrt();
  const bytes = await fetchBytes("model/model.onnx", (p) => setStatus("model", `downloading ${p}%`, "busy"));
  setStatus("model", "starting…", "busy");
  state.recognizer = await createRecognizer(ort, bytes, meta);
  setStatus("model", "ready", "ok");
}

async function ensureOrt() {
  if (state.ort) return state.ort;
  await loadScript("vendor/ort.wasm.min.js");
  const ort = window.ort;
  ort.env.wasm.wasmPaths = new URL("vendor/", document.baseURI).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  state.ort = ort;
  return ort;
}

/** Download a file with a progress callback (whole percent). */
async function fetchBytes(url, onProgress) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(url + " is missing");
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    if (total) onProgress(Math.round((100 * received) / total));
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) { bytes.set(c, offset); offset += c.length; }
  return bytes;
}

async function loadDictionary() {
  setStatus("dict", "loading…", "busy");
  const response = await fetch("data/frequency_dictionary_en_82_765.txt");
  if (!response.ok) throw new Error("dictionary missing");
  state.corrector = new TextCorrector(await response.text());
  setStatus("dict", "ready", "ok");
}

function guard(name, key, fn) {
  return fn().catch((error) => {
    console.error(name, error);
    setStatus(key, "failed: " + error.message, "bad");
  });
}

const ready = Promise.all([
  guard("opencv", "cv", loadImageTools),
  guard("model", "model", loadRecognizer),
  guard("dictionary", "dict", loadDictionary),
]).then(updateRunButton);

function updateRunButton() {
  $("run").disabled = !(state.cv && state.bitmap) || state.busy;
}

// ---- choosing and showing the image ----------------------------------------------------------

async function loadFile(file) {
  showError("");
  $("sample-truth").hidden = true;
  if (!file || !file.type.startsWith("image/")) return showError("Please choose an image file (JPG, PNG, ...).");
  try {
    try {
      state.bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
    } catch {
      state.bitmap = await createImageBitmap(file);
    }
  } catch {
    return showError("This image could not be opened. Try a JPG or PNG.");
  }
  state.rotation = 0;
  $("preview-wrap").hidden = false;
  $("result-card").hidden = true;
  drawPreview();
  updateRunButton();
}

/** Draw the (rotated) image, scaled so the longest side is at most MAX_SIDE, onto the preview canvas. */
function drawPreview() {
  const bmp = state.bitmap;
  const quarter = state.rotation % 2 === 1;
  const srcW = quarter ? bmp.height : bmp.width;
  const srcH = quarter ? bmp.width : bmp.height;
  const scale = Math.min(1, MAX_SIDE / Math.max(srcW, srcH));
  const canvas = $("preview");
  canvas.width = Math.round(srcW * scale);
  canvas.height = Math.round(srcH * scale);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.save();
  ctx.translate(canvas.width / 2, canvas.height / 2);
  ctx.rotate((state.rotation * Math.PI) / 2);
  ctx.drawImage(bmp, (-bmp.width * scale) / 2, (-bmp.height * scale) / 2, bmp.width * scale, bmp.height * scale);
  ctx.restore();
}

$("file").addEventListener("change", (e) => { $("sample").value = ""; loadFile(e.target.files[0]); });
$("sample").addEventListener("change", async (e) => {
  const id = e.target.value;
  if (!id) return;
  try {
    const [img, txt] = await Promise.all([fetch(`samples/${id}.jpg`), fetch(`samples/${id}.txt`)]);
    if (!img.ok) throw new Error("missing sample");
    await loadFile(new File([await img.blob()], `${id}.jpg`, { type: "image/jpeg" }));
    if (txt.ok) { $("truth").textContent = (await txt.text()).trim(); $("sample-truth").hidden = false; }
  } catch {
    showError("The sample page could not be loaded.");
  }
});
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => loadFile(e.dataTransfer.files[0]));
$("rot-left").addEventListener("click", () => { state.rotation = (state.rotation + 3) % 4; drawPreview(); });
$("rot-right").addEventListener("click", () => { state.rotation = (state.rotation + 1) % 4; drawPreview(); });

// ---- reading the page ------------------------------------------------------------------------

function setProgress(percent, text) {
  $("progress-wrap").hidden = false;
  $("progress").value = percent;
  $("progress-text").textContent = text;
}

function grayToCanvas(cv, gray, boxes, canvas) {
  const rgba = new cv.Mat();
  cv.cvtColor(gray, rgba, cv.COLOR_GRAY2RGBA);
  canvas.width = gray.cols;
  canvas.height = gray.rows;
  const ctx = canvas.getContext("2d");
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba.data), gray.cols, gray.rows), 0, 0);
  rgba.delete();
  ctx.lineWidth = Math.max(2, gray.cols / 500);
  ctx.font = `${Math.max(14, Math.round(gray.cols / 70))}px sans-serif`;
  boxes.forEach((b, i) => {
    ctx.strokeStyle = "#d62828";
    ctx.fillStyle = "#d62828";
    ctx.strokeRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
    ctx.fillText(String(i + 1), b.x0, Math.max(14, b.y0 - 4));
  });
}

function currentText() {
  return $("text").hidden ? state.finalText : $("text").value;
}

/** Show the fixed text in the right box, with every changed word highlighted. */
function renderText() {
  const raw = state.rawLines;
  $("text-raw").value = raw.join("\n");
  let fixed;
  if (state.contextResult && state.contextResult.key === raw.join("\n")) fixed = state.contextResult;
  else if (state.contextFailed && state.corrector) fixed = dictionaryFix(raw, state.corrector);
  else fixed = { lines: raw.map((l) => l), marks: raw.map(() => []) };
  const tidy = tidyLines(fixed.lines);
  state.finalText = tidy.join("\n");
  state.changes = [];
  if (!$("text").hidden) return; // the person is editing: leave their text alone
  const view = $("text-view");
  view.textContent = "";
  tidy.forEach((line, li) => {
    // The tidy rules never change the length of a line, so the marks stay valid; if one ever did, show it unmarked.
    const marks = line.length === fixed.lines[li].length ? fixed.marks[li] : [];
    let pos = 0;
    for (const m of marks) {
      view.append(line.slice(pos, m.start));
      const mark = document.createElement("mark");
      mark.textContent = line.slice(m.start, m.end);
      mark.title = "was: " + m.original;
      view.append(mark);
      state.changes.push([m.original, mark.textContent]);
      pos = m.end;
    }
    view.append(line.slice(pos) + (li < tidy.length - 1 ? "\n" : ""));
  });
  const list = $("changes-list");
  list.textContent = "";
  for (const [from, to] of state.changes) {
    const li = document.createElement("li");
    li.textContent = `${from} \u2192 ${to}`;
    list.append(li);
  }
  $("changes").hidden = !state.changes.length;
  $("changes-sum").textContent = `${state.changes.length} word${state.changes.length === 1 ? "" : "s"} changed`;
}

// ---- language-model correction (downloaded when the first page is read) ----------------------

function setLmStatus(text) {
  $("lm-status").textContent = text ? "(" + text + ")" : "";
}

async function loadContextFixer() {
  if (state.contextFixer) return state.contextFixer;
  if (!state.contextLoading) {
    state.contextLoading = (async () => {
      if (!state.corrector) throw new Error("The dictionary is not loaded.");
      const ort = await ensureOrt();
      setLmStatus("downloading 0%");
      const [vocab, bytes] = await Promise.all([
        fetch("lm/vocab.txt").then((r) => { if (!r.ok) throw new Error("lm/vocab.txt is missing"); return r.text(); }),
        fetchBytes("lm/distilbert-mlm-quantized.onnx", (p) => setLmStatus(`downloading ${p}%`)),
      ]);
      setLmStatus("starting…");
      const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
      state.contextFixer = new ContextFixer({ corrector: state.corrector, tokenizer: new WordPiece(vocab), session, ort });
      setLmStatus("ready");
      return state.contextFixer;
    })().catch((error) => { state.contextLoading = null; throw error; });
  }
  return state.contextLoading;
}

/** Fix the unknown words of the current text with the language model (cached until the text changes). */
async function applyContext() {
  const key = state.rawLines.join("\n");
  if (!key || state.contextFailed) return;
  if (state.contextResult && state.contextResult.key === key) return renderText();
  const myRun = ++state.contextRun;
  try {
    const fixer = await loadContextFixer();
    const result = await fixer.fixLines(state.rawLines, (label, done, total) => {
      if (myRun === state.contextRun) setLmStatus(total ? `checking ${label}: ${done} of ${total}` : `no ${label} to check`);
    });
    if (myRun !== state.contextRun) return; // the page was read again meanwhile
    state.contextResult = { key, lines: result.lines, marks: result.marks };
    setLmStatus("fixes applied");
  } catch (error) {
    console.error(error);
    state.contextFailed = true;
    setLmStatus("language model unavailable, using the dictionary instead");
  }
  renderText();
}

async function run() {
  if (state.busy) return;
  state.busy = true;
  updateRunButton();
  showError("");
  $("result-card").hidden = true;
  const started = performance.now();
  let page = null;
  try {
    setProgress(2, "Cleaning and straightening the page…");
    await tick();
    const canvas = $("preview");
    const rgba = canvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, canvas.width, canvas.height).data;
    page = preparePage(state.cv, rgba, canvas.width, canvas.height);
    grayToCanvas(state.cv, page.gray, page.boxes, $("boxes"));
    const n = page.boxes.length;
    if (!n) throw new Error("No text lines were found. Try a clearer photo with dark ink on light paper.");
    $("result-card").hidden = false;

    if (!state.recognizer) {
      $("text").value = "";
      $("text-view").textContent = "";
      $("result-summary").textContent = `Found ${n} text line${n === 1 ? "" : "s"}, but no trained model is installed, so they cannot be read yet.`;
      setProgress(100, "Done (no recognizer).");
      return;
    }

    const inputs = page.boxes.map((box) => {
      const crop = cropLine(state.cv, page.gray, box);
      const arr = normalizeLine(state.cv, crop, state.recognizer.meta.img_w, state.recognizer.meta.img_h);
      crop.delete();
      return arr;
    });

    $("text").hidden = true; $("text-view").hidden = false; $("edit").textContent = "Edit text";
    state.rawLines = [];
    loadContextFixer().catch(() => {}); // start the download now so it is ready when reading ends
    state.contextResult = null;
    state.contextRun++;
    const BATCH = 4;
    const readStart = performance.now();
    for (let i = 0; i < n; i += BATCH) {
      const done = i;
      const elapsed = (performance.now() - readStart) / 1000;
      const eta = done ? Math.round((elapsed / done) * (n - done)) : null;
      setProgress(5 + (90 * done) / n, `Reading line ${Math.min(done + 1, n)} of ${n}` + (eta !== null ? ` (about ${eta} s left)` : ""));
      await tick();
      state.rawLines.push(...(await state.recognizer.recognize(inputs.slice(i, i + BATCH))));
      renderText();
    }
    const seconds = Math.round((performance.now() - started) / 1000);
    $("result-summary").textContent = `Read ${n} line${n === 1 ? "" : "s"} in ${seconds} s. Check the text and fix any mistakes below.`;
    setProgress(100, "Done.");
    applyContext(); // fixes the unknown words in the background; the left side stays untouched
  } catch (error) {
    console.error(error);
    showError(error.message || String(error));
  } finally {
    if (page) { page.gray.delete(); page.ink.delete(); }
    state.busy = false;
    updateRunButton();
  }
}

$("run").addEventListener("click", run);

$("edit").addEventListener("click", () => {
  if ($("text").hidden) {
    $("text").value = state.finalText;
    $("text").hidden = false;
    $("text-view").hidden = true;
    $("edit").textContent = "Done editing";
    $("text").focus();
  } else {
    state.finalText = $("text").value;
    $("text").hidden = true;
    $("text-view").hidden = false;
    $("text-view").textContent = state.finalText; // highlights are dropped once the text has been edited
    $("changes").hidden = true;
    $("edit").textContent = "Edit text";
  }
});
$("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(currentText()); $("copy").textContent = "Copied"; }
  catch {
    const box = $("text");
    const wasHidden = box.hidden;
    box.hidden = false; box.value = currentText(); box.select(); document.execCommand("copy"); box.hidden = wasHidden;
    $("copy").textContent = "Copied";
  }
  setTimeout(() => ($("copy").textContent = "Copy text with fixes"), 1500);
});
$("download").addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob([currentText()], { type: "text/plain" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: "handwriting.txt" });
  a.click();
  URL.revokeObjectURL(url);
});

// Handy for tests: lets a script wait until start-up has finished.
window.__ready = ready;
window.__app = { state, applyContext, renderText };
