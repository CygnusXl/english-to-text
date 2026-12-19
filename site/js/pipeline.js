// Page photo -> line crops -> recognizer input. A step-by-step mirror of src/line_detection.py
// and src/preprocess.py, using OpenCV.js for the image operations so results match the Python
// code that produced the training data. `cv` and `ort` are passed in so Node tests can use them too.

import { detectLinesAdaptive, pyRound } from "./lines.js";

export const MAX_SIDE = 2000;
export const IMG_H = 64;

// ---- page preparation ------------------------------------------------------------------

/** RGBA pixels -> grayscale Mat, shrunk so the longest side is at most MAX_SIDE. */
export function toGray(cv, rgba, width, height, maxSide = MAX_SIDE) {
  let src = new cv.Mat(height, width, cv.CV_8UC4);
  src.data.set(rgba);
  const longest = Math.max(height, width);
  if (longest > maxSide) {
    const s = maxSide / longest;
    const resized = new cv.Mat();
    cv.resize(src, resized, new cv.Size(pyRound(width * s), pyRound(height * s)), 0, 0, cv.INTER_AREA);
    src.delete();
    src = resized;
  }
  const gray = new cv.Mat();
  cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
  src.delete();
  return gray;
}

/**
 * Remove shadows: divide the page by an estimate of the paper brightness. The estimate is a
 * morphological close done on a quarter-size copy (much faster in the browser, and the paper
 * brightness is smooth anyway).
 */
export function flattenLighting(cv, gray) {
  const h = gray.rows, w = gray.cols;
  const k = Math.max(15, Math.floor(Math.min(h, w) / 20) | 1);
  const f = 4;
  const small = new cv.Mat();
  cv.resize(gray, small, new cv.Size(Math.ceil(w / f), Math.ceil(h / f)), 0, 0, cv.INTER_AREA);
  const ks = Math.max(5, Math.floor(k / f) | 1);
  const kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(ks, ks));
  const closed = new cv.Mat();
  cv.morphologyEx(small, closed, cv.MORPH_CLOSE, kernel);
  const background = new cv.Mat();
  cv.resize(closed, background, new cv.Size(w, h), 0, 0, cv.INTER_LINEAR);
  const flat = new cv.Mat();
  cv.divide(gray, background, flat, 255, -1);
  for (const m of [small, kernel, closed, background]) m.delete();
  return flat;
}

/** Otsu threshold on a flattened page: 255 on ink, 0 on paper. */
export function thresholdInk(cv, flat) {
  const blurred = new cv.Mat();
  cv.GaussianBlur(flat, blurred, new cv.Size(3, 3), 0, 0, cv.BORDER_DEFAULT);
  const ink = new cv.Mat();
  cv.threshold(blurred, ink, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU);
  const cleaned = new cv.Mat();
  cv.medianBlur(ink, cleaned, 3);
  blurred.delete();
  ink.delete();
  return cleaned;
}

function makeInkMask(cv, gray) {
  const flat = flattenLighting(cv, gray);
  const ink = thresholdInk(cv, flat);
  flat.delete();
  return ink;
}

/** Rotation (degrees) that makes the text lines horizontal: the trial angle with the sharpest row profile. */
export function estimateSkew(cv, ink, maxAngle = 10, step = 0.5) {
  const longest = Math.max(ink.rows, ink.cols);
  let small = ink;
  let ownsSmall = false;
  if (longest > 800) {
    const s = 800 / longest;
    small = new cv.Mat();
    cv.resize(ink, small, new cv.Size(0, 0), s, s, cv.INTER_AREA);
    ownsSmall = true;
  }
  let bestAngle = 0, bestScore = -Infinity;
  const count = Math.round((2 * maxAngle) / step) + 1;
  for (let i = 0; i < count; i++) {
    const angle = -maxAngle + i * step;
    const m = cv.getRotationMatrix2D(new cv.Point(small.cols / 2, small.rows / 2), angle, 1.0);
    const rotated = new cv.Mat();
    cv.warpAffine(small, rotated, m, new cv.Size(small.cols, small.rows), cv.INTER_NEAREST, cv.BORDER_CONSTANT, new cv.Scalar(0));
    const sums = new cv.Mat();
    cv.reduce(rotated, sums, 1, cv.REDUCE_SUM, cv.CV_32S);
    const data = sums.data32S;
    let mean = 0;
    for (let r = 0; r < data.length; r++) mean += data[r];
    mean /= data.length;
    let variance = 0;
    for (let r = 0; r < data.length; r++) variance += (data[r] - mean) ** 2;
    variance /= data.length;
    if (variance > bestScore) { bestScore = variance; bestAngle = angle; }
    m.delete(); rotated.delete(); sums.delete();
  }
  if (ownsSmall) small.delete();
  return bestAngle;
}

/**
 * Whole page: grayscale -> flatten lighting -> ink mask -> straighten -> line boxes.
 * Returns { gray, ink, angle, boxes } (gray and ink are Mats; call .delete() when finished).
 */
export function preparePage(cv, rgba, width, height) {
  const grayRaw = toGray(cv, rgba, width, height);
  const flat = flattenLighting(cv, grayRaw);
  const inkRaw = thresholdInk(cv, flat);
  flat.delete();
  const angle = estimateSkew(cv, inkRaw);
  let gray = grayRaw, ink = inkRaw;
  if (Math.abs(angle) > 1e-6) {
    const m = cv.getRotationMatrix2D(new cv.Point(grayRaw.cols / 2, grayRaw.rows / 2), angle, 1.0);
    gray = new cv.Mat();
    cv.warpAffine(grayRaw, gray, m, new cv.Size(grayRaw.cols, grayRaw.rows), cv.INTER_CUBIC, cv.BORDER_CONSTANT, new cv.Scalar(255));
    m.delete();
    ink = makeInkMask(cv, gray);
    grayRaw.delete();
    inkRaw.delete();
  }
  const boxes = detectLinesAdaptive(ink.data, ink.cols, ink.rows);
  return { gray, ink, angle, boxes };
}

// ---- one line -> recognizer input ----------------------------------------------------------

/** Crop one line with a small margin (same as src.line_detection.crop_line). Returns a Mat view. */
export function cropLine(cv, gray, box, pad = 6) {
  const y0 = Math.max(0, box.y0 - pad), y1 = Math.min(gray.rows, box.y1 + pad);
  const x0 = Math.max(0, box.x0 - pad), x1 = Math.min(gray.cols, box.x1 + pad);
  return gray.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0));
}

// np.percentile (linear interpolation) for uint8 data, via a histogram.
function percentile(data, q) {
  const hist = new Uint32Array(256);
  for (let i = 0; i < data.length; i++) hist[data[i]]++;
  const valueAt = (k) => {
    let cum = 0;
    for (let v = 0; v < 256; v++) { cum += hist[v]; if (cum > k) return v; }
    return 255;
  };
  const pos = (q / 100) * (data.length - 1);
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  const a = valueAt(lo), b = valueAt(hi);
  return a + (b - a) * (pos - lo);
}

/** Mirror of src.preprocess.normalize_line: Float32Array [IMG_H * imgW], ink = high (0..1). */
export function normalizeLine(cv, crop, imgW = 1024, imgH = IMG_H) {
  const newW = Math.min(imgW, Math.max(1, pyRound((crop.cols * imgH) / Math.max(crop.rows, 1))));
  const line = new cv.Mat();
  cv.resize(crop, line, new cv.Size(newW, imgH), 0, 0, cv.INTER_AREA);
  const px = line.data;
  const lo = percentile(px, 1), hi = percentile(px, 99);
  const canvas = new Uint8Array(imgH * imgW).fill(255);
  const stretch = hi - lo >= 20;
  for (let y = 0; y < imgH; y++) {
    for (let x = 0; x < newW; x++) {
      let v = px[y * newW + x];
      if (stretch) v = Math.trunc(Math.min(255, Math.max(0, (v - lo) * (255.0 / (hi - lo)))));
      canvas[y * imgW + x] = v;
    }
  }
  line.delete();
  const out = new Float32Array(imgH * imgW);
  for (let i = 0; i < out.length; i++) out[i] = (255 - canvas[i]) / 255;
  return out;
}

// ---- recognizer ------------------------------------------------------------------------

/** logits [T, B, C] (flat Float32Array) -> B strings, CTC greedy decoding. */
export function greedyDecode(logits, T, B, C, charset, blank = 0) {
  const texts = [];
  for (let b = 0; b < B; b++) {
    let prev = blank, out = "";
    for (let t = 0; t < T; t++) {
      const off = (t * B + b) * C;
      let best = 0, bestV = -Infinity;
      for (let c = 0; c < C; c++) if (logits[off + c] > bestV) { bestV = logits[off + c]; best = c; }
      if (best !== prev && best !== blank) out += charset[best - 1] ?? "";
      prev = best;
    }
    texts.push(out);
  }
  return texts;
}

/** Load the ONNX model + its model.json. `model` may be a URL/path or a Uint8Array. */
export async function createRecognizer(ort, model, meta) {
  const session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
  return {
    meta,
    /** inputs: array of Float32Array [IMG_H * IMG_W]; returns one string per input. */
    async recognize(inputs) {
      const B = inputs.length;
      const per = meta.img_h * meta.img_w;
      const data = new Float32Array(B * per);
      inputs.forEach((a, i) => data.set(a, i * per));
      const tensor = new ort.Tensor("float32", data, [B, 1, meta.img_h, meta.img_w]);
      const result = await session.run({ image: tensor });
      const logits = result.logits;
      const [T, , C] = logits.dims;
      return greedyDecode(logits.data, T, B, C, meta.charset, meta.blank);
    },
  };
}
