// Text-line detection on a binary ink mask. This is a step-by-step mirror of
// detect_lines_adaptive() in src/line_detection.py (plain arrays, no OpenCV needed here).
// ink: Uint8Array (row-major, 0 = paper, non-zero = ink), width, height.

// Python's round() rounds halves to the nearest even number; Math.round does not.
export function pyRound(x) {
  const r = Math.round(x);
  return Math.abs(x - Math.trunc(x)) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

export function gaussianSmooth(values, sigma) {
  const radius = Math.max(1, pyRound(3 * sigma));
  const kernel = new Float64Array(2 * radius + 1);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-0.5 * (i / sigma) ** 2);
    kernel[i + radius] = v;
    sum += v;
  }
  for (let i = 0; i < kernel.length; i++) kernel[i] /= sum;
  const n = values.length;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let acc = 0;
    for (let j = -radius; j <= radius; j++) {
      const k = Math.min(n - 1, Math.max(0, i + j)); // edge padding
      acc += values[k] * kernel[j + radius];
    }
    out[i] = acc;
  }
  return out;
}

export function estimateLinePitch(profile, minFraction = 0.012, maxFraction = 0.3) {
  const h = profile.length;
  const x = gaussianSmooth(profile, Math.max(1.0, h * 0.002));
  let mean = 0;
  for (let i = 0; i < h; i++) mean += x[i];
  mean /= h;
  let denom = 0;
  for (let i = 0; i < h; i++) { x[i] -= mean; denom += x[i] * x[i]; }
  const lo = Math.max(2, Math.floor(h * minFraction));
  const hi = Math.max(3, Math.floor(h * maxFraction));
  if (denom <= 0 || hi >= h) return Math.max(2, Math.floor(h * 0.05));
  const acf = new Float64Array(hi - lo + 1);
  let best = -Infinity, bestIdx = 0;
  for (let lag = lo; lag <= hi; lag++) {
    let dot = 0;
    for (let i = 0; i + lag < h; i++) dot += x[i] * x[i + lag];
    const v = dot / denom;
    acf[lag - lo] = v;
    if (v > best) { best = v; bestIdx = lag - lo; }
  }
  for (let i = 1; i < acf.length - 1; i++) {
    if (acf[i] >= acf[i - 1] && acf[i] > acf[i + 1] && acf[i] >= 0.6 * best) return lo + i;
  }
  return lo + bestIdx;
}

// np.percentile with linear interpolation.
function percentileOf(values, q) {
  const s = Float64Array.from(values).sort();
  const pos = (q / 100) * (s.length - 1);
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

function median(values) {
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function boxForRows(ink, width, y0, y1) {
  let first = -1, last = -1;
  for (let x = 0; x < width; x++) {
    let any = false;
    for (let y = y0; y < y1; y++) if (ink[y * width + x]) { any = true; break; }
    if (any) { if (first < 0) first = x; last = x; }
  }
  return first < 0 ? null : { x0: first, y0, x1: last + 1, y1 };
}

export function detectLinesAdaptive(ink, width, height, opts = {}) {
  const { marginFraction = 0.03, clipPercentile = 80, minDip = 0.2, minHeightRatio = 0.25, edgeFraction = 0.1 } = opts;
  const w = width, h = height;
  const m = Math.floor(w * marginFraction);
  const c0 = w - 2 * m > 10 ? m : 0;
  const c1 = w - 2 * m > 10 ? w - m : w;
  const profile = new Float64Array(h);
  let maxProfile = 0;
  for (let y = 0; y < h; y++) {
    let count = 0;
    for (let x = c0; x < c1; x++) if (ink[y * w + x]) count++;
    profile[y] = count;
    if (count > maxProfile) maxProfile = count;
  }
  if (maxProfile <= 0) return [];
  // Very heavy rows (page edges, ruled lines, shadows) must not swamp the real text lines.
  const cap = percentileOf(profile, clipPercentile);
  for (let y = 0; y < h; y++) if (profile[y] > cap) profile[y] = cap;
  if (cap <= 0) return [];

  const pitch = estimateLinePitch(profile);
  const smooth = gaussianSmooth(profile, Math.max(1.0, pitch / 6.0));

  const cand = [];
  for (let i = 1; i < h - 1; i++) if (smooth[i] > smooth[i - 1] && smooth[i] >= smooth[i + 1]) cand.push(i);
  let kept = [];
  for (const i of [...cand].sort((a, b) => smooth[b] - smooth[a])) {
    if (kept.every((k) => Math.abs(i - k) >= 0.7 * pitch)) kept.push(i);
  }
  kept.sort((a, b) => a - b);
  if (!kept.length) return [];

  let changed = true;
  while (changed && kept.length > 1) {
    changed = false;
    let worst = null, worstDip = minDip;
    for (let q = 0; q < kept.length - 1; q++) {
      const a = kept[q], b = kept[q + 1];
      const lower = Math.min(smooth[a], smooth[b]);
      let valley = Infinity;
      for (let i = a; i <= b; i++) if (smooth[i] < valley) valley = smooth[i];
      const dip = lower > 0 ? (lower - valley) / lower : 0.0;
      if (dip < worstDip) { worst = [a, b]; worstDip = dip; }
    }
    if (worst) {
      const [a, b] = worst;
      kept = kept.filter((v) => v !== (smooth[a] < smooth[b] ? a : b));
      changed = true;
    }
  }

  const medianPeak = median(kept.map((i) => smooth[i]));
  kept = kept.filter((i) => smooth[i] >= minHeightRatio * medianPeak);
  if (!kept.length) return [];

  const cuts = [];
  for (let q = 0; q < kept.length - 1; q++) {
    const a = kept[q], b = kept[q + 1];
    let arg = a;
    for (let i = a; i <= b; i++) if (smooth[i] < smooth[arg]) arg = i; // first minimum
    cuts.push(arg);
  }
  let top = kept[0];
  while (top > 0 && smooth[top] > edgeFraction * smooth[kept[0]]) top--;
  let bottom = kept[kept.length - 1];
  while (bottom < h - 1 && smooth[bottom] > edgeFraction * smooth[kept[kept.length - 1]]) bottom++;
  const edges = [top, ...cuts, bottom + 1];

  const boxes = [];
  for (let q = 0; q < edges.length - 1; q++) {
    const y0 = edges[q], y1 = edges[q + 1];
    const box = boxForRows(ink, w, y0, y1);
    if (box && y1 - y0 >= 3) boxes.push(box);
  }
  return boxes;
}
