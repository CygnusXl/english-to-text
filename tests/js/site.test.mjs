// Run with:  node --test tests/js/site.test.mjs     (needs Node 18+, no npm packages)
import test from "node:test";
import assert from "node:assert/strict";
import { detectLinesAdaptive, gaussianSmooth, pyRound } from "../../site/js/lines.js";
import { TextCorrector } from "../../site/js/correct.js";
import { greedyDecode } from "../../site/js/pipeline.js";

function syntheticInk(nLines, edgeBar = false) {
  const w = 420, h = 700;
  const ink = new Uint8Array(w * h);
  let seed = 12345;
  const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let k = 0; k < nLines; k++) {
    const top = 60 + k * 95;
    for (let y = top; y < top + 34; y++) for (let x = 40; x < 380; x++) if (rnd() > 0.45) ink[y * w + x] = 255;
  }
  if (edgeBar) for (let y = 8; y < 12; y++) ink.fill(255, y * w, (y + 1) * w);
  return { ink, w, h };
}

test("pyRound rounds halves to even like Python", () => {
  assert.equal(pyRound(0.5), 0);
  assert.equal(pyRound(1.5), 2);
  assert.equal(pyRound(2.5), 2);
  assert.equal(pyRound(2.4), 2);
});

test("gaussianSmooth keeps the total and is symmetric", () => {
  const x = new Float64Array(41); x[20] = 1;
  const y = gaussianSmooth(x, 2);
  assert.ok(Math.abs(y.reduce((a, b) => a + b, 0) - 1) < 1e-9);
  assert.ok(Math.abs(y[18] - y[22]) < 1e-12);
});

test("finds each synthetic line once, top to bottom", () => {
  const { ink, w, h } = syntheticInk(6);
  const boxes = detectLinesAdaptive(ink, w, h);
  assert.equal(boxes.length, 6);
  boxes.forEach((b, k) => { const c = 60 + k * 95 + 17; assert.ok(b.y0 <= c && c <= b.y1); });
});

test("a full-width bar does not break detection", () => {
  const { ink, w, h } = syntheticInk(6, true);
  assert.ok([6, 7].includes(detectLinesAdaptive(ink, w, h).length));
});

test("blank page gives no lines", () => {
  assert.deepEqual(detectLinesAdaptive(new Uint8Array(300 * 300), 300, 300), []);
});

test("corrector fixes near misses, keeps known and short words, keeps case", () => {
  const c = new TextCorrector("the 1000\nquick 500\nbrown 400\nfox 300\njumped 200\nover 900\nlazy 100\ndog 700\n");
  assert.equal(c.fixText("the quikc brown fox jumpd over"), "the quick brown fox jumped over");
  assert.equal(c.fixText("Quikc dog"), "Quick dog");
  assert.equal(c.fixText("xyz"), "xyz"); // shorter than 4 letters: untouched
  assert.equal(c.fixText("zzzzzzzz"), "zzzzzzzz"); // nothing within 2 edits: untouched
});

test("greedy CTC decode collapses repeats and drops blanks", () => {
  // classes: 0 blank, 1 'a', 2 'b'; one sequence: a a blank a b b -> "aab"
  const seq = [1, 1, 0, 1, 2, 2], C = 3, T = seq.length;
  const logits = new Float32Array(T * C);
  seq.forEach((c, t) => { logits[t * C + c] = 5; });
  assert.deepEqual(greedyDecode(logits, T, 1, C, "ab"), ["aab"]);
});
