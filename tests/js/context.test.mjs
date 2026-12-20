// Run with:  node --test tests/js/context.test.mjs
// Compares the JavaScript tokenizer, tidy rules and candidate search with the Python reference
// (fixtures were written by the Python code that was used to measure the feature).
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { WordPiece, detok, tidyLines } from "../../site/js/context.js";
import { TextCorrector } from "../../site/js/correct.js";

const fx = JSON.parse(readFileSync(new URL("./fixtures/context.json", import.meta.url)));
const vocab = readFileSync(new URL("../../site/lm/vocab.txt", import.meta.url), "utf8");
const dictText = readFileSync(new URL("../../site/data/frequency_dictionary_en_82_765.txt", import.meta.url), "utf8");

test("WordPiece gives the same ids as the Python tokenizer", () => {
  const wp = new WordPiece(vocab);
  for (const { text, ids } of fx.tokens) assert.deepEqual(wp.encode(text), ids, text);
});

test("special tokens have the BERT ids", () => {
  const wp = new WordPiece(vocab);
  assert.deepEqual([wp.cls, wp.sep, wp.mask, wp.unk], [101, 102, 103, 100]);
});

test("detok fixes spacing around punctuation and contractions", () => {
  for (const { in: input, out } of fx.detok) assert.equal(detok(input), out);
});

test("tidyLines matches Python: capitals, lone i, spacing", () => {
  assert.deepEqual(tidyLines(fx.tidy.in), fx.tidy.out);
});

test("tidyLines keeps names and carries a sentence end across lines", () => {
  assert.deepEqual(tidyLines(["we met John .", "he was kind"]), ["We met John.", "He was kind"]);
  assert.deepEqual(tidyLines(["we met John", "and he was kind"]), ["We met John", "and he was kind"]);
});

test("candidate search gives the same words in the same order as SymSpell", () => {
  const dict = new TextCorrector(dictText);
  let different = 0;
  for (const { word, cands } of fx.candidates) {
    const got = dict.candidates(word, 6).map((c) => [c.word, c.distance]);
    if (JSON.stringify(got) !== JSON.stringify(cands)) different++;
  }
  // SymSpell only indexes the first 7 letters of long words, so a rare tie can differ.
  assert.ok(different <= Math.ceil(fx.candidates.length * 0.03), `${different} of ${fx.candidates.length} differ`);
});
