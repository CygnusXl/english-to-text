// Run with:  node --test tests/js/context.test.mjs
// Compares the JavaScript tokenizer, tidy rules and candidate search with the Python reference
// (fixtures were written by the Python code that was used to measure the feature).
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { WordPiece, detok, tidyLines, applyReplacements } from "../../site/js/context.js";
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

test("splits cut merged words into common words", () => {
  const dict = new TextCorrector(dictText);
  assert.ok(dict.splits("isnoone", 3).includes("is no one"));
  assert.ok(dict.splits("writtenentirely", 3).includes("written entirely"));
  assert.deepEqual(dict.splits("xqzvk", 3), []);
});

test("candidates never include the word itself, and can be filtered", () => {
  const dict = new TextCorrector(dictText);
  assert.ok(!dict.candidates("jour", 8, { maxDistance: 2 }).some((c) => c.word === "jour"));
  assert.ok(dict.candidates("jour", 8, { maxDistance: 1 }).some((c) => c.word === "your"));
  assert.deepEqual(dict.candidates("jour", 8, { maxDistance: 1, only: (w) => w === "four" }).map((c) => c.word), ["four"]);
  assert.ok(dict.rankOf("your") < dict.rankOf("jour"));
});

test("applyReplacements keeps earlier marks in place and shifts later ones", () => {
  const first = applyReplacements("isnoone to hear jou", [], [
    { start: 0, end: 7, text: "is no one", original: "isnoone" },
    { start: 16, end: 19, text: "you", original: "jou" },
  ]);
  assert.equal(first.line, "is no one to hear you");
  assert.deepEqual(first.marks.map((m) => [first.line.slice(m.start, m.end), m.original]), [["is no one", "isnoone"], ["you", "jou"]]);
  const second = applyReplacements(first.line, first.marks, [{ start: 10, end: 12, text: "two", original: "to" }]);
  assert.equal(second.line, "is no one two hear you");
  assert.deepEqual(second.marks.map((m) => second.line.slice(m.start, m.end)), ["is no one", "two", "you"]);
});
