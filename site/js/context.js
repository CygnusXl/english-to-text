// Tidy-up rules and context-aware word correction with a small masked language model (DistilBERT).
// Mirror of the Python reference used to measure it (see docs/grammar_fix.md).

// ---- Stage A: rules (no download) ------------------------------------------------------------

/** Spacing only: none before , . ; : ! ? ) and none after ( ; contractions glued back together. */
export function detok(text) {
  return text
    .replace(/\s+([,.;:!?)])/g, "$1")
    .replace(/([(])\s+/g, "$1")
    .replace(/(?<=\w)\s*'\s*(?=(?:s|t|d|m|re|ve|ll)\b)/gi, "'")
    .replace(/\s+/g, " ")
    .trim();
}

/** Spacing, a lone "i" becomes "I", and a capital letter starts the text and every sentence. Line structure is kept. */
export function tidyLines(lines) {
  let start = true;
  return lines.map((line) => {
    const chars = [...detok(line).replace(/\bi\b(?=$|[\s',.;:!?)])/g, "I")];
    for (let k = 0; k < chars.length; k++) {
      const ch = chars[k];
      if (/[A-Za-z]/.test(ch)) {
        if (start) chars[k] = ch.toUpperCase();
        start = false;
      } else if (ch === "." || ch === "!" || ch === "?") {
        start = true;
      }
    }
    return chars.join("");
  });
}

// ---- WordPiece tokenizer for the uncased BERT vocabulary ---------------------------------------

export class WordPiece {
  constructor(vocabText) {
    this.vocab = new Map();
    vocabText.split("\n").forEach((w, i) => { w = w.replace(/\r$/, ""); if (w !== "") this.vocab.set(w, i); });
    this.unk = this.vocab.get("[UNK]");
    this.cls = this.vocab.get("[CLS]");
    this.sep = this.vocab.get("[SEP]");
    this.mask = this.vocab.get("[MASK]");
  }

  static basic(text) {
    const folded = text.toLowerCase().normalize("NFD").replace(/\p{Mn}/gu, "");
    const out = [];
    let cur = "";
    for (const c of folded) {
      if (/\s/u.test(c)) {
        if (cur) out.push(cur);
        cur = "";
      } else if (/\p{P}/u.test(c) || (c.charCodeAt(0) < 128 && !/[a-z0-9]/.test(c))) {
        if (cur) out.push(cur);
        cur = "";
        out.push(c);
      } else {
        cur += c;
      }
    }
    if (cur) out.push(cur);
    return out;
  }

  word(w) {
    if (w.length > 100) return [this.unk];
    const ids = [];
    let start = 0;
    while (start < w.length) {
      let end = w.length;
      let found = null;
      while (start < end) {
        const id = this.vocab.get((start ? "##" : "") + w.slice(start, end));
        if (id !== undefined) { found = id; break; }
        end--;
      }
      if (found === null) return [this.unk];
      ids.push(found);
      start = end;
    }
    return ids;
  }

  encode(text) {
    const ids = [];
    for (const w of WordPiece.basic(text)) ids.push(...this.word(w));
    return ids;
  }
}

// ---- Stage B: three passes with a masked language model -----------------------------------------
// 1. unknown words: close dictionary words, and splits into 2-3 common words ("isnoone" -> "is no one")
// 2. rare words (dictionary rank >= 12000, e.g. "jour"): close, more common words
// 3. common words that are single word pieces: one masked pass, alternatives one edit away ("four" -> "your")
// Each pass works on the output of the one before and never touches a word an earlier pass changed.

const TOKEN = /[A-Za-z']+|[^A-Za-z']+/g;
const ROW_BATCH = 16;

export const DEFAULTS = {
  ctx: 14, k: 6,
  lamEdit: 5, lamFreq: 0.1, delta: 1, minLen: 3, skipNames: true,
  lamSplit: 3, splitMinLen: 5, splitTop: 3,
  rareRank: 12000, rareLamEdit: 3, rareLamFreq: 0.1, rareDelta: 6,
  rwLamEdit: 2, rwLamFreq: 0.3, rwDelta: 6, rwK: 8,
};

const tokensOf = (line) => [...line.matchAll(TOKEN)].map((m) => ({ text: m[0], start: m.index, end: m.index + m[0].length }));

function matchCase(original, word) {
  if (original === original.toUpperCase() && original.length > 1) return word.toUpperCase();
  return /[A-Z]/.test(original[0]) ? word.charAt(0).toUpperCase() + word.slice(1) : word;
}

/** reps: [{start, end, text, original}] ascending. marks: [{start, end, original}]. Returns the new line and marks. */
export function applyReplacements(line, marks, reps) {
  let out = "", pos = 0;
  for (const r of reps) { out += line.slice(pos, r.start) + r.text; pos = r.end; }
  out += line.slice(pos);
  const moved = (index) => reps.reduce((sum, r) => (r.end <= index ? sum + r.text.length - (r.end - r.start) : sum), 0);
  const next = marks.map((m) => ({ start: m.start + moved(m.start), end: m.end + moved(m.start), original: m.original }));
  let delta = 0;
  for (const r of reps) {
    next.push({ start: r.start + delta, end: r.start + delta + r.text.length, original: r.original });
    delta += r.text.length - (r.end - r.start);
  }
  return { line: out, marks: next.sort((a, b) => a.start - b.start) };
}

const isFree = (marks, start, end) => !marks.some((m) => m.start < end && start < m.end);

export class ContextFixer {
  /** corrector: a TextCorrector (dictionary). session: onnxruntime session of the masked language model. */
  constructor({ corrector, tokenizer, session, ort, options = {} }) {
    this.dict = corrector;
    this.tok = tokenizer;
    this.session = session;
    this.ort = ort;
    this.o = { ...DEFAULTS, ...options };
    this.total = corrector.counts.reduce((a, b) => a + b, 0);
  }

  flog(word) {
    return Math.log((this.dict.countOf(word) || 1) / this.total);
  }

  async run(rows) {
    const width = Math.max(...rows.map((r) => r.length));
    const ids = new BigInt64Array(rows.length * width);
    const att = new BigInt64Array(rows.length * width);
    rows.forEach((r, i) => r.forEach((id, j) => { ids[i * width + j] = BigInt(id); att[i * width + j] = 1n; }));
    const T = this.ort.Tensor;
    const result = await this.session.run({
      input_ids: new T("int64", ids, [rows.length, width]),
      attention_mask: new T("int64", att, [rows.length, width]),
    });
    return { data: result.logits.data, width, vocab: result.logits.dims[2] };
  }

  /** log P(true id) at one position of one row. */
  static logProb({ data, width, vocab }, row, pos, truth) {
    const base = (row * width + pos) * vocab;
    let max = -Infinity;
    for (let v = 0; v < vocab; v++) if (data[base + v] > max) max = data[base + v];
    let sum = 0;
    for (let v = 0; v < vocab; v++) sum += Math.exp(data[base + v] - max);
    return data[base + truth] - max - Math.log(sum);
  }

  /** Sum of log P(piece) for each candidate, masking each piece and the later pieces of the same candidate. */
  async scores(left, names, right) {
    const o = this.o, tok = this.tok;
    const L = tok.encode(left.toLowerCase()).slice(-o.ctx);
    const R = tok.encode(right.toLowerCase()).slice(0, o.ctx);
    const rows = [];
    names.forEach((name, owner) => {
      const pieces = tok.encode(name);
      const p0 = 1 + L.length;
      pieces.forEach((truth, j) => {
        const ids = [tok.cls, ...L, ...pieces, ...R, tok.sep];
        for (let q = p0 + j; q < p0 + pieces.length; q++) ids[q] = tok.mask;
        rows.push({ ids, pos: p0 + j, truth, owner });
      });
    });
    const out = new Array(names.length).fill(0);
    for (let a = 0; a < rows.length; a += ROW_BATCH) {
      const batch = rows.slice(a, a + ROW_BATCH);
      const result = await this.run(batch.map((r) => r.ids));
      batch.forEach((r, i) => { out[r.owner] += ContextFixer.logProb(result, i, r.pos, r.truth); });
    }
    return out;
  }

  static sentenceStart(toks, ti, lines, li) {
    const before = toks.slice(0, ti).join("").trim();
    if (before) return ".!?".includes(before[before.length - 1]);
    if (li === 0) return true;
    const prev = lines[li - 1].trimEnd();
    return prev === "" || ".!?".includes(prev[prev.length - 1]);
  }

  context(plain, ti, lines, li) {
    let left = plain.slice(0, ti).join("");
    let right = plain.slice(ti + 1).join("");
    if (li > 0) left = lines[li - 1] + " " + left;
    if (li + 1 < lines.length) right = right + " " + lines[li + 1];
    return [left.toLowerCase(), right.toLowerCase()];
  }

  /** Shared by passes 1 and 2: score "names" (the word first) and take the best if it clearly beats the word. */
  async passScored(lines, marks, work, label, onProgress) {
    const results = lines.map(() => []);
    for (let n = 0; n < work.length; n++) {
      onProgress(label, n, work.length);
      const w = work[n];
      const [left, right] = this.context(w.plain, w.ti, lines, w.li);
      const lm = await this.scores(left, w.names, right);
      const score = w.names.map((_, i) => w.score(lm[i], i));
      let best = 1;
      for (let i = 2; i < w.names.length; i++) if (score[i] > score[best]) best = i;
      if (score[best] - score[0] > w.delta) {
        results[w.li].push({ start: w.tok.start, end: w.tok.end, text: matchCase(w.tok.text, w.names[best]), original: w.tok.text });
      }
    }
    onProgress(label, work.length, work.length);
    return lines.map((line, li) => applyReplacements(line, marks[li], results[li]));
  }

  async passUnknown(lines, marks, onProgress) {
    const o = this.o, dict = this.dict, work = [];
    lines.forEach((line, li) => {
      const toks = tokensOf(line), plain = toks.map((t) => t.text);
      toks.forEach((tok, ti) => {
        const t = tok.text;
        if (!/[A-Za-z]/.test(t[0]) || t.includes("'") || t.length < o.minLen || dict.has(t)) return;
        if (o.skipNames && /[A-Z]/.test(t[0]) && !ContextFixer.sentenceStart(plain, ti, lines, li)) return;
        const lw = t.toLowerCase();
        const names = [lw], eds = [0], spaces = [0], freq = [this.flog(lw)];
        for (const c of dict.candidates(lw, o.k)) { names.push(c.word); eds.push(c.distance); spaces.push(0); freq.push(this.flog(c.word)); }
        if (lw.length >= o.splitMinLen) {
          for (const s of dict.splits(lw, o.splitTop)) {
            const parts = s.split(" ");
            names.push(s); eds.push(0); spaces.push(parts.length - 1);
            freq.push(parts.reduce((sum, p) => sum + this.flog(p), 0) / parts.length);
          }
        }
        if (names.length === 1) return;
        work.push({
          li, ti, tok, plain, names, delta: o.delta,
          score: (lm, i) => lm - o.lamEdit * eds[i] - o.lamSplit * spaces[i] + o.lamFreq * freq[i],
        });
      });
    });
    return this.passScored(lines, marks, work, "unknown words", onProgress);
  }

  async passRare(lines, marks, onProgress) {
    const o = this.o, dict = this.dict, work = [];
    lines.forEach((line, li) => {
      const toks = tokensOf(line), plain = toks.map((t) => t.text);
      toks.forEach((tok, ti) => {
        const t = tok.text, lw = t.toLowerCase();
        if (!/[A-Za-z]/.test(t[0]) || t.includes("'") || t.length < 3 || !dict.has(lw) || dict.rankOf(lw) < o.rareRank) return;
        if (!isFree(marks[li], tok.start, tok.end)) return;
        if (/[A-Z]/.test(t[0]) && !ContextFixer.sentenceStart(plain, ti, lines, li)) return;
        const cands = dict.candidates(lw, o.k);
        if (!cands.length) return;
        const names = [lw, ...cands.map((c) => c.word)], eds = [0, ...cands.map((c) => c.distance)];
        work.push({
          li, ti, tok, plain, names, delta: o.rareDelta,
          score: (lm, i) => lm - o.rareLamEdit * eds[i] + o.rareLamFreq * this.flog(names[i]),
        });
      });
    });
    return this.passScored(lines, marks, work, "rare words", onProgress);
  }

  async passCommon(lines, marks, onProgress) {
    const o = this.o, dict = this.dict, tok = this.tok, items = [];
    const single = (w) => { const ids = tok.word(w); return ids.length === 1 && ids[0] !== tok.unk ? ids[0] : null; };
    lines.forEach((line, li) => {
      const toks = tokensOf(line), plain = toks.map((t) => t.text);
      toks.forEach((token, ti) => {
        const t = token.text, lw = t.toLowerCase();
        if (!/[A-Za-z]/.test(t[0]) || t.includes("'") || t.length < 3 || !dict.has(lw)) return;
        if (!isFree(marks[li], token.start, token.end)) return;
        if (/[A-Z]/.test(t[0]) && !ContextFixer.sentenceStart(plain, ti, lines, li)) return;
        const oid = single(lw);
        if (oid === null) return;
        const cands = dict.candidates(lw, o.rwK, { maxDistance: 1, only: (w) => single(w) !== null });
        if (!cands.length) return;
        const [left, right] = this.context(plain, ti, lines, li);
        const L = tok.encode(left).slice(-o.ctx), R = tok.encode(right).slice(0, o.ctx);
        items.push({ li, token, lw, oid, ids: [tok.cls, ...L, tok.mask, ...R, tok.sep], pos: 1 + L.length, cands: cands.map((c) => ({ ...c, id: single(c.word) })) });
      });
    });
    const results = lines.map(() => []);
    for (let a = 0; a < items.length; a += ROW_BATCH) {
      onProgress("common words", a, items.length);
      const batch = items.slice(a, a + ROW_BATCH);
      const result = await this.run(batch.map((x) => x.ids));
      batch.forEach((x, i) => {
        const s0 = ContextFixer.logProb(result, i, x.pos, x.oid) + o.rwLamFreq * this.flog(x.lw);
        let best = null, bs = -Infinity;
        for (const c of x.cands) {
          const sc = ContextFixer.logProb(result, i, x.pos, c.id) - o.rwLamEdit * c.distance + o.rwLamFreq * this.flog(c.word);
          if (sc > bs) { bs = sc; best = c.word; }
        }
        if (bs - s0 > o.rwDelta) results[x.li].push({ start: x.token.start, end: x.token.end, text: matchCase(x.token.text, best), original: x.token.text });
      });
    }
    onProgress("common words", items.length, items.length);
    return lines.map((line, li) => applyReplacements(line, marks[li], results[li].sort((p, q) => p.start - q.start)));
  }

  /**
   * Returns { lines, marks }: the fixed lines and, per line, the words that were changed
   * as {start, end, original}. onProgress(stageName, done, total) is called as it works.
   */
  async fixLines(rawLines, onProgress = () => {}) {
    let lines = rawLines.map(detok);
    let marks = lines.map(() => []);
    for (const pass of [this.passUnknown, this.passRare, this.passCommon]) {
      const res = await pass.call(this, lines, marks, onProgress);
      lines = res.map((r) => r.line);
      marks = res.map((r) => r.marks);
    }
    return { lines, marks };
  }
}

/** Fallback when the language model is unavailable: the plain dictionary fix, with the same {lines, marks} result. */
export function dictionaryFix(rawLines, corrector) {
  const lines = [], marks = [];
  rawLines.map(detok).forEach((line) => {
    const reps = [];
    for (const t of tokensOf(line)) {
      if (!/[A-Za-z]/.test(t.text[0])) continue;
      const fixed = corrector.fixWord(t.text);
      if (fixed !== t.text) reps.push({ start: t.start, end: t.end, text: fixed, original: t.text });
    }
    const res = applyReplacements(line, [], reps);
    lines.push(res.line);
    marks.push(res.marks);
  });
  return { lines, marks };
}
