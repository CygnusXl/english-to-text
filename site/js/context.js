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

// ---- Stage B: out-of-dictionary words re-scored with the language model ------------------------

const TOKEN = /[A-Za-z']+|[^A-Za-z']+/g;
const ROW_BATCH = 16;

export const DEFAULTS = { ctx: 14, k: 6, lamEdit: 5, lamFreq: 0.1, delta: 1, minLen: 3, skipNames: true };

export class ContextFixer {
  /** corrector: a TextCorrector (dictionary). session: onnxruntime session of the masked language model. */
  constructor({ corrector, tokenizer, session, ort, options = {} }) {
    this.corrector = corrector;
    this.tok = tokenizer;
    this.session = session;
    this.ort = ort;
    this.o = { ...DEFAULTS, ...options };
    this.total = corrector.counts.reduce((a, b) => a + b, 0);
  }

  /** Sum of log P(piece) for each candidate, masking each piece and the later pieces of the same word. */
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
      const width = Math.max(...batch.map((r) => r.ids.length));
      const ids = new BigInt64Array(batch.length * width);
      const att = new BigInt64Array(batch.length * width);
      batch.forEach((r, i) => r.ids.forEach((id, j) => { ids[i * width + j] = BigInt(id); att[i * width + j] = 1n; }));
      const T = this.ort.Tensor;
      const result = await this.session.run({
        input_ids: new T("int64", ids, [batch.length, width]),
        attention_mask: new T("int64", att, [batch.length, width]),
      });
      const logits = result.logits.data;
      const V = result.logits.dims[2];
      batch.forEach((r, i) => {
        const base = (i * width + r.pos) * V;
        let max = -Infinity;
        for (let v = 0; v < V; v++) if (logits[base + v] > max) max = logits[base + v];
        let sum = 0;
        for (let v = 0; v < V; v++) sum += Math.exp(logits[base + v] - max);
        out[r.owner] += logits[base + r.truth] - max - Math.log(sum);
      });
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

  /** Returns the corrected lines. onProgress(done, total) is called after each unknown word. */
  async fixLines(rawLines, onProgress = () => {}) {
    const o = this.o, dict = this.corrector;
    const lines = rawLines.map(detok);
    const plan = [];
    lines.forEach((line, li) => {
      const toks = line.match(TOKEN) || [];
      toks.forEach((t, ti) => {
        if (!/[A-Za-z]/.test(t[0]) || t.includes("'") || t.length < o.minLen || dict.has(t)) return;
        if (o.skipNames && /[A-Z]/.test(t[0]) && !ContextFixer.sentenceStart(toks, ti, lines, li)) return;
        plan.push({ li, ti, t, toks });
      });
    });
    const replaced = new Map();
    let done = 0;
    for (const { li, ti, t, toks } of plan) {
      onProgress(done++, plan.length);
      const cands = dict.candidates(t, o.k);
      if (!cands.length) continue;
      const lw = t.toLowerCase();
      const names = [lw, ...cands.map((c) => c.word)];
      const eds = [0, ...cands.map((c) => c.distance)];
      let left = toks.slice(0, ti).join("");
      let right = toks.slice(ti + 1).join("");
      if (li > 0) left = lines[li - 1] + " " + left;
      if (li + 1 < lines.length) right = right + " " + lines[li + 1];
      const lm = await this.scores(left, names, right);
      const comb = names.map((n, i) => lm[i] - o.lamEdit * eds[i] + o.lamFreq * Math.log((dict.countOf(n) || 1) / this.total));
      let best = 1;
      for (let i = 2; i < names.length; i++) if (comb[i] > comb[best]) best = i;
      if (comb[best] - comb[0] > o.delta) {
        let w = names[best];
        if (t === t.toUpperCase() && t.length > 1) w = w.toUpperCase();
        else if (/[A-Z]/.test(t[0])) w = w.charAt(0).toUpperCase() + w.slice(1);
        replaced.set(li + ":" + ti, w);
      }
    }
    onProgress(plan.length, plan.length);
    return lines.map((line, li) => (line.match(TOKEN) || []).map((t, ti) => replaced.get(li + ":" + ti) ?? t).join(""));
  }
}
