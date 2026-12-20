// Offline word correction: mirror of src/correct.py (SymSpell-style, edit distance <= 2).
// A word is changed only if it is not in the dictionary, has at least `minLen` letters, and a
// dictionary word is within `maxDistance` edits. Among the closest, the most frequent word wins.

const TOKEN = /[A-Za-z']+|[^A-Za-z']+/g;

function letterMask(word) {
  let mask = 0;
  for (let i = 0; i < word.length; i++) {
    const c = word.charCodeAt(i) - 97;
    if (c >= 0 && c < 26) mask |= 1 << c;
  }
  return mask;
}

function popcount(x) {
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

// Optimal-string-alignment distance; returns maxDistance + 1 as soon as it must exceed the limit.
function osaDistance(a, b, maxDistance) {
  const la = a.length, lb = b.length;
  if (Math.abs(la - lb) > maxDistance) return maxDistance + 1;
  let prev2 = new Array(lb + 1).fill(0);
  let prev = Array.from({ length: lb + 1 }, (_, j) => j);
  for (let i = 1; i <= la; i++) {
    const cur = new Array(lb + 1);
    cur[0] = i;
    let rowMin = cur[0];
    for (let j = 1; j <= lb; j++) {
      const cost = a.charCodeAt(i - 1) === b.charCodeAt(j - 1) ? 0 : 1;
      let v = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost);
      if (i > 1 && j > 1 && a.charCodeAt(i - 1) === b.charCodeAt(j - 2) && a.charCodeAt(i - 2) === b.charCodeAt(j - 1)) {
        v = Math.min(v, prev2[j - 2] + 1);
      }
      cur[j] = v;
      if (v < rowMin) rowMin = v;
    }
    if (rowMin > maxDistance) return maxDistance + 1;
    prev2 = prev;
    prev = cur;
  }
  return prev[lb];
}

export class TextCorrector {
  constructor(dictionaryText, { maxDistance = 2, minLen = 4 } = {}) {
    this.maxDistance = maxDistance;
    this.minLen = minLen;
    this.words = [];
    this.counts = [];
    this.set = new Set();
    this.countMap = new Map();
    this.rankMap = new Map();
    for (const line of dictionaryText.split("\n")) {
      const [word, count] = line.trim().split(" ");
      if (!word) continue;
      this.words.push(word);
      this.counts.push(Number(count));
      this.set.add(word);
      this.countMap.set(word, Number(count));
      this.rankMap.set(word, this.words.length - 1);
    }
    this.masks = Int32Array.from(this.words, letterMask);
    this.byLength = new Map();
    this.words.forEach((w, i) => {
      if (!this.byLength.has(w.length)) this.byLength.set(w.length, []);
      this.byLength.get(w.length).push(i);
    });
    this.cache = new Map();
  }

  lookup(word) {
    const q = word.toLowerCase();
    if (this.cache.has(q)) return this.cache.get(q);
    const qm = letterMask(q);
    let bestWord = null, bestDist = this.maxDistance + 1, bestCount = -1;
    for (let len = q.length - this.maxDistance; len <= q.length + this.maxDistance; len++) {
      const bucket = this.byLength.get(len);
      if (!bucket) continue;
      for (const i of bucket) {
        if (popcount(qm ^ this.masks[i]) > 2 * this.maxDistance) continue; // cheap reject
        const d = osaDistance(q, this.words[i], Math.min(bestDist, this.maxDistance));
        if (d > this.maxDistance) continue;
        if (d < bestDist || (d === bestDist && this.counts[i] > bestCount)) {
          bestWord = this.words[i]; bestDist = d; bestCount = this.counts[i];
        }
      }
    }
    this.cache.set(q, bestWord);
    return bestWord;
  }

  countOf(word) {
    return this.countMap.get(word) || 0;
  }

  has(word) {
    return this.set.has(word.toLowerCase());
  }

  /** Position in the frequency list (0 = most common), or undefined for an unknown word. */
  rankOf(word) {
    return this.rankMap.get(word.toLowerCase());
  }

  /**
   * Up to k dictionary words within maxDistance edits, closest first, ties broken by frequency: [{word, distance, count}].
   * The word itself is never returned. `only(word)` can filter the candidates before the top k are taken.
   */
  candidates(word, k = 6, { maxDistance = this.maxDistance, only = null } = {}) {
    const q = word.toLowerCase();
    const qm = letterMask(q);
    const found = [];
    for (let len = q.length - maxDistance; len <= q.length + maxDistance; len++) {
      const bucket = this.byLength.get(len);
      if (!bucket) continue;
      for (const i of bucket) {
        if (popcount(qm ^ this.masks[i]) > 2 * maxDistance) continue;
        const w = this.words[i];
        if (w === q || (only && !only(w))) continue;
        const d = osaDistance(q, w, maxDistance);
        if (d <= maxDistance) found.push({ word: w, distance: d, count: this.counts[i] });
      }
    }
    found.sort((a, b) => a.distance - b.distance || b.count - a.count);
    return found.slice(0, k);
  }

  /** Ways to cut an unknown token into 2 or 3 common words, most likely first: ["is no one", ...]. */
  splits(word, top = 3, commonWords = 30000) {
    const ok = (p) => (this.rankMap.get(p) ?? Infinity) < commonWords && (p.length >= 2 || p === "a" || p === "i");
    const found = [];
    for (let i = 1; i < word.length; i++) {
      const a = word.slice(0, i);
      if (ok(a) && ok(word.slice(i))) found.push([a, word.slice(i)]);
      for (let j = i + 1; j < word.length; j++) {
        const b = word.slice(i, j), c = word.slice(j);
        if (ok(a) && ok(b) && ok(c)) found.push([a, b, c]);
      }
    }
    const total = this.total ?? (this.total = this.counts.reduce((x, y) => x + y, 0));
    const score = (parts) => parts.reduce((sum, p) => sum + Math.log(this.countMap.get(p) / total), 0);
    found.sort((x, y) => score(y) - score(x));
    return found.slice(0, top).map((p) => p.join(" "));
  }

  fixWord(word) {
    if (word.length < this.minLen || this.set.has(word.toLowerCase())) return word;
    const fixed = this.lookup(word);
    if (!fixed) return word;
    return /[A-Z]/.test(word[0]) ? fixed.charAt(0).toUpperCase() + fixed.slice(1) : fixed;
  }

  fixText(text) {
    return (text.match(TOKEN) || []).map((t) => (/[A-Za-z]/.test(t[0]) ? this.fixWord(t) : t)).join("");
  }
}
