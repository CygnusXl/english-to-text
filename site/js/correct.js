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
    for (const line of dictionaryText.split("\n")) {
      const [word, count] = line.trim().split(" ");
      if (!word) continue;
      this.words.push(word);
      this.counts.push(Number(count));
      this.set.add(word);
      this.countMap.set(word, Number(count));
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

  /** Up to k dictionary words within maxDistance edits, closest first, ties broken by frequency: [{word, distance, count}]. */
  candidates(word, k = 6) {
    const q = word.toLowerCase();
    const qm = letterMask(q);
    const found = [];
    for (let len = q.length - this.maxDistance; len <= q.length + this.maxDistance; len++) {
      const bucket = this.byLength.get(len);
      if (!bucket) continue;
      for (const i of bucket) {
        if (popcount(qm ^ this.masks[i]) > 2 * this.maxDistance) continue;
        const d = osaDistance(q, this.words[i], this.maxDistance);
        if (d <= this.maxDistance) found.push({ word: this.words[i], distance: d, count: this.counts[i] });
      }
    }
    found.sort((a, b) => a.distance - b.distance || b.count - a.count);
    return found.slice(0, k);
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
