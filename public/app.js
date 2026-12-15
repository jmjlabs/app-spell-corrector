const LEXICON = {
  the: 25000, of: 14000, and: 13500, to: 13000, in: 11000, is: 8500, without: 1120,
  their: 2150, there: 2200, spelling: 980, corrected: 910, correction: 940,
  receive: 890, separate: 880, definitely: 870, occurrence: 850, necessary: 860,
  unnecessary: 840, accommodate: 820, performance: 1100, architecture: 1080,
  distributed: 1040, system: 1400, systems: 1250, network: 1120, protocol: 1060,
  database: 1050, storage: 1020, memory: 1040, latency: 880, spikes: 740,
  deterministic: 870, guarantee: 850, poetry: 620, inconvenient: 640, arranged: 670
};

function damerauLevenshtein(a, b) {
  if (a === b) return 0;
  const m = a.length, n = b.length;
  if (!m) return n;
  if (!n) return m;
  const dp = Array.from({ length: m + 1 }, () => new Array(n + 1).fill(0));
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      let best = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) {
        best = Math.min(best, dp[i - 2][j - 2] + 1);
      }
      dp[i][j] = best;
    }
  }
  return dp[m][n];
}

function generateDeleteKeys(word, maxDist = 2) {
  const res = new Set([word]);
  let frontier = new Set([word]);
  for (let d = 0; d < maxDist; d++) {
    const next = new Set();
    for (const item of frontier) {
      if (item.length <= 1) continue;
      for (let i = 0; i < item.length; i++) {
        const sub = item.slice(0, i) + item.slice(i + 1);
        if (!res.has(sub)) { res.add(sub); next.add(sub); }
      }
    }
    frontier = next;
  }
  return res;
}

const deleteIndex = new Map();
let totalTokens = 0;
for (const [w, freq] of Object.entries(LEXICON)) {
  totalTokens += freq;
  for (const k of generateDeleteKeys(w, 2)) {
    if (!deleteIndex.has(k)) deleteIndex.set(k, new Set());
    deleteIndex.get(k).add(w);
  }
}

function rankCandidates(rawWord, topK = 5) {
  const lower = rawWord.trim().toLowerCase();
  const cands = new Map();
  if (LEXICON[lower]) cands.set(lower, 0);
  for (const k of generateDeleteKeys(lower, 2)) {
    const bucket = deleteIndex.get(k);
    if (!bucket) continue;
    for (const w of bucket) {
      if (cands.has(w) || Math.abs(w.length - lower.length) > 2) continue;
      const dist = damerauLevenshtein(lower, w);
      if (dist <= 2) cands.set(w, dist);
    }
  }
  if (cands.size === 0) return [{ word: lower, dist: 0, freq: 0, logScore: -99 }];
  const scored = [];
  for (const [w, dist] of cands.entries()) {
    const freq = LEXICON[w] || 1;
    const pWord = freq / totalTokens;
    const pChannel = dist === 0 ? 0.96 : Math.pow(0.015, dist);
    scored.push({ word: w, dist, freq, logScore: +(Math.log(pWord) + Math.log(pChannel)).toFixed(3) });
  }
  return scored.sort((a, b) => b.logScore - a.logScore).slice(0, topK);
}

function preserveCase(orig, repl) {
  if (orig.length > 1 && orig === orig.toUpperCase()) return repl.toUpperCase();
  if (orig[0] === orig[0].toUpperCase()) return repl[0].toUpperCase() + repl.slice(1);
  return repl;
}

const proseInput = document.getElementById("prose-input");
const proseOut = document.getElementById("prose-output");
const wordInput = document.getElementById("word-input");
const candTbody = document.getElementById("cand-tbody");

function runStreamFix() {
  const parts = proseInput.value.split(/([A-Za-z]+)/);
  proseOut.innerHTML = parts.map((seg, idx) => {
    if (idx % 2 === 1 && seg.length > 1 && !(seg.length <= 4 && seg === seg.toUpperCase())) {
      const top = rankCandidates(seg, 1)[0];
      const fixed = preserveCase(seg, top.word);
      if (fixed !== seg) return `<span class="changed-tok" title="was: ${seg} (d=${top.dist})">${fixed}</span>`;
    }
    return seg.replace(/&/g, "&amp;").replace(/</g, "&lt;");
  }).join("");
}

function runInspect() {
  const ranked = rankCandidates(wordInput.value, 5);
  candTbody.innerHTML = ranked.map((r) =>
    `<tr><td><strong>${r.word}</strong></td><td>d=${r.dist}</td><td>${r.freq}</td><td>${r.logScore}</td></tr>`
  ).join("");
}

document.getElementById("fix-btn").addEventListener("click", runStreamFix);
proseInput.addEventListener("input", runStreamFix);
document.getElementById("inspect-btn").addEventListener("click", runInspect);
wordInput.addEventListener("input", runInspect);
runStreamFix();
runInspect();
