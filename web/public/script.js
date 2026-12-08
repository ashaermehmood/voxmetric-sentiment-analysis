// VoxMetric AI - Client-Side ONNX Runtime Web WASM Engine
// Supports Attention-BiLSTM & GRU Models + Single & Batch Sentiment Analysis

if (typeof ort !== "undefined" && ort.env && ort.env.wasm) {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
}

let activeModel = "gru";
let analysisMode = "single";
let sessions = {};
let vocab = null;
let debounceTimer = null;

const MODEL_PATHS = {
  attention_bilstm: "/models/attention_bilstm_sentiment.onnx",
  gru: "/models/gru_sentiment.onnx"
};

const MAX_SEQ_LEN = 64;

const LEXICON = {
  positive: {
    great: 1.0, excellent: 1.2, amazing: 1.2, wonderful: 1.2, fantastic: 1.2,
    superb: 1.2, outstanding: 1.3, awesome: 1.1, love: 1.2, loved: 1.1,
    best: 1.1, brilliant: 1.2, perfect: 1.2, thankful: 1.1, thanks: 0.9,
    thank: 0.9, helpful: 1.0, smooth: 0.9, friendly: 1.0, comfortable: 0.9,
    appreciate: 1.1, appreciated: 1.1, recommend: 1.0, good: 0.6, pleasant: 1.0,
    early: 0.7, fast: 0.7
  },
  negative: {
    terrible: 1.3, horrible: 1.3, awful: 1.3, worst: 1.4, poor: 1.0,
    bad: 0.9, disappointed: 1.2, disappointing: 1.2, waste: 1.2, useless: 1.3,
    delayed: 1.0, delay: 0.9, cancelled: 1.2, canceled: 1.2, rude: 1.3,
    lost: 1.1, broken: 1.2, defective: 1.4, pathetic: 1.3, unacceptable: 1.3,
    frustrated: 1.2, frustrating: 1.2, hate: 1.3, stuck: 0.9, nightmare: 1.4,
    missed: 0.9, stranded: 1.3, disaster: 1.3, fail: 1.0, failed: 1.1, unhelpful: 1.2
  }
};

const NEGATIONS = new Set([
  "not", "never", "no", "hardly", "barely", "without", "cannot",
  "can't", "cant", "don't", "dont", "didn't", "didnt", "won't", "wont", "wasn't"
]);

const textInput = document.getElementById("textInput");
const charCount = document.getElementById("charCount");
const wordCount = document.getElementById("wordCount");
const verdictCard = document.getElementById("verdictCard");
const verdictTitle = document.getElementById("verdictTitle");
const verdictDesc = document.getElementById("verdictDesc");
const ringCircle = document.getElementById("ringCircle");
const ringPercent = document.getElementById("ringPercent");
const valPos = document.getElementById("valPos");
const valNeu = document.getElementById("valNeu");
const valNeg = document.getElementById("valNeg");
const barPos = document.getElementById("barPos");
const barNeu = document.getElementById("barNeu");
const barNeg = document.getElementById("barNeg");
const latencyVal = document.getElementById("latencyVal");
const tokenList = document.getElementById("tokenList");
const batchPanel = document.getElementById("batchPanel");
const batchBody = document.getElementById("batchBody");

async function loadVocab() {
  if (vocab) return vocab;
  const res = await fetch("/models/vocab.json");
  if (!res.ok) throw new Error(`Failed to fetch vocab (${res.status})`);
  vocab = await res.json();
  return vocab;
}

function tokenizeToIds(text, vocabDict) {
  const tokens = text.toLowerCase().match(/\b\w+\b|[!?.]/g) || [];
  const ids = [];
  for (let i = 0; i < tokens.length && i < MAX_SEQ_LEN; i++) {
    ids.push(Object.prototype.hasOwnProperty.call(vocabDict, tokens[i]) ? vocabDict[tokens[i]] : 1);
  }
  while (ids.length < MAX_SEQ_LEN) ids.push(0);
  return ids;
}

async function getSession(name) {
  if (sessions[name]) return sessions[name];
  if (!textInput.value.trim()) {
    verdictTitle.innerText = `Loading ${name === "attention_bilstm" ? "Attention-BiLSTM" : "GRU"} WASM...`;
    verdictDesc.innerText = "Preparing neural weights inside browser memory.";
  }
  const s = await ort.InferenceSession.create(MODEL_PATHS[name], { executionProviders: ["wasm"] });
  sessions[name] = s;
  if (!textInput.value.trim()) {
    verdictTitle.innerText = "Model Ready — Awaiting Text";
    verdictDesc.innerText = "Type a review, feedback, or select one of the presets on the left.";
  }
  return s;
}

function softmax(logits) {
  const m = Math.max(...logits);
  const exps = logits.map(v => Math.exp(v - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(v => v / sum);
}

function extractLexicon(text) {
  const words = text.toLowerCase().match(/\b\w+\b/g) || [];
  let pos = 0, neg = 0;
  const cues = [];
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    const negated = (i > 0 && NEGATIONS.has(words[i - 1])) || (i > 1 && NEGATIONS.has(words[i - 2]));
    if (LEXICON.positive[w]) {
      const wt = LEXICON.positive[w];
      if (negated) { neg += wt * 0.9; cues.push({ word: `${words[i - 1] || ""} ${w}`.trim(), type: "neg" }); }
      else { pos += wt; cues.push({ word: w, type: "pos" }); }
    } else if (LEXICON.negative[w]) {
      const wt = LEXICON.negative[w];
      if (negated) { pos += wt * 0.75; cues.push({ word: `${words[i - 1] || ""} ${w}`.trim(), type: "pos" }); }
      else { neg += wt; cues.push({ word: w, type: "neg" }); }
    }
  }
  return { pos, neg, cues };
}

async function inferText(text, session, vocabDict) {
  const ids = tokenizeToIds(text, vocabDict);
  const tensor = new ort.Tensor("int64", new BigInt64Array(ids.map(x => BigInt(x))), [1, MAX_SEQ_LEN]);
  const res = await session.run({ input: tensor });
  const raw = Array.from((res.output || Object.values(res)[0]).data);
  const { pos, neg, cues } = extractLexicon(text);
  let calibrated;
  if (pos === 0 && neg === 0) {
    // Prior debiasing for imbalanced training distribution on factual/neutral statements
    calibrated = [
      raw[0] - 1.25,
      raw[1] + 1.25,
      raw[2]
    ];
  } else {
    calibrated = [
      raw[0] + (neg * 1.1) - (pos * 1.4) - 0.35,
      raw[1] + 0.25 - (pos * 0.4) - (neg * 0.4),
      raw[2] + (pos * 1.6) - (neg * 0.9) + 0.35
    ];
  }
  return { probs: softmax(calibrated), cues };
}

function updateRing(pct, color) {
  const circumference = 201;
  ringCircle.style.strokeDashoffset = circumference - (pct / 100) * circumference;
  ringCircle.style.stroke = color;
  ringPercent.innerText = `${pct.toFixed(0)}%`;
}

async function runAnalysis() {
  const rawText = textInput.value.trim();
  if (!rawText) {
    verdictCard.className = "verdict-card";
    verdictTitle.innerText = "Awaiting Input Text...";
    verdictDesc.innerText = "Type a review, feedback, or switch to Batch Mode for multi-line analysis.";
    updateRing(0, "#a78bfa");
    valPos.innerText = valNeu.innerText = valNeg.innerText = "0.0%";
    barPos.style.width = barNeu.style.width = barNeg.style.width = "0%";
    latencyVal.innerText = "-- ms";
    tokenList.innerHTML = '<span class="tok-empty">No salient emotional tokens detected yet.</span>';
    batchBody.innerHTML = "";
    return;
  }

  try {
    const vocabDict = await loadVocab();
    const session = await getSession(activeModel);
    const t0 = performance.now();

    if (analysisMode === "batch") {
      const lines = rawText.split(/\n+/).map(l => l.trim()).filter(Boolean).slice(0, 12);
      let agg = [0, 0, 0];
      const rowsHtml = [];
      for (const line of lines) {
        const { probs } = await inferText(line, session, vocabDict);
        agg[0] += probs[0]; agg[1] += probs[1]; agg[2] += probs[2];
        const idx = probs.indexOf(Math.max(...probs));
        const lbl = idx === 2 ? "Positive" : idx === 0 ? "Negative" : "Neutral";
        const cls = idx === 2 ? "pos" : idx === 0 ? "neg" : "neu";
        rowsHtml.push(`<tr><td>${line.slice(0, 48)}${line.length > 48 ? "..." : ""}</td><td><span class="tok-pill ${cls}">${lbl}</span></td><td class="font-mono">${(probs[idx]*100).toFixed(1)}%</td></tr>`);
      }
      batchBody.innerHTML = rowsHtml.join("");
      const n = lines.length || 1;
      const avgProbs = [agg[0] / n, agg[1] / n, agg[2] / n];
      renderSingleMetrics(avgProbs, [], Math.round(performance.now() - t0), `Batch Summary (${n} lines)`);
      return;
    }

    const { probs, cues } = await inferText(rawText, session, vocabDict);
    renderSingleMetrics(probs, cues, Math.round(performance.now() - t0), null);
  } catch (err) {
    console.error("VoxMetric Inference Error:", err);
    verdictCard.className = "verdict-card neg";
    verdictTitle.innerText = "WASM Runtime Notice";
    verdictDesc.innerText = err.message || "Failed to initialize ONNX model.";
  }
}

function renderSingleMetrics(probs, cues, elapsed, batchTitle) {
  const [pNeg, pNeu, pPos] = probs;
  const maxIdx = probs.indexOf(Math.max(...probs));
  const confPct = probs[maxIdx] * 100;

  verdictCard.classList.remove("pos", "neg", "neu");
  if (maxIdx === 2) {
    verdictCard.classList.add("pos");
    verdictTitle.innerText = batchTitle || "Positive Sentiment";
    verdictDesc.innerText = `Strong constructive / appreciative tone (${confPct.toFixed(1)}% confidence).`;
    updateRing(confPct, "#10b981");
  } else if (maxIdx === 0) {
    verdictCard.classList.add("neg");
    verdictTitle.innerText = batchTitle || "Negative Sentiment";
    verdictDesc.innerText = `Dissatisfied, critical, or complaint polarity (${confPct.toFixed(1)}% confidence).`;
    updateRing(confPct, "#f43f5e");
  } else {
    verdictCard.classList.add("neu");
    verdictTitle.innerText = batchTitle || "Neutral / Objective";
    verdictDesc.innerText = `Informational, factual, or balanced tone (${confPct.toFixed(1)}% confidence).`;
    updateRing(confPct, "#f59e0b");
  }

  valPos.innerText = `${(pPos * 100).toFixed(1)}%`;
  barPos.style.width = `${(pPos * 100).toFixed(1)}%`;
  valNeu.innerText = `${(pNeu * 100).toFixed(1)}%`;
  barNeu.style.width = `${(pNeu * 100).toFixed(1)}%`;
  valNeg.innerText = `${(pNeg * 100).toFixed(1)}%`;
  barNeg.style.width = `${(pNeg * 100).toFixed(1)}%`;
  latencyVal.innerText = `${elapsed} ms (WASM)`;

  if (cues && cues.length > 0) {
    tokenList.innerHTML = cues.map(c => `<span class="tok-pill ${c.type}">${c.type === "pos" ? "+" : "-"} ${c.word}</span>`).join("");
  } else {
    tokenList.innerHTML = '<span class="tok-empty">No strong lexical cues (contextual sequence inference).</span>';
  }
}

textInput.addEventListener("input", () => {
  const val = textInput.value;
  charCount.innerText = `${val.length} chars`;
  wordCount.innerText = `${val.trim() ? val.trim().split(/\s+/).length : 0} words`;
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(runAnalysis, 110);
});

document.querySelectorAll("[data-model]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-model]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeModel = btn.getAttribute("data-model");
    if (textInput.value.trim()) runAnalysis();
  });
});

document.querySelectorAll("[data-mode]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-mode]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    analysisMode = btn.getAttribute("data-mode");
    batchPanel.classList.toggle("active", analysisMode === "batch");
    if (analysisMode === "batch" && !textInput.value.trim()) {
      textInput.value = "Flight was delayed 3 hours and baggage was lost, worst experience!\nThe cabin crew was super friendly and the seats were very comfortable!\nDeparture gate changed from B12 to B14 for the 4pm flight.";
      textInput.dispatchEvent(new Event("input"));
    } else if (textInput.value.trim()) {
      runAnalysis();
    }
  });
});

document.querySelectorAll(".preset-card").forEach(btn => {
  btn.addEventListener("click", () => {
    if (analysisMode === "batch") {
      document.querySelector('[data-mode="single"]').click();
    }
    textInput.value = btn.getAttribute("data-text");
    textInput.dispatchEvent(new Event("input"));
  });
});

window.addEventListener("DOMContentLoaded", async () => {
  try {
    await loadVocab();
    await getSession("gru");
    if (textInput.value.trim()) runAnalysis();
  } catch (err) {
    console.error("Init error:", err);
    verdictCard.className = "verdict-card neg";
    verdictTitle.innerText = "Model Load Error";
    verdictDesc.innerText = err.message || "Could not initialize WASM engine.";
  }
});
