// The release bundles this runtime and the model files at the same origin.
import * as ort from "./assets/ort.wasm.min.mjs";
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("./assets/", import.meta.url).href;
const [response, profiles] = await Promise.all([
  fetch("./assets/model.json"),
  fetch("./test-profiles.json")
    .then((r) => (r.ok ? r.json() : null))
    .catch(() => null),
]);
export const testProfiles = profiles;
if (!response.ok) throw new Error("Readouts unavailable. Reload to try again.");
const model = await response.json();
export const tasks = model.tasks;
const vocab = new Map(model.vocab.map((word, i) => [word, i]));
const sessions = new Map();

// English uncased BERT basic tokenization followed by greedy WordPiece.
export function tokens(text) {
  const words = text
    .toLowerCase()
    .normalize("NFD")
    .replace(/\p{Mn}/gu, "")
    .replace(/[\t\r\n]/g, " ")
    .replace(/[\p{Cc}\p{Cf}\uFFFD]/gu, "")
    .replace(/([!-/:-@\[-`{-~\p{P}\p{Script=Han}])/gu, " $1 ")
    .trim()
    .split(/\s+/u);
  const ids = [];
  for (const word of words) {
    if (!word) continue;
    const parts = [];
    let start = 0;
    if (word.length <= 100)
      while (start < word.length) {
        let end = word.length;
        while (
          end > start &&
          !vocab.has((start ? "##" : "") + word.slice(start, end))
        )
          end--;
        if (end === start) break;
        parts.push(vocab.get((start ? "##" : "") + word.slice(start, end)));
        start = end;
      }
    if (start < word.length) ids.push(vocab.get("[UNK]"));
    else ids.push(...parts);
    if (ids.length > 254) break;
  }
  if (!ids.length) throw new Error("Enter at least one word.");
  return {
    ids: [vocab.get("[CLS]"), ...ids.slice(0, 254), vocab.get("[SEP]")],
    truncated: ids.length > 254,
  };
}
function classify(features, labels, head) {
  const [, n, d] = features.dims;
  const x = new Float64Array(d);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < d; j++) x[j] += features.data[i * d + j];
  for (let i = 0; i < d; i++)
    x[i] = (x[i] / n - head.center[i]) / head.scale[i];
  const norm = Math.max(1e-12, Math.hypot(...x));
  const logits = labels.map(
    (_, k) =>
      x.reduce((s, v, i) => s + v * head.weight[i][k], 0) /
      norm /
      head.temperature,
  );
  const max = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - max));
  const total = exps.reduce((a, b) => a + b, 0);
  if (!Number.isFinite(total)) throw new Error("Invalid model output.");
  return {
    type: "choice",
    choice: labels[logits.indexOf(max)],
    confidence: 1 / total,
    probabilities: Object.fromEntries(
      labels.map((l, k) => [l, exps[k] / total]),
    ),
  };
}
async function stageBytes(end, progress) {
  const response = await fetch("./assets/stage-" + end + ".onnx");
  if (!response.ok)
    throw new Error(
      "Could not load layer " + end + ". Check the connection and retry.",
    );
  const reader = response.body.getReader();
  const chunks = [];
  let size = 0,
    last = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    size += value.length;
    if (size - last > 500000) {
      progress(
        "Loading through layer " +
          end +
          " · " +
          (size / 1e6).toFixed(1) +
          " MB received for this stage",
      );
      last = size;
    }
  }
  const buf = new Uint8Array(size);
  let pos = 0;
  for (const chunk of chunks) {
    buf.set(chunk, pos);
    pos += chunk.length;
  }
  return buf;
}
export async function predict(task, text, compare, progress) {
  const { ids, truncated } = tokens(text);
  const spec = tasks[task];
  let x = new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [
    1,
    ids.length,
  ]);
  const result = {
    model: "BGE Small v1.5 · MMev",
    task,
    tokens: ids.length,
    truncated,
    layers: spec.layers,
    answers: {},
  };
  for (const end of model.stages) {
    if (!sessions.has(end)) {
      progress("Loading model through layer " + end + "…");
      const session = await ort.InferenceSession.create(
        await stageBytes(end, progress),
        { executionProviders: ["wasm"] },
      );
      sessions.set(end, session);
    }
    progress("Running through layer " + end + "…");
    x = (await sessions.get(end).run({ x })).features;
    if (end === spec.layers) {
      result.answers[task] = classify(x, spec.labels, spec.selected);
      if (!compare) break;
    }
    if (end === 12) result.full = classify(x, spec.labels, spec.full);
  }
  return result;
}
