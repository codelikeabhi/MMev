import * as ort from "./assets/ort.wasm.min.mjs";
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("./assets/", import.meta.url).href;
const sessions = new Map();
const extension = (f) => f.name.split(".").pop().toLowerCase();
const formats = {
  image: "png jpg jpeg webp heic heif bmp gif tif tiff",
  video: "mp4 mov mpeg mpg avi webm wmv flv 3gp 3gpp",
  audio: "wav mp3 aiff aif aac ogg flac m4a opus weba l16 alaw mulaw ulaw",
  pdf: "pdf",
  text: "txt json jsonl csv md",
};
export const accept = Object.values(formats)
  .join(" ")
  .split(" ")
  .map((x) => "." + x)
  .join(",");
const tracks = new WeakMap();
export async function detect(file) {
  if (extension(file) === "webm" && !tracks.has(file)) {
    const bytes = await file.slice(0, 262144).arrayBuffer();
    const header = new TextDecoder("latin1").decode(bytes);
    if (/A_(OPUS|VORBIS|AAC|FLAC|PCM)/.test(header) && !header.includes("V_")) {
      tracks.set(file, "audio");
    } else if (/V_(VP8|VP9|AV1)/.test(header)) tracks.set(file, "video");
  }
  return kind(file);
}
export function kind(file) {
  if (tracks.has(file)) return tracks.get(file);
  const ext = extension(file);
  if (ext === "webm" && file.type.startsWith("audio/")) return "audio";
  return Object.keys(formats).find((k) => formats[k].split(" ").includes(ext));
}
const config = {};
async function metadata(name) {
  if (!config[name]) {
    const r = await fetch("./media/" + name + ".json");
    if (!r.ok) throw new Error("Model metadata unavailable. Reload to retry.");
    config[name] = await r.json();
  }
  return config[name];
}
async function net(name, progress) {
  if (!sessions.has(name)) {
    const response = await fetch("./media/" + name + ".onnx");
    if (!response.ok)
      throw new Error("Could not load " + name + " weights. Please retry.");
    const chunks = [],
      reader = response.body.getReader();
    let bytes = 0,
      last = 0;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      chunks.push(value);
      bytes += value.length;
      if (bytes - last > 500000) {
        last = bytes;
        progress(
          "Loading " + name + " model · " + (bytes / 1e6).toFixed(1) + " MB",
        );
      }
    }
    const buf = new Uint8Array(bytes);
    let pos = 0;
    for (const chunk of chunks) {
      buf.set(chunk, pos);
      pos += chunk.length;
    }
    sessions.set(
      name,
      await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] }),
    );
  }
  return sessions.get(name);
}
function fallback(file, mode, rate = 16000) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./decoder.js", import.meta.url), {
      type: "module",
    });
    const timer = setTimeout(() => finish("Decoding timed out."), 90000);
    function finish(error, result) {
      clearTimeout(timer);
      worker.terminate();
      if (error) reject(new Error(error));
      else resolve(result);
    }
    worker.onmessage = (e) => finish(e.data.error, e.data.values);
    worker.onerror = (e) =>
      finish(e.message || "Could not load media decoder.");
    worker.postMessage({ file, ext: extension(file), mode, rate });
  });
}
async function picture(file) {
  const ext = extension(file);
  if (["heic", "heif"].includes(ext)) {
    const { heicTo } = await import("./media/heic-to.js");
    return heicTo({ blob: file, type: "bitmap" });
  }
  if (["tif", "tiff"].includes(ext)) {
    const [data] = await fallback(file, "image");
    return createImageBitmap(new Blob([data], { type: "image/png" }));
  }
  return createImageBitmap(file);
}
function pixels(source) {
  const w = source.videoWidth || source.width,
    h = source.videoHeight || source.height;
  if (!(w * h) || w * h > 40000000)
    throw new Error("Expected an image of at most 40 megapixels.");
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 224;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, 224, 224);
  const s = Math.min(w, h);
  ctx.drawImage(source, (w - s) / 2, (h - s) / 2, s, s, 0, 0, 224, 224);
  const rgba = ctx.getImageData(0, 0, 224, 224).data,
    n = 224 * 224;
  const data = new Float32Array(n * 3);
  for (let c = 0; c < 3; c++)
    for (let j = 0; j < n; j++)
      data[c * n + j] =
        (rgba[4 * j + c] / 255 - [0.48145466, 0.4578275, 0.40821073][c]) /
        [0.26862954, 0.26130258, 0.27577711][c];
  return data;
}
async function documentPages(file) {
  const pdfjs = await import("./media/pdf.min.mjs");
  pdfjs.GlobalWorkerOptions.workerSrc = new URL(
    "./media/pdf.worker.min.mjs",
    import.meta.url,
  ).href;
  const task = pdfjs.getDocument({
    data: new Uint8Array(await file.arrayBuffer()),
    isEvalSupported: false,
    useSystemFonts: true,
    stopAtErrors: true,
    disableAutoFetch: true,
    disableFontFace: true,
  });
  try {
    const pdf = await task.promise,
      pages = [];
    for (let i = 1; i <= Math.min(8, pdf.numPages); i++) {
      const page = await pdf.getPage(i),
        size = page.getViewport({ scale: 1 });
      const viewport = page.getViewport({
        scale: 1024 / Math.max(size.width, size.height),
      });
      const canvas = document.createElement("canvas");
      canvas.width = viewport.width;
      canvas.height = viewport.height;
      await page.render({ canvas, viewport }).promise;
      pages.push(pixels(canvas));
      page.cleanup();
    }
    return pages;
  } finally {
    await task.destroy();
  }
}
function waitFor(video, event) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => finish(false), 6000);
    function finish(success) {
      clearTimeout(timer);
      video["on" + event] = video.onerror = null;
      if (success) resolve();
      else reject(new Error("Video decoding unavailable"));
    }
    video["on" + event] = () => finish(true);
    video.onerror = () => finish(false);
  });
}
async function videoFrames(file, progress) {
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  const url = URL.createObjectURL(file);
  try {
    const ready = waitFor(video, "loadeddata");
    video.src = url;
    await ready;
    const duration = Math.min(video.duration, 30);
    if (!Number.isFinite(duration) || !duration) throw new Error();
    const n = Math.min(8, Math.ceil(duration * 2)),
      frames = [];
    for (let i = 0; i < n; i++) {
      const moved = waitFor(video, "seeked");
      video.currentTime = ((i + 0.5) * duration) / n;
      await moved;
      frames.push(pixels(video));
    }
    return frames;
  } catch {
    progress("Loading the extended video decoder…");
    const frames = await fallback(file, "video");
    return Promise.all(
      frames.map(async (data) => {
        const bmp = await createImageBitmap(
          new Blob([data], { type: "image/png" }),
        );
        const rgb = pixels(bmp);
        bmp.close();
        return rgb;
      }),
    );
  } finally {
    video.removeAttribute("src");
    video.load();
    URL.revokeObjectURL(url);
  }
}
async function waveform(file, rate, progress) {
  const ext = extension(file);
  if (!["alaw", "ulaw", "mulaw", "l16"].includes(ext)) {
    try {
      const context = new OfflineAudioContext(1, 16000, 16000);
      const audio = await context.decodeAudioData(await file.arrayBuffer());
      const out = new Float32Array(Math.min(audio.length, 480000));
      for (let c = 0; c < audio.numberOfChannels; c++) {
        const a = audio.getChannelData(c);
        for (let i = 0; i < out.length; i++)
          out[i] += a[i] / audio.numberOfChannels;
      }
      return out;
    } catch {
      /* The browser's built-in codec may not handle this container. */
    }
  }
  progress("Loading the extended audio decoder…");
  const [data] = await fallback(file, "audio", rate);
  return new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4);
}
const unit = (x) => {
  const norm = Math.sqrt(x.reduce((a, b) => a + b * b, 0));
  return x.map((v) => v / Math.max(norm, 1e-12));
};
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
function scores(names, logits) {
  const max = Math.max(...logits),
    sum = logits.reduce((s, n) => s + Math.exp(n - max), 0);
  if (!Number.isFinite(sum)) throw new Error("Invalid model output.");
  return Object.fromEntries(
    names.map((name, i) => [name, Math.exp(logits[i] - max) / sum]),
  );
}
async function sound(file, rate, progress) {
  const samples = await waveform(file, rate, progress);
  if (samples.length < 1600)
    throw new Error("Audio needs at least 0.1 seconds of sound.");
  const model = await net("yamnet", progress),
    head = await metadata("sound");
  progress("Classifying sound…");
  const result = await model.run({
    waveform: new ort.Tensor("float32", samples, [samples.length]),
  });
  const {
    data,
    dims: [n, d],
  } = result.output_1;
  const x = new Float64Array(2 * d);
  for (let j = 0; j < d; j++) {
    for (let i = 0; i < n; i++) x[j] += data[i * d + j] / n;
    for (let i = 0; i < n; i++) x[j + d] += (data[i * d + j] - x[j]) ** 2 / n;
    x[j + d] = Math.sqrt(x[j + d]);
  }
  const z = unit(x.map((v, i) => (v - head.center[i]) / head.scale[i]));
  const logits = head.labels.map(
    (_, k) =>
      z.reduce((s, v, i) => s + v * head.weight[i][k], 0) / head.temperature,
  );
  return {
    model: "MMev · YAMNet / ESC-10",
    duration: samples.length / 16000,
    probabilities: scores(head.labels, logits),
  };
}

// CLIP byte-pair encoding. Decode the vocabulary only after the user requests a visual decision.
let ranks;
const byteChars = Array.from({ length: 256 }, (_, i) => i);
let next = 256;
for (const i of byteChars)
  if (i <= 32 || (i >= 127 && i <= 160) || i === 173) byteChars[i] = next++;
export function tokenize(text, spec) {
  ranks ??= new Map(spec.merges.map((m, i) => [m, i]));
  const words =
    text
      .toLowerCase()
      .normalize("NFC")
      .match(/'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+/gu) ||
    [];
  const tokens = [49406];
  for (const word of words) {
    let parts = Array.from(new TextEncoder().encode(word), (b) =>
      String.fromCodePoint(byteChars[b]),
    );
    parts[parts.length - 1] += "</w>";
    while (parts.length > 1) {
      let rank = Infinity,
        pair;
      for (let i = 1; i < parts.length; i++) {
        const key = parts[i - 1] + " " + parts[i],
          r = ranks.get(key);
        if (r < rank) {
          rank = r;
          pair = key;
        }
      }
      if (!pair) break;
      const merged = [];
      for (let i = 0; i < parts.length; i++) {
        if (i + 1 < parts.length && parts[i] + " " + parts[i + 1] === pair) {
          merged.push(parts[i] + parts[i + 1]);
          i++;
        } else merged.push(parts[i]);
      }
      parts = merged;
    }
    tokens.push(...parts.map((x) => spec.vocab[x]));
  }
  if (tokens.length > 76)
    throw new Error("Shorten each visual option to 75 tokens.");
  tokens.push(49407);
  while (tokens.length < 77) tokens.push(0);
  return BigInt64Array.from(tokens, BigInt);
}
async function visual(files, labels, progress) {
  const frames = [];
  for (const f of files) {
    progress("Reading " + f.name + "…");
    if (kind(f) === "pdf") frames.push(...(await documentPages(f)));
    else if (kind(f) === "video")
      frames.push(...(await videoFrames(f, progress)));
    else {
      const image = await picture(f);
      frames.push(pixels(image));
      image.close();
    }
  }
  const image = await net("vision", progress),
    caption = await net("caption", progress);
  const spec = await metadata("bpe");
  const sum = new Float64Array(512);
  for (const [i, frame] of frames.entries()) {
    progress("Encoding view " + (i + 1) + " of " + frames.length);
    const v = unit(
      (
        await image.run({
          x: new ort.Tensor("float32", frame, [1, 3, 224, 224]),
        })
      ).embedding.data,
    );
    v.forEach((a, j) => (sum[j] += a));
  }
  const features = unit(sum),
    logits = [];
  for (const name of labels) {
    const ids = tokenize(name, spec);
    const v = (await caption.run({ x: new ort.Tensor("int64", ids, [1, 77]) }))
      .embedding.data;
    logits.push(dot(features, unit(v)) * spec.scale);
  }
  return {
    model: "MMev · TinyCLIP",
    views: frames.length,
    probabilities: scores(labels, logits),
  };
}
export async function decide(files, labels, rate, progress) {
  await Promise.all(files.map(detect));
  const visuals = files.filter((f) => kind(f) !== "audio"),
    results = [];
  if (visuals.length) results.push(await visual(visuals, labels, progress));
  for (const f of files)
    if (kind(f) === "audio")
      results.push({ ...(await sound(f, rate, progress)), file: f.name });
  return results;
}
