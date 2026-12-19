import { icon } from "./icons.js";
import { accept, kind, detect, decide } from "./inference.js";
const $ = (id) => document.getElementById(id);
const modes = {
  image: [
    "Image",
    "chelsea.png",
    "image/png",
    ["A cat", "A dog", "A bird", "A horse"],
  ],
  video: [
    "Video",
    "flower.mp4",
    "video/mp4",
    ["A flower", "A cat", "A river", "A city street"],
  ],
  audio: ["Audio", "sample.wav", "audio/wav", []],
  pdf: [
    "PDF",
    "sample.pdf",
    "application/pdf",
    ["An animal photograph", "A bar chart", "A page of text", "A map"],
  ],
  text: ["Text and JSON", null, null, []],
};
const element = (tag, text, cls) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
let files = [],
  urls = [],
  mode = "image",
  sample = true,
  loading = false,
  version = 0,
  previous,
  openText;
function invalidate() {
  $("mediaAnswers").replaceChildren();
  $("mediaJson").hidden = true;
  $("progress").textContent = "";
  $("formatError").textContent = "";
}
function release() {
  urls.forEach((u) => URL.revokeObjectURL(u));
  urls = [];
  $("preview").replaceChildren();
  $("filenames").replaceChildren();
}
function mark(active) {
  mode = active;
  for (const b of $("modes").children)
    b.setAttribute("aria-pressed", b.dataset.kind === mode);
  $("textLab").hidden = mode !== "text";
  $("studio").hidden = mode === "text";
  $("engine").textContent =
    mode === "text"
      ? "BGE Small · English · 254 wordpieces"
      : "MMev / Multimodal Playground";
}
function setMode(source) {
  if (loading) return;
  version++;
  sample = true;
  files = [];
  previous = null;
  release();
  invalidate();
  mark(source);
  if (source === "text") {
    openText();
    return;
  }
  const [, path, mime] = modes[source];
  const file = { name: path, type: mime };
  display([file], true);
}
function fileRow(f, i) {
  const row = element("div", undefined, "fileLine");
  row.append(icon(kind(f)), element("span", f.name));
  if (!sample) {
    const remove = element("button");
    remove.type = "button";
    remove.append(icon("close"));
    remove.setAttribute("aria-label", "Remove " + f.name);
    remove.onclick = () => {
      if (loading) return;
      files.splice(i, 1);
      if (!files.length) setMode(mode);
      else display(files);
    };
    row.append(remove);
  } else row.append(element("small", "Example"));
  return row;
}
function display(items, example = false) {
  release();
  invalidate();
  const types = items.map(kind),
    visual = types.some((t) => t !== "audio"),
    sound = types.includes("audio");
  const combined = visual && sound;
  const first = types[0],
    f = items[0];
  const before = mode;
  mark(first);
  if (before !== first || example || !$("captions").value)
    $("captions").value =
      modes[types.find((t) => t !== "audio") || first][3].join("\n");
  const src = example ? "./media/" + f.name : URL.createObjectURL(f);
  if (!example) urls.push(src);
  const holder = $("preview");
  holder.dataset.kind = first;
  const fallback = () => {
    holder.replaceChildren(
      icon(first),
      element("span", "Ready to decode " + f.name),
    );
  };
  if (first === "pdf") {
    if (example) {
      const img = element("img");
      img.src = "./media/chelsea.png";
      img.alt = "Photo on the example PDF page";
      holder.append(img);
    } else fallback();
  } else {
    const media = element(first === "image" ? "img" : first);
    media.controls = true;
    media.playsInline = true;
    media.alt = "Selected input";
    media.onerror = () => {
      if (holder.contains(media)) fallback();
    };
    if (first === "audio") holder.append(icon("audio"));
    media.src = src;
    holder.append(media);
  }
  items.forEach((f, i) => $("filenames").append(fileRow(f, i)));
  $("mediaTitle").textContent = combined
    ? "What do you see and hear?"
    : !visual
      ? "Which sound is it?"
      : types.includes("pdf")
        ? "What’s on the page?"
        : types.includes("video")
          ? "What’s in the footage?"
          : "What’s in the image?";
  $("captionArea").hidden = !visual;
  const raw = items.find((f) => /\.(l16|alaw|mulaw|ulaw)$/i.test(f.name));
  $("sampleRate").hidden = !raw;
  if (raw) $("hz").value = /\.l16$/i.test(raw.name) ? "16000" : "8000";
  $("mediaHint").textContent = visual
    ? "Edit the descriptions to compare against " +
      (types.includes("pdf")
        ? "rendered pages"
        : types.includes("video")
          ? "sampled frames"
          : "the image") +
      ". " +
      (types.filter((t) => t !== "audio").length > 1
        ? "Visual inputs share one decision. "
        : "") +
      (sound ? "Audio gets its own sound classification." : "")
    : "Classify a clip among ten environmental sounds, including dogs, rain and helicopters. Speech and silence are outside this set.";
  $("mediaSize").textContent =
    (combined
      ? "TinyCLIP + sound · 78 MB"
      : visual
        ? "TinyCLIP · 61 MB"
        : "YAMNet + MMev · 29 MB") +
    " from localhost. Some formats load an extra decoder.";
}
async function load(list, append = false) {
  if (loading) return;
  const seq = ++version;
  try {
    const items = [...(append && !sample ? files : []), ...list];
    if (!items.length) return;
    if (
      items.length > 4 ||
      items.reduce((n, f) => n + f.size, 0) > 32 * 1024 * 1024
    )
      throw new Error("Choose up to 4 files totalling at most 32 MiB.");
    if (items.some((f) => !f.size || !kind(f)))
      throw new Error("Select a nonempty file in one of the listed formats.");
    const types = await Promise.all(items.map(detect));
    if (seq !== version) return;
    if (types.includes("text")) {
      if (items.length !== 1)
        throw new Error(
          "Open a text file on its own. Use visual descriptions for image and text comparisons.",
        );
      const t = await items[0].text();
      if (seq !== version) return;
      if (t.length > 100000)
        throw new Error("Use a text file of at most 100,000 characters.");
      setMode("text");
      openText(t);
      return;
    }
    files = items;
    sample = false;
    display(files);
  } catch (e) {
    $(mode === "text" ? "notice" : "formatError").textContent = e.message;
  }
}
function draw(result, elapsed, options) {
  const out = $("mediaAnswers");
  out.replaceChildren();
  for (const [i, record] of result.entries()) {
    const sorted = Object.entries(record.probabilities).sort(
      (a, b) => b[1] - a[1],
    );
    const [label, p] = sorted[0];
    const section = element("div", undefined, "decision");
    const detail = record.views
      ? record.views + " visual " + (record.views === 1 ? "view" : "views")
      : Number(record.duration).toFixed(1) + " s";
    const row = element("div", undefined, "row");
    row.append(
      element("h3", label.replaceAll("_", " ")),
      element("span", (p * 100).toFixed(1) + "%", "bigScore"),
    );
    section.append(element("p", record.model + " / " + detail, "source"), row);
    if (record.file) section.append(element("p", record.file, "small"));
    for (const [name, v] of sorted) {
      const line = element("div", undefined, "option"),
        title = element("div", undefined, "row");
      title.append(
        element("span", name.replaceAll("_", " ")),
        element("span", (v * 100).toFixed(1) + "%", "value"),
      );
      const bar = element("div", undefined, "bar"),
        fill = element("i", undefined, name === label ? "best" : "");
      fill.style.width = v * 100 + "%";
      bar.append(fill);
      line.append(title, bar);
      section.append(line);
    }
    if (
      previous?.key === options &&
      previous.result[i]?.model === record.model
    ) {
      const diff = p - previous.result[i].probabilities[label];
      section.append(
        element(
          "p",
          "Change for " +
            label +
            " vs. previous run · " +
            (diff > 0 ? "+" : "") +
            (diff * 100).toFixed(1) +
            " pp",
          "delta",
        ),
      );
    }
    section.append(
      element(
        "p",
        record.views
          ? "Relative match among these options. Scores are not calibrated."
          : "The classifier always selects one of these ten sounds.",
        "small explanation",
      ),
    );
    out.append(section);
  }
  previous = { key: options, result };
  $("mediaJson").hidden = false;
  $("mediaJson").onclick = () => {
    $("record").textContent = JSON.stringify(
      { results: result, elapsed_ms: elapsed },
      null,
      2,
    );
    $("copy").replaceChildren(icon("copy"), "Copy JSON");
    $("dialog").showModal();
  };
}
async function run() {
  if (loading || mode === "text") return;
  invalidate();
  const labels = $("captions")
    .value.split("\n")
    .map((s) => s.trim())
    .filter(Boolean);
  if (
    !$("captionArea").hidden &&
    (labels.length < 2 ||
      labels.length > 16 ||
      new Set(labels.map((s) => s.toLowerCase())).size !== labels.length ||
      labels.some((l) => l.length > 140))
  ) {
    $("progress").textContent =
      "Enter 2–16 different descriptions of up to 140 characters each.";
    return;
  }
  loading = true;
  const buttons = document.querySelectorAll(
    "#studio button,#studio textarea,#studio select,#modes button",
  );
  buttons.forEach((el) => (el.disabled = true));
  const progress = (text) => {
    $("progress").textContent = text;
  };
  progress("Preparing files…");
  const start = performance.now();
  try {
    let items = files;
    if (sample) {
      const [, path, mime] = modes[mode],
        response = await fetch("./media/" + path);
      if (!response.ok)
        throw new Error(
          "The example could not load. Choose a file to try again.",
        );
      items = [new File([await response.blob()], path, { type: mime })];
    }
    const result = await decide(items, labels, Number($("hz").value), progress);
    const elapsed = Math.round(performance.now() - start);
    draw(result, elapsed, JSON.stringify(labels));
    progress(
      "Completed in " + elapsed.toLocaleString() + " ms including loading",
    );
    $("mediaAnswers").scrollIntoView({ block: "nearest" });
  } catch (e) {
    progress("Could not run this file. " + e.message);
  } finally {
    loading = false;
    buttons.forEach((el) => (el.disabled = false));
  }
}
export function setup(onText) {
  openText = onText;
  for (const [key, [name]] of Object.entries(modes)) {
    const b = element("button", name);
    b.dataset.kind = key;
    b.prepend(icon(key));
    b.onclick = () => setMode(key);
    $("modes").append(b);
  }
  $("pick").accept = accept;
  $("dropfiles").onclick = () => {
    $("pick").dataset.append = "yes";
    $("pick").click();
  };
  $("pick").onchange = () => {
    load([...$("pick").files], $("pick").dataset.append === "yes");
    $("pick").value = "";
    delete $("pick").dataset.append;
  };
  $("choose").onclick = () => {
    delete $("pick").dataset.append;
    $("pick").click();
  };
  $("sample").onclick = () => setMode(mode);
  $("analyze").append(icon("run"));
  $("analyze").onclick = run;
  $("captions").oninput = invalidate;
  $("hz").onchange = invalidate;
  window.addEventListener("dragover", (e) => {
    if (e.dataTransfer.types.includes("Files")) e.preventDefault();
  });
  window.addEventListener("drop", (e) => {
    if (!e.dataTransfer.files.length) return;
    e.preventDefault();
    load([...e.dataTransfer.files], $("dropzone").contains(e.target));
  });
  const textFile = element("button", "Open File", "link");
  textFile.prepend(icon("upload"));
  textFile.onclick = $("choose").onclick;
  $("textLab").querySelector(".toolbar").append(textFile);
  $("publicModes").hidden = false;
  setMode("image");
}
