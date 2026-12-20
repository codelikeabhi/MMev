import { activeName, change, connect, devices, generation, openLibrary, suggested } from "./models.js?v=6";
import { decorate, icon } from "./icons.js?v=3";

decorate();
const $ = (id) => document.getElementById(id);
const commandKey = /mac|iphone|ipad/i.test(navigator.userAgentData?.platform || navigator.platform);
$("modifier").textContent = commandKey ? "⌘" : "Ctrl";
$("run").setAttribute("aria-keyshortcuts", commandKey ? "Meta+Enter" : "Control+Enter");
const el = (tag, text, cls) => {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (cls) element.className = cls;
  return element;
};
function button(label, fn, glyph, cls = "action") {
  const b = el("button", label, cls);
  b.type = "button";
  b.onclick = fn;
  if (glyph) b.prepend(icon(glyph));
  return b;
}
const types = { choice: "Choice", noul: "Yes / No", score: "Score" };
const icons = { match: "compare", document: "pdf", json: "code", csv: "table" };
const pc = (x) => (100 * x).toFixed(1) + "%";
const points = (x) => (x > 0 ? "+" : "") + (x * 100).toFixed(2) + " pp";
const size = (file) =>
  file.size > 1048576
    ? (file.size / 1048576).toFixed(1) + " MB"
    : Math.ceil(file.size / 1024) + " KB";
const ext = (file) => file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
const post = (data) => ({
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    ...(generation() ? { "X-MMev-Generation": generation() } : {}),
  },
  body: JSON.stringify(data),
});
async function fetchOK(path, init) {
  let r;
  try {
    r = await fetch(path, init);
  } catch {
    throw new Error("Cannot reach MMev. Check that the local server is running, then try again.");
  }
  if (!r.ok) {
    const { detail } = await r.json().catch(() => ({}));
    throw new Error(
      typeof detail === "string"
        ? detail
        : "Check the file format, question types and options.",
    );
  }
  return r;
}
async function json(path, init) {
  return (await fetchOK(path, init)).json();
}

let model,
  formats,
  presets,
  mode,
  files = [],
  active,
  busy = false,
  dirty = false,
  edited = false,
  append = false;
let tab = "answers",
  pageURL,
  previewVersion = 0;
const runs = [];
const drafts = new Map();
const draftKey = () => JSON.stringify(model?.question ?? null);
const hasModel = () => model && !model.pending;
const incompatible = () => files.filter((f) => !model.modalities.includes(kind(f) === "audio" ? "audio" : formats[ext(f)][0]));

const packed = () => model?.packed && !model.balance_choices;
function notice(message = "", error = false) {
  if (message) $("runtimeInfo").hidePopover?.();
  $("progress").textContent = error ? "" : message;
  $("status").textContent = error ? message : "";
  $("status").className = error ? "error" : "";
  $("jump").hidden = !!message || busy || !active;
  if (error) $("status").scrollIntoView({ block: "nearest" });
}
function invalidate() {
  dirty = true;
  count();
  active = undefined;
  notice();
  render();
}
function questionsChanged() {
  edited = true;
  invalidate();
}
let pdfCalculations = false;
$("calculate").onchange = invalidate;
function count() {
  const n = $("questions").children.length;
  $("count").textContent = n;
  $("run").replaceChildren(
    icon("run"),
    "Run " + n + (n === 1 ? " Question" : " Questions"),
  );
  $("run").disabled = !hasModel() || busy || n < 1 || !!incompatible().length ||
    (model.question ? files.length !== 1 : !files.length && !$("note").value.trim());
  $("bottom").hidden = !hasModel();
  $("run").hidden = !hasModel();
  $("shortcut").hidden = !hasModel();
  $("manage").disabled = busy || !model;
  $("add").disabled = n >= 64;
  $("audioExits").hidden = !model?.audio_exits?.length || files.length !== 1 ||
    kind(files[0]) !== "audio" || !!$("note").value.trim();
  $("audioExits").disabled = n >= 64;
  $("pdfRule").hidden = !pdfCalculations || files.length !== 1 ||
    kind(files[0]) !== "document" || !!$("note").value.trim();
  $("calculate").disabled = busy;
  if ($("pdfRule").hidden) $("calculate").checked = false;
}
async function working(fn) {
  if (busy) return;
  const previous = document.activeElement;
  busy = true;
  for (const id of ["composer", "examples", "tabs", "out", "fileTools", "manage"])
    $(id).inert = true;
  $("workspace").setAttribute("aria-busy", "true");
  $("run").disabled = true;
  notice("Working locally…");
  try {
    await fn();
  } catch (e) {
    notice(e.message, true);
  } finally {
    busy = false;
    for (const id of ["composer", "examples", "tabs", "out", "fileTools", "manage"])
      $(id).inert = false;
    $("workspace").removeAttribute("aria-busy");
    count();
    if (!$("status").classList.contains("error")) notice();
    if (document.activeElement === document.body && previous?.isConnected)
      previous.focus({preventScroll:true});
  }
}
function modal(title, ...children) {
  $("dialogTitle").textContent = title;
  $("dialogBody").replaceChildren(...children);
  $("dialog").showModal();
}
$("close").onclick = () => $("dialog").close();
$("limits").onclick = () => {
  const list = el("dl");
  for (const [type, title] of Object.entries(titles)) {
    const keys = Object.keys(formats).filter((k) =>
      formats[k][0] === type || (type === "audio" && k === ".webm")
    );
    if (keys.length && (!model || model.modalities.includes(type)))
      list.append(
        el("dt", title),
        el("dd", keys.map((k) => k.slice(1).toUpperCase()).join(" · ")),
      );
  }
  const limits = model.question ? ["Use one audio recording up to 16 MiB and 30 seconds."] :
    ["Up to 16 MiB of files and 32 blocks including context."];
  const supports = (type) => model.modalities.includes(type);
  if (supports("image") || supports("document")) limits.push("Up to 12 images or pages.");
  if (supports("document")) limits.push("Up to eight pages per PDF.");
  if (supports("video")) limits.push("Videos can run up to 30 seconds. Each uses up to eight frames and its soundtrack.");
  if (supports("audio") && !model.question) limits.push("Up to four audio tracks of 30 seconds each.");
  if (supports("audio")) limits.push("Raw audio is mono. Use 16 kHz big-endian L16 or 8 kHz A-law or μ-law.");
  modal("Formats and Limits", list, el("p", limits.join(" ")));
};
function kind(file) {
  const extension = ext(file);
  if (extension === ".json" || extension === ".jsonl") return "json";
  if (extension === ".csv") return "csv";
  if (extension === ".webm" && file.type.startsWith("audio/")) return "audio";
  return formats[extension]?.[0];
}
async function block(file) {
  const [type, mime_type] = formats[ext(file)];
  if (type === "text") {
    const text = new TextDecoder("utf-8", { fatal: true }).decode(
      await file.arrayBuffer(),
    );
    if (!text.trim() || text.length > 100000)
      throw new Error("Use 1–100,000 characters in each text file.");
    return { type, text };
  }
  const data = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("Could not read " + file.name));
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.readAsDataURL(file);
  });
  if (kind(file) === "audio" && type === "video")
    return { type: "audio", mime_type: "audio/webm", data };
  return { type, mime_type, data };
}
function showFiles(selected) {
  const pair = selected === undefined && files.length === 2 && kind(files[0]) === "document" && kind(files[1]) === "json";
  selected ??= 0;
  $("fileList").replaceChildren();
  files.forEach((file, i) => {
    const line = el("div", undefined, "fileRow");
    const open = button(
      "",
      () => showFiles(i),
      icons[kind(file)] || kind(file),
      "fileName",
    );
    open.append(el("span", file.name), el("small", size(file)));
    open.setAttribute("aria-pressed", pair || selected === i);
    const remove = button(
      "",
      () => {
        files.splice(i, 1);
        showFiles();
        invalidate();
      },
      "close",
    );
    remove.setAttribute("aria-label", "Remove " + file.name);
    line.append(open, remove);
    $("fileList").append(line);
  });
  preview(files[selected], 1, false, pair ? files[1] : null);
}
async function preview(file, page = 1, decoded = false, record = null) {
  const version = ++previewVersion;
  URL.revokeObjectURL(pageURL);
  const box = $("preview");
  box.replaceChildren();
  box.classList.remove("pairedPreview");
  if (!file) {
    box.append(
      button(
        model?.question ? "Choose or Drop a Recording" : "Choose or Drop Files",
        () => $("attach").click(),
        "upload",
      ),
    );
    return;
  }
  const type = kind(file);
  try {
    if (formats[ext(file)][0] === "text") {
      const text = (await block(file)).text;
      if (version === previewVersion) box.append(el("pre", text));
      return;
    }
    let blob = file,
      tag = type === "image" ? "img" : type,
      total = 0;
    if (type === "document" || decoded) {
      box.textContent = "Preparing preview…";
      const response = await fetchOK(
        "./v1/preview?page=" + page,
        post(await block(file)),
      );
      blob = await response.blob();
      total = Number(response.headers.get("X-Frames"));
      tag = total ? "img" : "audio";
    }
    if (version !== previewVersion) return;
    const view = el(tag);
    pageURL = URL.createObjectURL(blob);
    view.alt = file.name;
    view.controls = true;
    view.preload = "metadata";
    view.src = pageURL;
    view.onerror = () => {
      if (version !== previewVersion) return;
      if (!decoded && type !== "document") preview(file, 1, true);
      else box.textContent = "Preview unavailable. Run to check this file.";
    };
    box.replaceChildren(view);
    if (tag === "img") {
      const expand = button(
        "",
        () => {
          const large = el("img");
          large.src = pageURL;
          large.alt = file.name;
          modal(file.name, large);
        },
        "expand",
        "expand",
      );
      expand.setAttribute("aria-label", "Enlarge Preview");
      box.append(expand);
    }
    if (record) {
      const text = (await block(record)).text;
      if (version !== previewVersion) return;
      const pre = el("pre");
      for (const line of text.slice(0, 5000).split("\n")) {
        const i = line.indexOf(":");
        pre.append(line.slice(0, i + 1), el("span", line.slice(i + 1), i < 0 ? "" : "jsonValue"), "\n");
      }
      if (text.length > 5000) pre.append("Select the JSON file to read more.");
      box.classList.add("pairedPreview");
      box.append(pre);
    }
    if (total > 1) {
      const pager = el("div", undefined, "pager");
      const prev = button("Previous", () => preview(file, page - 1, true)),
        next = button("Next", () => preview(file, page + 1, true));
      prev.disabled = page === 1;
      next.disabled = page === total;
      pager.append(
        prev,
        el(
          "span",
          (type === "document" ? "Page " : "Frame ") + page + " / " + total,
        ),
        next,
      );
      box.append(pager);
    }
  } catch (e) {
    if (version === previewVersion) box.textContent = e.message;
  }
}
function upload(incoming, extra) {
  if (busy || !model || !incoming.length) return;
  if (model.question && incoming.length !== 1) return notice("Choose one recording for this classifier.", true);
  if (model.question) extra = false;
  const next = [...(extra ? files : []), ...incoming];
  const invalid = next.find((f) => !Object.hasOwn(formats, ext(f)) || !f.size);
  if (invalid)
    return notice(
      invalid.name + (invalid.size ? " is unsupported. See Formats and Limits for accepted files." : " is empty. Choose a file with content."),
      true,
    );
  if (
    next.some(
      (f) =>
        !model.modalities.includes(
          kind(f) === "audio" ? "audio" : formats[ext(f)][0],
        ),
    )
  )
    return notice("This model cannot read that file type.", true);
  if (next.length > 32 || next.reduce((n, f) => n + f.size, 0) > 16777216)
    return notice("Use up to 32 files totalling 16 MiB.", true);
  const suggested = kind(incoming[0]);
  if (
    !extra &&
    !edited &&
    next.length === 1 &&
    suggested !== mode &&
    presets[suggested]
  ) {
    setMode(suggested);
    setQuestions(presets[mode].questions);
  }
  files = next;
  showFiles(extra ? files.length - incoming.length : undefined);
  invalidate();
}
$("attach").onclick = () => {
  append = false;
  $("files").click();
};
$("append").onclick = () => {
  append = true;
  $("files").click();
};
$("files").onchange = (e) => {
  upload([...e.target.files], append);
  e.target.value = "";
};
$("drop").ondragover = (e) => {
  e.preventDefault();
  $("drop").classList.add("over");
};
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = (e) => {
  e.preventDefault();
  $("drop").classList.remove("over");
  upload([...e.dataTransfer.files], dirty);
};
$("addNote").onclick = () => {
  $("context").hidden = false;
  $("note").focus();
};
$("note").oninput = invalidate;

function validate(data) {
  if (
    !data ||
    typeof data !== "object" ||
    Array.isArray(data) ||
    !Object.keys(data).length ||
    Object.keys(data).length > 64
  )
    throw new Error("Use an object with 1–64 questions.");
  for (const [key, q] of Object.entries(data)) {
    if (
      !/^[a-zA-Z0-9_-]{1,64}$/.test(key) ||
      !Object.hasOwn(types, q?.type) ||
      typeof q.instructions !== "string" ||
      !q.instructions.trim() ||
      q.instructions.length > 4096
    )
      throw new Error(
        "Each question needs a short key, a type and instructions.",
      );
    if (
      Object.keys(q).some(
        (k) => !["type", "instructions", "criteria"].includes(k),
      )
    )
      throw new Error(
        "Use only type, instructions and criteria for " + key + ".",
      );
    if (q.type === "noul") {
      if (
        q.criteria != null &&
        (!["true_description", "false_description"].every(
          (k) => typeof q.criteria[k] === "string" && q.criteria[k].trim(),
        ) ||
          Object.keys(q.criteria).length !== 2)
      )
        throw new Error("Provide both yes and no descriptions or neither.");
      continue;
    }
    const choice = q.type === "choice";
    if (
      !q.criteria ||
      typeof q.criteria !== "object" ||
      Array.isArray(q.criteria) === choice
    )
      throw new Error(
        "Choice criteria are an object. Score criteria are an ordered array.",
      );
    const labels = choice ? Object.keys(q.criteria) : q.criteria;
    if (
      labels.length < 2 ||
      labels.length > 26 ||
      new Set(labels).size !== labels.length ||
      labels.some(
        (s) =>
          typeof s !== "string" ||
          !s.trim() ||
          s.trim() !== s ||
          (choice && s.length > 128),
      ) ||
      (choice &&
        Object.values(q.criteria).some(
          (x) => x !== null && typeof x !== "string",
        ))
    )
      throw new Error("Provide 2–26 distinct labels for " + key + ".");
  }
  return data;
}
function question(key, original) {
  const details = el("details", undefined, "question");
  details.dataset.key = key;
  const summary = el("summary");
  const name = el("span", original.instructions || "New Question", "qTitle"),
    type = el("span", types[original.type], "qType");
  summary.append(type, name, icon("chevron"));
  const editor = el("div", undefined, "editor");
  const prompt = el("textarea");
  prompt.setAttribute("aria-label", "Question");
  prompt.value = original.instructions;
  prompt.rows = 2;
  prompt.maxLength = 4096;
  const select = el("select");
  select.setAttribute("aria-label", "Question Type");
  for (const [value, label] of Object.entries(types))
    select.add(new Option(label, value));
  select.value = original.type;
  const options = el("textarea");
  options.setAttribute("aria-label", "Options, one per line");
  options.value = (
    original.type === "choice"
      ? Object.keys(original.criteria)
      : original.type === "score"
        ? original.criteria
        : []
  ).join("\n");
  const hint = el("label");
  function update() {
    name.textContent = prompt.value.trim() || "New Question";
    type.textContent = types[select.value];
    options.hidden = hint.hidden = select.value === "noul";
    options.rows = Math.max(2, Math.min(6, options.value.split("\n").length));
    const title =
      select.value === "score"
        ? "Levels · Lowest First, One per Line"
        : "Choices · One per Line";
    if (!hint.firstChild) hint.append(title, options);
    else hint.firstChild.textContent = title;
  }
  update();
  const row = el("div", undefined, "row");
  row.append(
    select,
    el("code", key),
    button(
      "Remove",
      () => {
        details.remove();
        count();
        questionsChanged();
      },
      "close",
    ),
  );
  editor.append(row, prompt, hint);
  details.append(summary, editor);
  details.oninput = () => {
    update();
    questionsChanged();
  };
  details.read = () => {
    const q = { type: select.value, instructions: prompt.value.trim() };
    if (q.type === "noul") {
      if (original.type === "noul" && original.criteria)
        q.criteria = original.criteria;
    } else {
      const entries = options.value
        .split("\n")
        .map((x) => x.trim())
        .filter(Boolean);
      if (new Set(entries).size !== entries.length)
        throw new Error("Each option must be distinct.");
      q.criteria =
        q.type === "choice"
          ? Object.fromEntries(
              entries.map((k) => [
                k,
                original.type === "choice" &&
                Object.hasOwn(original.criteria, k)
                  ? original.criteria[k]
                  : null,
              ]),
            )
          : entries;
    }
    return [key, q];
  };
  $("questions").append(details);
  count();
  return details;
}
function read() {
  return Object.fromEntries([...$("questions").children].map((d) => d.read()));
}
function setQuestions(data) {
  $("questions").replaceChildren();
  if (model?.question) {
    const fixed = el("div", undefined, "fixedQuestion");
    fixed.append(el("p", model.question.instructions), el("small", Object.keys(model.question.criteria).join(" · ")));
    fixed.read = () => ["classification", model.question];
    $("questions").append(fixed);
    count();
    return;
  }
  Object.entries(data).forEach(([k, q]) => question(k, q));
}
function appendQuestion(spec) {
  let i = 1;
  const keys = [...$("questions").children].map((d) => d.dataset.key);
  while (keys.includes("q" + i)) i++;
  const entry = question("q" + i, spec);
  entry.open = true;
  entry.querySelector("textarea").focus();
  questionsChanged();
}
$("add").onclick = () => appendQuestion({ type: "noul", instructions: "" });
$("audioExits").onchange = (event) => {
  const route = model.audio_exits[event.target.selectedIndex - 1];
  event.target.selectedIndex = 0;
  if (route) appendQuestion(route.question);
};
$("editJson").onclick = () => {
  try {
    const area = el("textarea");
    area.spellcheck = false;
    area.rows = 18;
    area.setAttribute("aria-label", "Questions JSON");
    area.value = JSON.stringify(read(), null, 2);
    const error = el("p", "", "error");
    modal(
      "Questions JSON",
      area,
      error,
      button(
        "Apply Questions",
        () => {
          try {
            setQuestions(validate(JSON.parse(area.value)));
            $("dialog").close();
            questionsChanged();
          } catch (e) {
            error.textContent = e.message;
          }
        },
        "check",
        "solid",
      ),
    );
  } catch (e) {
    notice(e.message, true);
  }
};
function setMode(next) {
  mode = next;
  for (const b of $("examples").children)
    b.setAttribute("aria-pressed", b.dataset.mode === mode);
}
function choose(name, run, filenames) {
  if (dirty && !active && !window.confirm("Replace your files and unsaved edits with " + (run ? "this previous run" : "the " + presets[name].label + " example") + "?")) return;
  working(async () => {
    const task = presets[name];
    const next =
      run?.files ??
      (await Promise.all(
        (filenames ?? task.files).map(async (f) => {
          const blob = await (await fetchOK("./samples/" + f)).blob();
          return new File([blob], f, { type: blob.type });
        }),
      ));
    setMode(name);
    dirty = run?.dirty ?? false;
    edited = run?.edited ?? false;
    files = next;
    $("note").value = run?.note || "";
    $("calculate").checked = !!run?.calculate;
    $("context").hidden = !$("note").value;
    setQuestions(run?.questions ?? task.questions);
    showFiles();
    active = run;
    render();
    if (!run && packed()) await predict();
  });
}
$("reset").onclick = () => choose(mode);

function entries(answer) {
  if (answer.type === "noul")
    return [
      ["No", 1 - answer.noul],
      ["Yes", answer.noul],
    ];
  return Object.entries(answer.probabilities).map(([key, p]) => [
    answer.legend?.[key] ?? key,
    p,
  ]);
}
function ranked(answer) {
  return entries(answer).sort(
    ([k, a], [j, b]) =>
      b - a || Number(j === answer.choice) - Number(k === answer.choice),
  );
}
function answerCard(key, answer) {
  const card = el("article", undefined, "answer"),
    info = el("div"),
    bars = el("div", undefined, "bars");
  const items = ranked(answer),
    [winner, confidence] = items[0];
  const small = el("div", key + " · " + types[answer.type], "eyebrow");
  info.append(
    small,
    el("p", active.questions[key].instructions),
    el("h3", winner),
  );
  if (answer.calculation) {
    const c = answer.calculation;
    small.textContent = key + " · Calculated";
    bars.append(
      el("strong", c.field + " · " + c.value + "% " + c.operator + " " + c.threshold + "%"),
      el("small", "PDF text · Page " + c.page + ", line " + c.line),
      el("small", "Check the extracted value against the page. Model alone gave Yes " + pc(c.model_noul) + "."),
    );
    card.append(info, bars);
    return card;
  }
  if (active.calculate && answer.type === "noul") small.textContent += " · Model";
  if (answer.type === "score")
    info.append(
      el(
        "small",
        "Expected " + answer.score.toFixed(2) + " / " + (items.length - 1),
      ),
    );
  const flag = el("span", "Review", "flag");
  flag.dataset.confidence = confidence * 100;
  flag.hidden = confidence * 100 >= Number($("threshold").value);
  small.append(flag);
  for (const [label, p] of items) {
    const line = el("div", undefined, "prob");
    const track = el("span", undefined, "track");
    const fill = el("i");
    fill.style.width = p * 100 + "%";
    track.append(fill);
    line.append(el("span", label), track, el("span", pc(p)));
    bars.append(line);
  }
  card.append(info, bars);
  return card;
}
function render(next = "answers") {
  tab = next;
  for (const name of ["answers", "checks", "json"]) {
    $(name + "Tab").setAttribute("aria-pressed", name === tab);
    $(name + "Tab").disabled = !active && name !== "answers";
  }
  $("history").hidden = !runs.length;
  $("backToQuestions").hidden = !active;
  $("jump").hidden = busy || !active || !!$("status").textContent;
  $("review").hidden = !active || tab !== "answers";
  $("fileTools").replaceChildren();
  $("pct").textContent = $("threshold").value + "%";
  const out = $("out"),
    meta = $("meta");
  out.replaceChildren();
  meta.replaceChildren();
  if (!active && model?.pending && suggested()) {
    const start = $("loadPanel").content.cloneNode(true);
    decorate(start);
    const profile = suggested();
    start.querySelector("#suggested").textContent = profile.name;
    start.querySelector("#suggestedDetail").textContent = profile.path ? "Local Checkpoint" :
      model.offline ? "Offline · Cached Weights Required" : "First Download · 10.3 GB";
    const load = start.querySelector("#load");
    load.disabled = !$("questions").children.length || (!files.length && !$("note").value.trim());
    load.onclick = () => working(async () => {
      notice("Loading model…");
      await change("load", profile);
      if (incompatible().length) throw new Error("Choose inputs supported by this model.");
      await predict();
      if (matchMedia("(max-width: 830px)").matches) jumpTo("results");
    });
    start.querySelector("#addLocal").onclick = () => openLibrary(true).catch((e) => notice(e.message, true));
    out.append(start);
    return;
  }
  if (!active) {
    const blank = el("div", undefined, "empty");
    blank.append(
      el("h3", model?.question ? "Classify a Recording" : "Ready for Your Questions"),
      el(
        "p",
        model?.question ? "Choose a single clip. The model always picks one of its trained options, even for unfamiliar sounds." :
        "Run to see each answer and its probability distribution. Open Checks to test whether other questions, the order of choices or individual files make a difference.",
      ),
    );
    out.append(blank);
    return;
  }
  const { result, ms, questions } = active;
  const n = Object.keys(questions).length;
  $("readyCount").textContent = "View " + n + (n === 1 ? " Answer" : " Answers");
  const tokens = result.usage?.total_input_tokens;
  meta.append(
    el(
      "span",
      n +
        (n === 1 ? " question" : " questions") +
        (packed() ? " · 1 pass" : "") +
        (tokens ? " · " + tokens.toLocaleString() + " tokens" : ""),
    ),
    el("span", Math.round(ms) + " ms"),
  );
  if (tab === "checks") return checks();
  if (tab === "json") {
    const record = {
      questions,
      files: active.files.map((f) => f.name),
      result,
      checks: active.checks,
    };
    const raw = JSON.stringify(record, null, 2);
    const copy = button(
      "Copy JSON",
      async () => {
        try {
          await navigator.clipboard.writeText(raw);
          copy.replaceChildren(icon("check"), "Copied");
        } catch {
          const range = document.createRange();
          range.selectNodeContents(out.querySelector("pre"));
          window.getSelection()?.removeAllRanges();
          window.getSelection()?.addRange(range);
          copy.textContent = "Text selected for copying";
        }
      },
      "copy",
    );
    out.append(copy, el("pre", raw));
    return;
  }
  for (const [key, answer] of Object.entries(result.answers))
    out.append(answerCard(key, answer));
  if (active.files.length > 1) {
    const tools = $("fileTools");
    tools.append(
      button(
        "Compare a Field",
        () => {
          render("checks");
          const select = document.querySelector(".experiments select");
          select.selectedIndex = 0;
          select.onchange();
        },
        "compare",
        "action compareField",
      ),
    );
    if (mode === "match" && !dirty) {
      tools.append(
        button(
          "Switch Record",
          () =>
            choose("match", undefined, [
              "latitude.png",
              active.files[1].name === "reading-1.json"
                ? "reading-2.json"
                : "reading-1.json",
            ]),
          "next",
        ),
      );
    }
  }
}
$("threshold").oninput = () => {
  const cutoff = Number($("threshold").value);
  $("pct").textContent = cutoff + "%";
  for (const flag of $("out").querySelectorAll("[data-confidence]"))
    flag.hidden = Number(flag.dataset.confidence) >= cutoff;
};
function jumpTo(id) {
  $(id).focus({ preventScroll: true });
  $(id).scrollIntoView({ block: "start" });
}
$("jump").onclick = () => {
  if (tab !== "answers") render();
  jumpTo("results");
};
$("backToQuestions").onclick = () => jumpTo("questions");
for (const tabName of ["answers", "checks", "json"])
  $(tabName + "Tab").onclick = () => render(tabName);
$("history").onclick = () => {
  const items = runs.map((run) =>
    button(
      (run.files.map((f) => f.name).join(" + ") || "Text") +
        " · " +
        Object.keys(run.questions).length +
        " questions",
      () => {
        $("dialog").close();
        choose(run.mode, run);
      },
      "history",
      "recent",
    ),
  );
  modal(
    "Recent Runs",
    ...items,
    button(
      "Clear History",
      () => {
        runs.length = 0;
        $("dialog").close();
        $("history").hidden = true;
      },
      "close",
    ),
  );
};
async function submit(input, questions, rotate, calculate = false) {
  const query = new URLSearchParams();
  if (rotate) query.set("rotate", rotate);
  if (calculate) query.set("compare_pdf_percentages", "true");
  return json(
    "./v1/decisions" + (query.size ? "?" + query : ""),
    post({ input, questions }),
  );
}
async function inputs(run) {
  const blocks = await Promise.all(run.files.map(block));
  if (run.note.trim()) blocks.unshift({ type: "text", text: run.note });
  if (!blocks.length || blocks.length > 32)
    throw new Error("Provide 1–32 files or text blocks.");
  return blocks;
}
async function predict() {
  const questions = validate(read());
  const run = {
    mode,
    files: [...files],
    note: $("note").value,
    questions,
    dirty,
    edited,
    checks: [],
    calculate: !$("pdfRule").hidden && $("calculate").checked,
  };
  notice("Running locally…");
  $("run").replaceChildren(icon("run"), "Running…");
  const blank = $("out").querySelector(".empty");
  if (blank) {
    const n = Object.keys(questions).length;
    blank.replaceChildren(
      el("h3", "Evaluating " + n + (n === 1 ? " question" : " questions")),
      el("p", "Answer probabilities will appear here when the model finishes."),
    );
  }
  const start = performance.now();
  try {
    run.result = await submit(await inputs(run), questions, null, run.calculate);
  } catch (error) {
    if (blank) render();
    throw error;
  }
  run.ms = performance.now() - start;
  runs.unshift(run);
  runs.length = Math.min(runs.length, 5);
  active = run;
  render();
  notice();
}
$("composer").onsubmit = (e) => {
  e.preventDefault();
  if ($("run").disabled || busy) return;
  working(async () => {
    await predict();
    if (matchMedia("(max-width: 830px)").matches) jumpTo("results");
  });
};
document.addEventListener("keydown", (e) => {
  if (
    e.key === "Enter" &&
    (e.ctrlKey || e.metaKey) &&
    !$("dialog").open &&
    !$("library").open &&
    !$("run").disabled
  ) {
    e.preventDefault();
    $("composer").requestSubmit();
  }
});

function checks() {
  const out = $("out");
  const group = el("div", undefined, "experiments");
  const controls = el("select");
  controls.setAttribute("aria-label", "Comparison");
  const tests = [];
  const names = [
    ...(active.note.trim() ? ["Text Context"] : []),
    ...active.files.map((f) => f.name),
  ];
  function add(label, description, method, value) {
    controls.add(new Option(label, String(tests.length)));
    tests.push({ label, description, method, value });
  }
  if (active.files.length > 1) {
    add(
      "Compare a Field",
      "Read one field in each file separately. The score estimates how often independent draws would pick the same answer.",
      "field",
    );
  }
  if (names.length > 1) {
    names.forEach((name, index) =>
      add(
        "Without " + name,
        "Run the same questions again, leaving this input out. A change shows sensitivity to that input, not proof of causality.",
        "omit",
        index,
      ),
    );
  }
  if (active.files.length > 1)
    add(
      "Compare Each File",
      "Ask each question about one file at a time, excluding any shared text. Use questions that each file can answer independently.",
      "files",
    );
  if (packed() && Object.keys(active.questions).length > 1)
    add(
      "Packed vs. Separate",
      "Run each question alone with identical evidence. Compare probabilities and the cost of reading the files repeatedly.",
      "separate",
    );
  if (
    !model.balance_choices &&
    ["gemma", "transformers"].includes(model.backend)
  ) {
    for (const [key, q] of Object.entries(active.questions)) {
      if (q.type === "choice")
        add(
          "Rotate Options · " + key,
          "Move the first choice to the end after sorting the keys. Compare the same labels and check whether any other answers change.",
          "rotate",
          key,
        );
    }
  }
  if (!tests.length) {
    out.append(
      el(
        "p",
        "Add another file or text context to test what changes without one input. Packed and order checks require a compatible model.",
      ),
    );
    return;
  }
  const explanation = el("p");
  const report = el("div", undefined, "report");
  const field = el("div", undefined, "fieldConfig");
  const spec =
    active.checks.find((c) => c.method === "field")?.questions.field ??
    presets[mode].field ??
    (mode === "mixed"
      ? {
          instructions: "Which currency is shown?",
          criteria: { USD: null, EUR: null, GBP: null, Other: null },
        }
      : { instructions: "", criteria: {} });
  const instructions = el("textarea"),
    labels = el("textarea");
  instructions.rows = 2;
  instructions.placeholder = "Which value does this file show?";
  instructions.value = spec.instructions;
  labels.value = Object.keys(spec.criteria).join("\n");
  labels.rows = Math.max(3, Math.min(6, Object.keys(spec.criteria).length));
  for (const [title, input] of [
    ["Question for Each File", instructions],
    ["Options · One per Line", labels],
  ]) {
    const label = el("label", title);
    label.append(input);
    field.append(label);
  }
  field.oninput = () => report.replaceChildren();

  const start = button(
    "Run Check",
    () =>
      working(async () => {
        const test = tests[controls.selectedIndex];
        report.replaceChildren(el("p", "Running comparison…"));
        try {
          let questions = active.questions;
          if (test.method === "field") {
            const list = labels.value
              .split("\n")
              .map((s) => s.trim())
              .filter(Boolean);
            if (new Set(list).size !== list.length)
              throw new Error("Use distinct choices");
            questions = validate({
              field: {
                type: "choice",
                instructions: instructions.value.trim(),
                criteria: Object.fromEntries(list.map((k) => [k, null])),
              },
            });
          }
          const result = await experiment(test, questions);
          active.checks = active.checks.filter(
            (r) => r.method !== test.method || r.value !== test.value,
          );
          active.checks.unshift(result);
          show(result);
        } catch (e) {
          report.replaceChildren(el("p", e.message, "error"));
        }
      }),
    "compare",
    "solid",
  );
  function show(check) {
    report.replaceChildren();
    if (!check) return;
    if (check.method === "files" || check.method === "field") {
      report.append(
        el(
          "h3",
          check.method === "files"
            ? "Answers by File"
            : pc(check.agreement.field.overlap) + " overlap",
        ),
        el(
          "p",
          "Overlap is the chance that independent draws from all the distributions pick the same option. It does not measure correctness.",
        ),
      );
      for (const [key, agreement] of Object.entries(check.agreement)) {
        const item = el("div", undefined, "shift");
        item.append(
          el(
            "div",
            key + " · " + pc(agreement.overlap) + " overlap",
            "eyebrow",
          ),
          el("p", check.questions[key].instructions),
        );
        check.results.forEach((result, i) => {
          const line = el("div", undefined, "byFile");
          const [winner, confidence] = ranked(result.answers[key])[0];
          line.append(
            el("span", active.files[i].name),
            el("strong", winner),
            el("span", pc(confidence)),
          );
          item.append(line);
        });
        report.append(item);
      }
      return;
    }
    const tokenCount = active.result.usage?.total_input_tokens;
    const changes = Object.values(check.rows).filter(
      (x) => x.before !== x.after,
    ).length;
    report.append(
      el(
        "h3",
        changes
          ? changes + (changes === 1 ? " Answer Changed" : " Answers Changed")
          : "Same Top Answers",
      ),
    );
    if (tokenCount && check.tokens) {
      const metrics = el("div", undefined, "metrics");
      for (const [label, n, t] of [
        ["Original", tokenCount, active.ms],
        ["Comparison", check.tokens, check.ms],
      ]) {
        const side = el("div");
        side.append(
          el("small", label),
          el("strong", n.toLocaleString() + " tokens"),
          el("small", Math.round(t) + " ms"),
        );
        metrics.append(side);
      }
      report.append(metrics);
      if (check.method === "separate")
        report.append(
          el(
            "p",
            "Packing saved " +
              (check.tokens - tokenCount).toLocaleString() +
              " input tokens (" +
              pc(1 - tokenCount / check.tokens) +
              "). Timing includes local requests.",
          ),
        );
    }
    for (const [key, row] of Object.entries(check.rows)) {
      const item = el("div", undefined, "shift");
      const title = el("div", key, "eyebrow");
      if (row.before !== row.after) title.append(el("span", "Changed", "flag"));
      item.append(
        title,
        el("p", active.questions[key].instructions),
        el("strong", row.before + " → " + row.after),
        el(
          "small",
          "Largest shift · " +
            row.label +
            " " +
            pc(row.p) +
            " → " +
            pc(row.q) +
            " (" +
            points(row.q - row.p) +
            ")",
        ),
      );
      report.append(item);
    }
    report.append(
      el(
        "small",
        "pp = percentage points. Small changes can come from numerical rounding.",
      ),
    );
  }
  controls.onchange = () => {
    const test = tests[controls.selectedIndex];
    field.hidden = test.method !== "field";
    explanation.textContent = test.description;
    show(
      active.checks.find(
        (c) => c.method === test.method && c.value === test.value,
      ),
    );
  };
  group.append(controls, start, explanation, field);
  out.append(group, report);
  if (active.checks.length)
    controls.selectedIndex = tests.findIndex(
      (t) =>
        t.method === active.checks[0].method &&
        t.value === active.checks[0].value,
    );
  controls.onchange();
}
async function experiment(test, questions) {
  const { result } = active;
  const begin = performance.now();
  const blocks = await inputs(active);
  const { method, value } = test;
  if (method === "files" || method === "field") {
    const comparison = await json(
      "./v1/compare",
      post({ input: blocks.slice(-active.files.length), questions }),
    );
    return {
      method,
      value,
      questions,
      ms: performance.now() - begin,
      ...comparison,
    };
  }
  let answers = Object.create(null),
    tokens = 0;
  if (method === "separate") {
    for (const [key, q] of Object.entries(questions)) {
      const single = await submit(blocks, { [key]: q }, null, active.calculate);
      answers[key] = single.answers[key];
      tokens += single.usage.total_input_tokens;
    }
  } else {
    if (method === "omit") blocks.splice(value, 1);
    const alternate = await submit(
      blocks,
      questions,
      method === "rotate" ? value : null,
      active.calculate,
    );
    answers = alternate.answers;
    tokens = alternate.usage?.total_input_tokens;
  }
  const rows = Object.fromEntries(
    Object.entries(result.answers).map(([key, a]) => {
      const other = answers[key],
        probs = new Map(entries(other));
      const shifts = entries(a).map(([label, p]) => ({
        label,
        p,
        q: probs.get(label),
      }));
      shifts.sort((a, b) => Math.abs(b.q - b.p) - Math.abs(a.q - a.p));
      return [
        key,
        { before: ranked(a)[0][0], after: ranked(other)[0][0], ...shifts[0] },
      ];
    }),
  );
  return {
    method,
    value,
    ms: performance.now() - begin,
    tokens,
    rows,
    answers,
  };
}
const titles = { image: "Images", audio: "Audio", video: "Video", document: "Documents", text: "UTF-8 Text" };

function showRuntime(info) {
  const button = $("support");
  button.hidden = !hasModel();
  if (button.hidden) return;
  const device = model.device?.split(":")[0];
  const runtime = devices(info)[device];
  const gpu = runtime && device !== "cpu";
  const hardware = gpu ? "GPU" : runtime || model.device || "Model";
  const [method, aboutMethod] = model.balance_choices
    ? ["Averaged", "MMev rotates the choices and averages the probabilities across multiple passes to reduce order bias."]
    : packed()
    ? ["1 pass", "The model reads the files once and answers all questions together. Each question is isolated from the others."]
    : model.question
    ? ["Audio", "The classifier scores one recording against its fixed set of labels."]
    : model.backend === "transformers"
    ? ["Transformers", "The model processes each question separately with the same files."]
    : ["Custom", "The connected model determines how to evaluate the questions."];
  $("hardware").textContent = hardware;
  $("deviceTitle").textContent = gpu ? "GPU · " + runtime : hardware;
  $("deviceInfo").textContent = gpu
    ? "The model runs on the graphics processor of the machine hosting MMev."
    : device === "cpu" ? "The model runs on the computer’s main processor."
    : "The selected model manages its own execution.";
  $("method").textContent = method;
  $("methodTitle").textContent = packed() ? "All Questions in One Pass" : method;
  $("methodInfo").textContent = aboutMethod;
  button.setAttribute("aria-label", hardware + " · " + method + ". Show how the model runs");
}

let templates;
function ready(info) {
  pdfCalculations = !!info.pdf_calculations;
  $("calculate").checked = false;
  if (model && mode) {
    drafts.set(draftKey(), {
      mode, files, dirty, edited, note: $("note").value,
      questions: [...$("questions").children],
    });
  }
  active = undefined;
  runs.length = 0;
  notice();
  model = info.data[0] || { pending: true, offline: info.offline, modalities: Object.keys(titles) };
  const fixed = !!model.question;
  const prompt = el("option", "Add a Trained Audio Question");
  prompt.disabled = true;
  $("audioExits").replaceChildren(prompt, ...(model.audio_exits || []).map(
    ({ question }) => el("option", question.instructions),
  ));
  $("audioExits").selectedIndex = 0;
  $("workspace").hidden = false;
  $("compact").hidden = !info.workspace;
  $("examples").hidden = fixed;
  $("model").textContent = activeName() || (model.pending ? "Models" : model.id);
  $("manage").setAttribute("aria-label", info.workspace ? "Models · " + (activeName() || "Choose or Add a Model") : "Model Details");
  $("manage").title = info.workspace ? "Switch or Configure Models" : "Model Details";
  $("manage").dataset.loaded = String(hasModel());
  $("manage").disabled = false;
  $("lead").textContent = fixed ? "Upload one recording and compare probabilities across the trained options." :
    "Combine files, ask several questions and inspect the probability of each answer.";
  $("engine").replaceChildren(icon("shield"), "Files stay on this device");
  showRuntime(info);
  const allowed = model.modalities;
  $("files").accept = Object.keys(formats)
    .filter((k) => allowed.includes(formats[k][0]) || (k === ".webm" && allowed.includes("audio")))
    .join(",");
  $("files").multiple = !fixed;
  $("attach").replaceChildren(icon("upload"), fixed ? "Choose Audio" : "Choose Files");
  $("editJson").hidden = $("add").hidden = $("append").hidden = $("reset").hidden = fixed;
  $("checksTab").hidden = fixed;
  $("addNote").hidden = !allowed.includes("text");
  $("threshold").value = fixed ? "90" : "80";
  presets = structuredClone(templates);
  const available = ["mixed", "match", ...Object.keys(presets).filter((k) => !["mixed","match"].includes(k))].filter((key) =>
    presets[key].files.every((f) => allowed.includes(formats[ext({ name: f })][0])),
  );
  $("examples").replaceChildren();
  if (!available.length) throw new Error("This model has no supported input type.");
  if (fixed) {
    presets.audio.questions = { classification: model.question };
    presets.audio.files = [];
  } else {
    for (const key of available) {
      const b = button(presets[key].label, () => choose(key), icons[key] || key, "example");
      b.dataset.mode = key;
      $("examples").append(b);
    }
  }
  const draft = drafts.get(draftKey());
  if (!draft) {
    dirty = false;
    edited = false;
    files = [];
    $("context").hidden = true;
    $("note").value = "";
    choose(available[0]);
    return;
  }
  ({ files, dirty, edited } = draft);
  setMode(draft.mode);
  $("note").value = draft.note;
  $("context").hidden = !draft.note;
  $("questions").replaceChildren(...draft.questions);
  showFiles();
  count();
  render();
  if (incompatible().length) {
    notice("This model cannot read " + incompatible().map(f => f.name).join(", ") + ". Replace those files or switch back in Models.", true);
  }
}
$("manage").onclick = () => {
  if (generation()) {
    openLibrary().catch(e => notice(e.message, true));
    return;
  }
  modal("Model Details", el("h3", model.id),
    el("p", "This API server uses a fixed model. To manage local models, open the multimodal playground in another terminal."),
    el("pre", "mmev playground"), el("p", "Open http://127.0.0.1:8010/ and select Models."));
};
$("credits").onclick = async () => {
  try {
    const response = await fetchOK("./samples/credits.txt");
    const sections = (await response.text()).trim().split(/\n\n+/).slice(1);
    const body = el("div", undefined, "sources");
    for (const part of sections) {
      const [caption, ...links] = part.split("\n");
      const section = el("section");
      section.append(el("p", caption));
      for (const line of links) {
        if (!line.startsWith("https://")) continue;
        const target = new URL(line);
        const event = target.pathname.split("/eventpage/")[1];
        const link = el("a", event ? "USGS · " + event : target.hostname.replace(/^www\./, ""));
        link.href = target.href;
        link.target = "_blank";
        link.rel = "noreferrer";
        link.append(icon("external"));
        section.append(link);
      }
      body.append(section);
    }
    modal("Sources and Licenses", body);
  } catch (error) { notice(error.message, true); }
};
async function init() {
  const [info, types, examples, match] = await Promise.all([
    json("./v1/models?include_question=true"),
    json("./v1/formats"),
    json("./samples/examples.json?v=6"),
    json("./samples/match.json?v=6"),
  ]);
  formats = types;
  templates = { ...examples, match };
  ready(info.workspace ? await connect(ready) : info);
}
init().catch((e) => {
  $("model").textContent = "Connection failed";
  $("fatal").replaceChildren(e.message + " ", button("Retry", () => location.reload(), "reset"));
});
