import { icon, decorate } from "./icons.js";
decorate();
const $ = (id) => document.getElementById(id);
const browser = document.documentElement.dataset.mode === "browser";
const node = (tag, text, cls) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
const button = (label, action, cls, glyph) => {
  const b = node("button", label, cls);
  if (glyph) b.prepend(icon(glyph));
  b.type = "button";
  b.onclick = action;
  return b;
};
document.addEventListener("keydown", (event) => {
  if (
    event.key === "Enter" &&
    (event.metaKey || event.ctrlKey) &&
    !$("run").disabled &&
    !$("dialog").open
  ) {
    event.preventDefault();
    if (browser && !$("studio").hidden) $("analyze").click();
    else $("form").requestSubmit();
  }
});
$("run").title = "Run with Ctrl or Command + Enter";
const percent = (x) => (x * 100).toFixed(1) + "%";
const examples = browser
  ? [
      [
        "News topic",
        "The central bank held interest rates steady after inflation eased. Shares rose as investors welcomed the policy decision.",
        "ag_news",
      ],
      [
        "Question type",
        "In what city did the first modern Olympic Games take place?",
        "trec",
      ],
      [
        "Entity type",
        "The peregrine falcon is a fast bird of prey found on every continent except Antarctica.",
        "dbpedia_14",
      ],
    ]
  : [
      [
        "Support ticket",
        "I was charged twice for my annual plan and still cannot sign in. Please refund the duplicate charge today.",
        [
          [
            "choice",
            "Which team should handle this first?",
            ["Billing", "Technical support", "Sales"],
          ],
          ["noul", "Is the customer asking for a refund?"],
          [
            "score",
            "How urgent is the request?",
            ["Routine", "Time sensitive", "Urgent"],
          ],
        ],
      ],
      [
        "Document review",
        "Review the attached document. If a detail is missing, mark it unknown.",
        [
          [
            "choice",
            "What kind of document is this?",
            ["Invoice", "Receipt", "Contract", "Unknown"],
          ],
          [
            "choice",
            "Is a payment due date specified?",
            ["Yes", "No", "Unknown"],
          ],
        ],
      ],
      [
        "Media check",
        "Describe the evidence in the attached media.",
        [
          [
            "choice",
            "What is the main setting?",
            ["Indoors", "Outdoors", "Unclear"],
          ],
          ["noul", "Is there evidence of a person speaking?"],
        ],
      ],
    ];
const variants = [
  [
    "The defending champions scored twice in stoppage time to win the national cup final.",
    "Astronomers used a new telescope to measure the atmosphere of a planet beyond our solar system.",
  ],
  [
    "How many kilometers are in a marathon?",
    "Who wrote the novel Middlemarch?",
  ],
  [
    "The Great Gatsby is a novel by F. Scott Fitzgerald, first published in 1925.",
    "Amsterdam is a city in the Netherlands, known for its network of canals.",
  ],
];
let exampleIndex = 0;
$("swap").onclick = () => {
  exampleIndex = (exampleIndex + 1) % 3;
  $("input").value = exampleIndex
    ? variants[current][exampleIndex - 1]
    : examples[current][1];
  changed();
};
const formats = {
  heic: ["image", "image/heic"],
  heif: ["image", "image/heif"],
  bmp: ["image", "image/bmp"],
  gif: ["image", "image/gif"],
  tif: ["image", "image/tiff"],
  tiff: ["image", "image/tiff"],
  aac: ["audio", "audio/aac"],
  aiff: ["audio", "audio/aiff"],
  aif: ["audio", "audio/aiff"],
  opus: ["audio", "audio/opus"],
  weba: ["audio", "audio/webm"],
  l16: ["audio", "audio/l16"],
  alaw: ["audio", "audio/alaw"],
  mulaw: ["audio", "audio/mulaw"],
  ulaw: ["audio", "audio/mulaw"],
  avi: ["video", "video/avi"],
  wmv: ["video", "video/wmv"],
  flv: ["video", "video/x-flv"],
  mpg: ["video", "video/mpeg"],
  mpeg: ["video", "video/mpeg"],
  "3gp": ["video", "video/3gpp"],
  "3gpp": ["video", "video/3gpp"],
  ...Object.fromEntries(
    ["txt", "json", "jsonl", "csv", "md"].map((k) => [
      k,
      ["text", "text/plain"],
    ]),
  ),
  png: ["image", "image/png"],
  jpg: ["image", "image/jpeg"],
  jpeg: ["image", "image/jpeg"],
  webp: ["image", "image/webp"],
  pdf: ["document", "application/pdf"],
  wav: ["audio", "audio/wav"],
  mp3: ["audio", "audio/mpeg"],
  flac: ["audio", "audio/flac"],
  ogg: ["audio", "audio/ogg"],
  m4a: ["audio", "audio/mp4"],
  mp4: ["video", "video/mp4"],
  mov: ["video", "video/quicktime"],
  webm: ["video", "video/webm"],
};
let current = 0,
  files = [],
  urls = [],
  history = [],
  active,
  engine,
  busy = false;
const blank = $("out").firstElementChild.cloneNode(true);
function status(message = "", error = false) {
  $("notice").textContent = message;
  $("notice").className = error ? "error" : "";
}
function changed() {
  $("count").textContent = $("input").value.length.toLocaleString() + " chars";
  if (active) status("Input changed. Run again to update the results.");
}
function question([type = "noul", prompt = "", options = []] = []) {
  const div = node("div", undefined, "question");
  const row = node("div", undefined, "row");
  const select = node("select");
  select.setAttribute("aria-label", "Question type");
  for (const [value, label] of [
    ["noul", "Yes / No"],
    ["choice", "Choice"],
    ["score", "Score"],
  ])
    select.add(new Option(label, value));
  select.value = type;
  const input = node("input");
  input.value = prompt;
  input.required = true;
  input.placeholder = "Ask a question…";
  input.setAttribute("aria-label", "Question");
  input.maxLength = 4096;
  const opts = node("textarea");
  opts.value = options.join("\n");
  opts.rows = 3;
  opts.placeholder = "One option per line";
  opts.setAttribute("aria-label", "Options, one per line");
  select.onchange = () => {
    opts.hidden = select.value === "noul";
    opts.required = !opts.hidden;
    opts.placeholder =
      select.value === "score"
        ? "Levels from low to high, one per line"
        : "One option per line";
  };
  select.onchange();
  row.append(
    select,
    button(
      "Remove",
      () => {
        div.remove();
        changed();
      },
      "link",
      "close",
    ),
  );
  div.append(row, input, opts);
  $("questions").append(div);
}
function readQuestions() {
  return [...$("questions").children].map((div) => [
    div.querySelector("select").value,
    div.querySelector("input").value.trim(),
    div
      .querySelector("textarea")
      .value.split("\n")
      .map((s) => s.trim())
      .filter(Boolean),
  ]);
}
function renderFiles() {
  urls.forEach((u) => URL.revokeObjectURL(u));
  urls = [];
  $("attachments").replaceChildren();
  files.forEach((file, i) => {
    const el = node("div", undefined, "file");
    const [kind] = formats[file.name.split(".").pop().toLowerCase()];
    if (kind === "image" || kind === "audio") {
      const preview = node(kind === "image" ? "img" : "audio");
      preview.src = URL.createObjectURL(file);
      urls.push(preview.src);
      preview.controls = true;
      preview.alt = file.name;
      preview.onerror = () => preview.replaceWith(icon(kind));
      el.append(preview);
    } else el.append(icon(kind === "document" ? "pdf" : kind));
    el.append(
      node("span", file.name),
      button(
        "Remove",
        () => {
          files.splice(i, 1);
          renderFiles();
          changed();
        },
        "link",
        "close",
      ),
    );
    $("attachments").append(el);
  });
}
function addFiles(list) {
  if (busy) return;
  const all = [...files, ...list];
  if (
    all.some(
      (f) =>
        !Object.hasOwn(formats, f.name.split(".").pop().toLowerCase()) ||
        !f.size,
    )
  )
    return status("Use supported, nonempty media files.", true);
  if (all.length > 31 || all.reduce((s, f) => s + f.size, 0) > 16 * 1024 * 1024)
    return status("Use up to 31 attachments totalling at most 16 MiB.", true);
  files = all;
  renderFiles();
  status();
  changed();
}
function updateSize() {
  const mb = $("compare").checked ? 81 : [73, 70, 63][current];
  $("privacy").textContent =
    "First run ≤ " + mb + " MB. Text stays on this device.";
}
$("compare").onchange = updateSize;
function select(index, run) {
  if (busy) return;
  current = index;
  exampleIndex = 0;
  active = run;
  const [, text, task] = examples[index];
  $("input").value = run?.text ?? text;
  [...$("tasks").children].forEach((b, i) =>
    b.setAttribute("aria-pressed", i === index),
  );
  if (browser) {
    const info = engine.tasks[task];
    $("prompt").textContent = info.question;
    $("depthValue").textContent = info.layers + " / 12 layers";
    $("depthNote").textContent =
      12 - info.layers + " blocks skipped for this task.";
    document
      .querySelector(".blocks")
      .replaceChildren(
        ...Array.from({ length: 12 }, (_, i) =>
          node("i", undefined, i >= info.layers ? "skip" : ""),
        ),
      );
    $("compare").checked = run?.compare ?? false;
    updateSize();
  } else {
    $("questions").replaceChildren();
    (run?.questions ?? task).forEach(question);
    files = run ? [...run.files] : [];
    renderFiles();
  }
  changed();
  status();
  render();
}
function attachment(file) {
  const [type, mime_type] = formats[file.name.split(".").pop().toLowerCase()];
  if (type === "text")
    return file.text().then((text) => ({ type: "text", text }));
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("Could not read attachment"));
    reader.onload = () =>
      resolve({ type, mime_type, data: reader.result.split(",")[1] });
    reader.readAsDataURL(file);
  });
}
async function local(run) {
  if (!run.questions.length) throw new Error("Add at least one question.");
  const questions = {};
  run.questions.forEach(([type, instructions, labels], i) => {
    if (!instructions) throw new Error("Write each question before running.");
    const q = { type, instructions };
    if (type !== "noul") {
      if (
        labels.length < 2 ||
        labels.length > 26 ||
        new Set(labels).size !== labels.length
      )
        throw new Error("Enter 2–26 distinct options, one per line.");
      q.criteria =
        type === "choice"
          ? Object.fromEntries(labels.map((x) => [x, null]))
          : labels;
    }
    questions["q" + i] = q;
  });
  const parts = await Promise.all(run.files.map(attachment));
  if (run.text.trim()) parts.unshift({ type: "text", text: run.text });
  const response = await fetch("./v1/decisions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ input: parts, questions }),
  });
  const result = await response.json();
  if (!response.ok)
    throw new Error(
      typeof result.detail === "string"
        ? result.detail
        : "Invalid input. Check questions, options and attachment types.",
    );
  return result;
}
function options(answer) {
  if (answer.type === "noul") return { Yes: answer.noul, No: 1 - answer.noul };
  if (answer.type === "score")
    return Object.fromEntries(
      Object.entries(answer.probabilities).map(([key, p]) => [
        answer.legend[key],
        p,
      ]),
    );
  return answer.probabilities;
}
function ranked(answer) {
  return Object.entries(options(answer)).sort((a, b) => b[1] - a[1]);
}
const validation = {
  trec: {
    name: "TREC",
    scores: [
      0.785, 0.797, 0.835, 0.85, 0.867, 0.863, 0.861, 0.87, 0.886, 0.877, 0.854,
      0.851,
    ],
    test: 0.952,
    full: 0.916,
    n: 500,
  },
  ag_news: {
    name: "AG News",
    scores: [
      0.881, 0.868, 0.871, 0.886, 0.879, 0.88, 0.878, 0.884, 0.883, 0.895,
      0.889, 0.889,
    ],
    test: 0.8927631578947368,
    full: 0.8932894736842105,
    n: 7600,
  },
  dbpedia_14: {
    name: "DBpedia",
    scores: [
      0.922, 0.931, 0.941, 0.948, 0.952, 0.953, 0.963, 0.964, 0.968, 0.966,
      0.954, 0.945,
    ],
    test: 0.9648,
    full: 0.9523571428571429,
    n: 70000,
  },
};
function profile() {
  const key = examples[current][2],
    task = validation[key],
    chosen = engine.tasks[key].layers;
  const div = node("div", undefined, "profile");
  const name = node(
    "div",
    task.name + " / " + task.n.toLocaleString("en-US") + " test examples",
    "source",
  );
  const headline = node("h3");
  headline.append(
    node("strong", (task.test * 100).toFixed(2) + "%"),
    node("span", "test accuracy at layer " + chosen),
  );
  const delta = (task.test - task.full) * 100;
  div.append(
    name,
    headline,
    node(
      "p",
      "All 12 layers scored " +
        (task.full * 100).toFixed(2) +
        "% (" +
        (delta > 0 ? "+" : "") +
        delta.toFixed(2) +
        " pp for the shorter model).",
    ),
  );
  const caption = node("div", undefined, "row caption");
  const value = node("span", undefined, "value");
  caption.append(node("span", "Validation accuracy"), value);
  const graph = node("div", undefined, "graph");
  const min = Math.floor((Math.min(...task.scores) - 0.005) * 100) / 100;
  const max = Math.ceil((Math.max(...task.scores) + 0.005) * 100) / 100;
  const axis = node("div", undefined, "axis");
  axis.append(
    node("span", Math.round(max * 100) + "%"),
    node("span", Math.round(min * 100) + "%"),
  );
  graph.append(axis);
  function highlight(n) {
    value.textContent = "L" + n + " · " + percent(task.scores[n - 1]);
    for (const b of graph.querySelectorAll("button"))
      b.classList.toggle("highlight", b.dataset.index === String(n));
  }
  task.scores.forEach((v, i) => {
    const n = i + 1;
    const b = button("", () => highlight(n), n === chosen ? "chosen" : "");
    b.dataset.index = n;
    b.onmouseenter = b.onfocus = () => highlight(n);
    b.setAttribute(
      "aria-label",
      "Layer " +
        n +
        ", validation accuracy " +
        percent(v) +
        (n === chosen ? ", selected" : ""),
    );
    const bar = node("i");
    bar.style.height = (100 * (v - min)) / (max - min) + "%";
    b.append(bar, node("span", String(n)));
    graph.append(b);
  });
  graph.onmouseleave = () => highlight(chosen);
  highlight(chosen);
  div.append(
    caption,
    graph,
    node(
      "p",
      "We choose the earliest layer within 0.5 percentage points of the best validation score. The test set stays separate.",
      "small",
    ),
  );
  const link = node("a", "Inspect the experiment", "link");
  link.href = "https://github.com/codelikeabhi/MMev/tree/main/results/v0.4.0";
  div.append(link);
  return div;
}

function render() {
  $("thresholdBox").hidden = !active;
  $("outputTitle").textContent = active
    ? "Decision"
    : browser
      ? "Layer selection"
      : "Question types";
  $("json").hidden = !active;
  $("history").hidden = !history.length;
  $("runs").replaceChildren();
  for (const r of history) {
    const b = button("", () => select(r.task, r), "recent");
    const [label, p] = ranked(Object.values(r.result.answers)[0])[0];
    b.append(
      node("span", r.text || r.files[0]?.name),
      node("b", label),
      node("span", percent(p)),
    );
    $("runs").append(b);
  }
  $("percent").textContent = $("threshold").value + "%";
  if (!active) {
    $("out").replaceChildren(browser ? profile() : blank.cloneNode(true));
    return;
  }
  const { result, task, questions } = active;
  const prev = history[history.indexOf(active) + 1];
  const meta = node("div", undefined, "summary");
  meta.append(
    node(
      "span",
      browser
        ? result.tokens + " tokens · " + result.layers + " layers"
        : (result.usage?.total_input_tokens ?? "—") + " input tokens",
    ),
    node("span", Math.round(active.ms) + " ms", "latency"),
  );
  $("out").replaceChildren(meta);
  for (const [id, a] of Object.entries(result.answers)) {
    const section = node("div", undefined, "decision");
    const rankedOptions = ranked(a),
      [winner, top] = rankedOptions[0];
    const review = top * 100 < Number($("threshold").value);
    const row = node("div", undefined, "row");
    row.append(
      node("h3", winner),
      node(
        "span",
        review ? "REVIEW" : "ACCEPT",
        review ? "badge review" : "badge",
      ),
    );
    if (!browser)
      section.append(node("p", questions[Number(id.slice(1))][1], "small"));
    section.append(row);
    if (a.type === "score")
      section.append(
        node(
          "p",
          "Expected level " +
            a.score.toFixed(2) +
            " on a 0–" +
            (rankedOptions.length - 1) +
            " scale",
          "small",
        ),
      );
    for (const [label, p] of rankedOptions) {
      const line = node("div", undefined, "option"),
        title = node("div", undefined, "row");
      title.append(node("span", label), node("span", percent(p), "value"));
      const bar = node("div", undefined, "bar"),
        fill = node("i", undefined, label === winner ? "best" : "");
      fill.style.width = p * 100 + "%";
      bar.append(fill);
      line.append(title, bar);
      section.append(line);
    }
    if (result.full) {
      const [choice, conf] = ranked(result.full)[0];
      const pair = node("div", undefined, "pair");
      for (const [title, label, p] of [
        [result.layers + " layers", winner, top],
        ["12 layers", choice, conf],
      ]) {
        const panel = node("div");
        panel.append(
          node("small", title),
          node("strong", label),
          node("span", percent(p)),
        );
        pair.append(panel);
      }
      section.append(
        pair,
        node(
          "div",
          choice === winner
            ? "Same decision at both depths."
            : "Decision changed at full depth.",
          "comparison",
        ),
      );
    }
    if (
      prev?.task === task &&
      JSON.stringify(questions) === JSON.stringify(prev.questions)
    ) {
      const prior = prev.result.answers[id];
      const change = (top - options(prior)[winner]) * 100;
      section.append(
        node(
          "div",
          "Previous · " +
            ranked(prior)[0][0] +
            " to " +
            winner +
            "  (" +
            (change > 0 ? "+" : "") +
            change.toFixed(1) +
            " pp for " +
            winner +
            ")",
          "delta",
        ),
      );
    }
    $("out").append(section);
  }
}
$("form").onsubmit = async (event) => {
  event.preventDefault();
  if (busy) return;
  const run = {
    task: current,
    text: $("input").value,
    questions: browser ? [] : readQuestions(),
    files: [...files],
    compare: $("compare").checked,
  };
  if (!run.text.trim() && !run.files.length)
    return status("Add text or attach a file.", true);
  busy = true;
  for (const el of document.querySelectorAll(
    "form button,form input,form select,form textarea,#tasks button,#clear",
  ))
    el.disabled = true;
  $("run").textContent = "Running…";
  $("form").setAttribute("aria-busy", "true");
  status("Preparing the decision…");
  try {
    const t = performance.now();
    run.result = browser
      ? await engine.predict(
          examples[current][2],
          run.text,
          run.compare,
          status,
        )
      : await local(run);
    run.ms = performance.now() - t;
    history.unshift(run);
    history.length = Math.min(history.length, 5);
    active = run;
    render();
    status(
      run.result.truncated
        ? "Used the first 254 wordpieces. The rest was truncated."
        : "",
    );
    if (matchMedia("(max-width:810px)").matches)
      $("out").scrollIntoView({ block: "nearest" });
  } catch (err) {
    status(err.message, true);
  } finally {
    busy = false;
    for (const el of document.querySelectorAll(
      "form button,form input,form select,form textarea,#tasks button,#clear",
    ))
      el.disabled = false;
    $("run").textContent = "Run decision";
    $("run").append(icon("run"));
    $("form").removeAttribute("aria-busy");
  }
};
$("files").onchange = (e) => {
  addFiles(e.target.files);
  e.target.value = "";
};
$("drop").ondragover = (e) => e.preventDefault();
$("drop").ondrop = (e) => {
  e.preventDefault();
  addFiles(e.dataTransfer.files);
};
$("form").oninput = changed;
$("threshold").oninput = render;
$("add").onclick = () => {
  question();
  changed();
};
$("reset").onclick = () => select(current);
$("clear").onclick = () => {
  history = [];
  select(current);
};
$("json").onclick = () => {
  $("record").textContent = JSON.stringify(active.result, null, 2);
  $("copy").replaceChildren(icon("copy"), "Copy JSON");
  $("dialog").showModal();
};
$("close").onclick = () => $("dialog").close();
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("record").textContent);
    $("copy").replaceChildren(icon("check"), "Copied");
  } catch {
    $("copy").textContent = "Select and copy the text above";
  }
};
async function init() {
  if (browser) {
    $("swap").hidden = false;
    $("credits").hidden = false;

    $("model").textContent = "BGE Small / On device";
    $("engine").textContent =
      "English text · WebAssembly · Timing includes downloads and startup.";
    $("more").replaceChildren(icon("external"), "Run your own model locally");
    $("limit").textContent = "Up to 254 wordpieces";
    engine = await import("./browser.js");
    $("depth").hidden = false;
  } else {
    const response = await fetch("./v1/models");
    if (!response.ok) throw new Error("Model discovery failed");
    const {
      data: [model],
    } = await response.json();
    $("model").textContent = model.id + " / Local";
    $("engine").textContent = [
      model.backend,
      model.device,
      ...(model.modalities || []),
    ]
      .filter(Boolean)
      .join(" · ");
    $("custom").hidden = false;
    $("media").hidden = !(model.modalities || []).some((t) => t !== "text");
  }
  examples.forEach(([label], i) =>
    $("tasks").append(button(label, () => select(i))),
  );
  select(0);
  $("run").disabled = false;
  $("run").append(icon("run"));
  if (browser) {
    const studio = await import("./studio.js");
    studio.setup((value) => {
      select(0);
      if (value !== undefined) {
        $("input").value = value;
        changed();
      }
    });
  } else
    $("files").accept = Object.keys(formats)
      .map((x) => "." + x)
      .join(",");
}
init().catch((err) => {
  status("Could not start. " + err.message, true);
  $("model").textContent = "Unavailable";
});
