import { icon, decorate } from "./icons.js";
decorate();
const $ = (id) => document.getElementById(id);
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
    if (!$("studio").hidden) $("analyze").click();
    else $("form").requestSubmit();
  }
});
$("run").title = "Run with Ctrl or Command + Enter";
const percent = (x) => (x * 100).toFixed(1) + "%";
const examples = [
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
let current = 0,
  history = [],
  active,
  engine,
  busy = false;
function status(message = "", error = false) {
  $("notice").textContent = message;
  $("notice").className = error ? "error" : "";
}
function changed() {
  $("count").textContent = $("input").value.length.toLocaleString() + " chars";
  if (active) status("Input changed. Run again to update the results.");
}
function updateSize() {
  const mb = $("compare").checked ? 81 : [73, 70, 63][current];
  $("privacy").textContent =
    "Loads up to " + mb + " MB from localhost. Text stays on this device.";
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
  changed();
  status();
  render();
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
const taskNames = { trec: "TREC", ag_news: "AG News", dbpedia_14: "DBpedia" };
const accuracy = (p) => (p * 100).toFixed(2) + "%";
function profile() {
  const key = examples[current][2],
    task = engine.testProfiles?.[key],
    chosen = engine.tasks[key].layers;
  if (!task || chosen !== task.selected || task.correct.length !== 12)
    return node("p", "Test scores unavailable for this model.", "small");
  const scores = task.correct.map((count) => count / task.n);
  const selected = scores[chosen - 1],
    full = scores[11];
  const div = node("div", undefined, "profile");
  const name = node(
    "div",
    taskNames[key] + " / " + task.n.toLocaleString("en-US") + " test examples",
    "source",
  );
  const headline = node("h3");
  headline.append(
    node("strong", accuracy(selected)),
    node("span", "test accuracy at layer " + chosen),
  );
  const delta = (selected - full) * 100;
  div.append(
    name,
    headline,
    node(
      "p",
      "All 12 layers scored " +
        accuracy(full) +
        " (" +
        (delta > 0 ? "+" : "") +
        delta.toFixed(2) +
        " pp for the shorter model).",
    ),
  );
  const caption = node("div", undefined, "row caption");
  const value = node("span", undefined, "value");
  caption.append(node("span", "Test accuracy"), value);
  const graph = node("div", undefined, "graph");
  const min = Math.floor((Math.min(...scores) - 0.005) * 100) / 100;
  const max = Math.ceil((Math.max(...scores) + 0.005) * 100) / 100;
  const axis = node("div", undefined, "axis");
  axis.append(
    node("span", Math.round(max * 100) + "%"),
    node("span", Math.round(min * 100) + "%"),
  );
  graph.append(axis);
  function highlight(n) {
    value.textContent = "L" + n + " · " + accuracy(scores[n - 1]);
    for (const b of graph.querySelectorAll("button"))
      b.classList.toggle("highlight", b.dataset.index === String(n));
  }
  scores.forEach((v, i) => {
    const n = i + 1;
    const b = button("", () => highlight(n), n === chosen ? "chosen" : "");
    b.dataset.index = n;
    b.onmouseenter = b.onfocus = () => highlight(n);
    b.setAttribute(
      "aria-label",
      "Layer " +
        n +
        ", test accuracy " +
        accuracy(v) +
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
      "Each bar shows the same test set. The orange layer was chosen on separate validation data before testing.",
      "small",
    ),
  );
  const link = node("a", "Inspect the experiment", "link");
  link.href =
    "https://github.com/codelikeabhi/MMev/tree/main/results/v0.4.0#test-accuracy-by-layer";
  div.append(link);
  return div;
}

function render() {
  $("thresholdBox").hidden = !active;
  $("outputTitle").textContent = active ? "Decision" : "Test results";
  $("json").hidden = !active;
  $("history").hidden = !history.length;
  $("runs").replaceChildren();
  for (const r of history) {
    const b = button("", () => select(r.task, r), "recent");
    const [label, p] = ranked(Object.values(r.result.answers)[0])[0];
    b.append(node("span", r.text), node("b", label), node("span", percent(p)));
    $("runs").append(b);
  }
  $("percent").textContent = $("threshold").value + "%";
  if (!active) {
    $("out").replaceChildren(profile());
    return;
  }
  const { result, task } = active;
  const prev = history[history.indexOf(active) + 1];
  const meta = node("div", undefined, "summary");
  meta.append(
    node("span", result.tokens + " tokens · " + result.layers + " layers"),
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
    if (prev?.task === task) {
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
    compare: $("compare").checked,
  };
  if (!run.text.trim()) return status("Add text.", true);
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
    run.result = await engine.predict(
      examples[current][2],
      run.text,
      run.compare,
      status,
    );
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
$("form").oninput = changed;
$("threshold").oninput = render;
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
  $("swap").hidden = false;
  $("credits").hidden = false;

  $("model").textContent = "BGE Small / On device";
  $("engine").textContent =
    "English text · WebAssembly · Timing includes local model loading.";
  $("more").replaceChildren(icon("external"), "Use your own model");
  $("more").href = "https://github.com/codelikeabhi/MMev#bring-your-own-model";
  $("limit").textContent = "Up to 254 wordpieces";
  engine = await import("./browser.js");
  $("depth").hidden = false;
  examples.forEach(([label], i) =>
    $("tasks").append(button(label, () => select(i))),
  );
  select(0);
  $("run").disabled = false;
  $("run").append(icon("run"));
  const studio = await import("./studio.js");
  studio.setup((value) => {
    select(0);
    if (value !== undefined) {
      $("input").value = value;
      changed();
    }
  });
}
init().catch((err) => {
  status("Could not start. " + err.message, true);
  $("model").textContent = "Unavailable";
});
