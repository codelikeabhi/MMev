const paths = {
  processor: "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  info: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM12 11v5m0-9v.3",
  model: "m12 3 9 5v9l-9 5-9-5V8l9-5Zm0 19v-9m-9-5 9 5 9-5",
  folder: "M3 6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6ZM3 10h18",
  mixed: "m12 3 10 5-10 5L2 8l10-5Zm-10 9 10 5 10-5M2 16l10 5 10-5",
  table: "M3 4h18v16H3zM3 10h18M3 15h18M9 4v16",
  history: "M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v6l3 2",
  compare: "M3 6h16m-4-4 4 4-4 4m6 8H5l4-4m0 8-4-4",
  expand: "M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5",
  image:
    "M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2ZM3 17l5-5 4 4 3-3 6 6M16 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 1 1 3 0Z",
  video:
    "M4 5h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2Zm12 5 6-4v12l-6-4",
  audio: "M2 10v4m4-9v14m4-17v20m4-15v10m4-12v14m4-9v4",
  pdf: "M5 2h9l5 5v15H5ZM14 2v6h5M8 12h8M8 16h6",
  text: "M4 7V4h16v3M12 4v16m-4 0h8",
  upload: "M12 16V3m-5 5 5-5 5 5M3 15v5h18v-5",
  external: "M6 18 18 6M7 6h11v11",
  run: "M5 12h14m-6-6 6 6-6 6",
  plus: "M12 5v14M5 12h14",
  reset: "M4 4v6h6M4 10a8 8 0 1 1 1 7",
  close: "m5 5 14 14M5 19 19 5",
  next: "M3 7h13m-4-4 4 4-4 4M21 17H8m4-4-4 4 4 4",
  check: "m4 12 5 5L20 6",
  code: "m7 7-5 5 5 5m10-10 5 5-5 5M14 3l-4 18",
  shield: "M12 2 4 5v6q0 7 8 11 8-4 8-11V5ZM8 12l3 3 5-6",
  chevron: "m9 5 7 7-7 7",
  copy: "M8 8h12v13H8zM4 16V3h12",
};
export function icon(name) {
  const ns = "http://www.w3.org/2000/svg",
    s = document.createElementNS(ns, "svg"),
    p = document.createElementNS(ns, "path");
  for (const [k, v] of Object.entries({
    viewBox: "0 0 24 24",
    width: 18,
    height: 18,
    fill: "none",
    stroke: "currentColor",
    "stroke-width": 1.7,
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
    "aria-hidden": true,
    class: "icon",
  }))
    s.setAttribute(k, v);
  p.setAttribute("d", paths[name]);
  s.append(p);
  return s;
}
export function decorate(root = document) {
  for (const el of root.querySelectorAll("[data-icon]")) {
    el.prepend(icon(el.dataset.icon));
    el.removeAttribute("data-icon");
  }
}
