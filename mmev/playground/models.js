import { icon } from "./icons.js?v=3";

const $ = (id) => document.getElementById(id);
const dialog = $("library");
let state, selected, loading = false, update;

async function request(body) {
  const r = await fetch("./v1/workspace", {
    cache: "no-store",
    method: body ? "POST" : "GET",
    headers: { "X-MMev-Workspace": "local", "Content-Type": "application/json" },
    body: body && JSON.stringify(body),
  });
  const data = await r.json();
  if (!r.ok)
    throw new Error(typeof data.detail === "string" ? data.detail : "Check the model name, folder and settings.");
  return data;
}

export const generation = () => state?.generation;
export const suggested = () => state?.profiles.find((p) => p.name === state.preferred);
export const activeName = () => state?.active;

// Older servers expose only the device of the running model.
export function devices(info) {
  if (info.devices) return info.devices;
  const key = info.data[0]?.device?.split(":")[0];
  const runtime = { cuda: "CUDA", mps: "Metal", xpu: "XPU" }[key];
  return runtime ? { [key]: runtime, cpu: "CPU" } : { cpu: "CPU" };
}

export async function connect(onChange) {
  update = onChange;
  state = await request();
  return state;
}

function fields() {
  const builtIn = selected === state.profiles[0];
  const audio = $("profileType").value === "audio";
  $("nameLabel").hidden = $("pathLabel").hidden = builtIn;
  $("typeLabel").hidden = builtIn;
  $("profileName").readOnly = !!selected;
  $("folder").required = !builtIn && !audio;
  $("folderLabel").textContent = audio ? "Encoder Folder (Optional)" : "Model Folder";
  $("headLabel").hidden = !audio;
  $("audioHead").required = audio;
  $("backendLabel").hidden = $("balanceLabel").hidden = $("balanceHelp").hidden = audio;
  const offline = state.offline;
  $("pathHelp").textContent = builtIn
    ? offline ? "Offline mode uses the cached Gemma checkpoint." : "Gemma 4 E2B IT supports all five input types. First download is about 10.3 GB."
    : audio ? "Use a trained MMev .safetensors file. " + (offline ? "Use cached or local encoder weights." : "Leaving the folder empty may download the encoder.")
    : "Paste a local folder containing config.json, tokenizer files and safetensors weights. Support for media depends on the checkpoint.";
}

function select(profile) {
  selected = profile;
  const list = $("modelList");
  const picker = $("profilePicker");
  list.replaceChildren();
  picker.replaceChildren();
  for (const p of [...state.profiles, null]) {
    if (p || !selected) {
      const label = p ? p.name + (p.name === state.active ? " · Active" : "") : "New Model";
      picker.add(new Option(label, p?.name || "", false, p === selected));
    }
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-pressed", p === selected);
    const name = document.createElement("span");
    name.textContent = p?.name || "Add Local Model";
    button.append(icon(p ? (p.audio_head ? "audio" : "model") : "plus"), name);
    if (p && p.name === state.active) {
      const tag = document.createElement("small");
      tag.textContent = "Active";
      button.append(tag);
    }
    button.onclick = () => {
      select(p);
      list.querySelector('[aria-pressed="true"]').focus({ preventScroll: true });
    };
    list.append(button);
  }
  $("profileType").value = profile?.audio_head ? "audio" : "local";
  $("profileName").value = profile?.name || "";
  $("folder").value = profile?.path || "";
  $("audioHead").value = profile?.audio_head || "";
  const device = $("device");
  device.replaceChildren(new Option("Automatic", "auto"));
  for (const [value, runtime] of Object.entries(devices(state)))
    device.add(new Option(value === "cpu" ? "CPU" : "GPU · " + runtime, value));
  device.value = profile?.device || "auto";
  const unavailable = !device.value;
  if (unavailable) device.value = "auto";
  $("backend").value = profile?.backend || "auto";
  $("balance").checked = !!profile?.balance_choices;
  const active = profile && profile.name === state.active;
  $("unload").hidden = !active;
  $("forget").hidden = !profile || active || profile === state.profiles[0];
  $("apply").textContent = active ? "Apply Changes" : profile ? "Load Model" : "Save and Load";
  $("modelError").textContent = unavailable
    ? "The saved device is unavailable. Automatic is selected for this load."
    : "";
  fields();
}

$("profilePicker").onchange = (e) => select(state.profiles.find(p => p.name === e.target.value));
$("newProfile").onclick = () => {
  select(null);
  $("profileName").focus();
};

export async function openLibrary(add = false) {
  const fresh = await request();
  if (state.generation !== fresh.generation) {
    state = fresh;
    update(state);
  }
  select(add ? null : state.profiles.find((p) => p.name === state.active) || suggested());
  dialog.showModal();
  if (add) $("profileName").focus();
}

export async function change(action, profile) {
  try {
    const version = state.generation;
    state = await request({ action, profile, generation: version });
    if (version !== state.generation) update(state);
  } catch (error) {
    const fresh = await request();
    if (fresh.generation !== state.generation) {
      state = fresh;
      update(state);
    }
    throw error;
  }
}

async function apply(action, profile) {
  if (loading) return;
  loading = true;
  dialog.querySelector(".libraryBody").inert = true;
  dialog.querySelector(".modelActions").inert = true;
  $("dismiss").disabled = true;
  $("modelError").className = "pending";
  $("modelError").textContent = action === "load" ? "Loading on this device…" : "Updating models…";
  try {
    await change(action, profile);
    if (action === "forget") select(suggested());
    else dialog.close();
  } catch (error) {
    $("modelError").className = "error";
    $("modelError").textContent = error.message + (state.active ? " Active model · " + state.active : "");
  } finally {
    loading = false;
    dialog.querySelector(".libraryBody").inert = false;
    dialog.querySelector(".modelActions").inert = false;
    $("dismiss").disabled = false;
  }
}
dialog.oncancel = (e) => { if (loading) e.preventDefault(); };
$("dismiss").onclick = () => dialog.close();
$("profileType").onchange = fields;
$("forget").onclick = () => {
  if (window.confirm("Remove “" + selected.name + "” from the list? Model files will stay on disk."))
    apply("forget", selected);
};
$("unload").onclick = () => apply("unload");
$("profile").onsubmit = (e) => {
  e.preventDefault();
  const name = $("profileName").value.trim();
  if (!selected && state.profiles.some((p) => p.name === name)) {
    $("modelError").className = "error";
    $("modelError").textContent = "That name is already saved. Choose another name.";
    return;
  }
  const audio = $("profileType").value === "audio";
  apply("load", {
    name,
    path: $("folder").value.trim().replace(/^"(.+)"$/, "$1"),
    audio_head: audio ? $("audioHead").value.trim().replace(/^"(.+)"$/, "$1") : "",
    backend: audio ? "auto" : $("backend").value,
    device: $("device").value,
    balance_choices: !audio && $("balance").checked,
  });
};
