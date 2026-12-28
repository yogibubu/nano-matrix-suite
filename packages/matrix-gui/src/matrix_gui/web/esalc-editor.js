"use strict";

const byId = id => document.getElementById(id);
const value = id => byId(id).value;
const boot = fetch("/api/bootstrap").then(response => {
  if (!response.ok) throw new Error("Unable to open the local session.");
  return response.json();
});
let engine = "mrcc";
let downloadUrl;
let outputFile;

const fileNames = new Map();
for (const input of document.querySelectorAll('input[type="file"]')) {
  const picker = document.createElement("span");
  picker.className = "esalc-file-picker";
  const button = document.createElement("span");
  const filename = document.createElement("span");
  button.className = "esalc-file-button";
  button.textContent = "Choose file";
  filename.className = "esalc-file-name";
  for (const element of [button, filename]) element.setAttribute("aria-hidden", "true");
  input.before(picker);
  picker.append(input, button, filename);
  fileNames.set(input.id, filename);

  const updateName = () => { filename.textContent = input.files[0]?.name || "No file selected"; };
  input.addEventListener("change", updateName);
  updateName();
}

function status(id, message, error = false) {
  const box = byId(id);
  box.textContent = message;
  box.dataset.error = error;
}
async function request(path, data) {
  const session = await boot;
  const response = await fetch(path, {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Matrix-Session": session.session_token},
    body: JSON.stringify(data),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}
boot.then(session => {
  engine = !session.mrcc_only && new URLSearchParams(location.search).get("engine") === "link" ? "link" : "mrcc";
  const name = engine.toUpperCase();
  byId("page-title").textContent = session.mrcc_only ? "MRCC" : name + " · ESALC coordinates";
  document.title = byId("page-title").textContent;
  byId("engine-nav").hidden = Boolean(session.mrcc_only);
  byId("nav-" + engine).setAttribute("aria-current", "page");
  byId("app-nav").hidden = !session.mrcc_only;
  byId("geometry-preparation").hidden = !session.mrcc_only;
  byId("output-section").hidden = !session.mrcc_only;
  byId("mrcc-settings").hidden = engine !== "mrcc";
  byId("link-settings").hidden = engine !== "link";
  updateJob();
}).catch(error => status("status", error.message, true));

function updateJob() {
  const job = value("job");
  byId("symmetry-row").hidden = !["minimum", "ts", "esalc_freq"].includes(job);
  byId("hessian-row").hidden = job !== "minimum";
  byId("hessian-file-row").hidden = job !== "ts";
  byId("coordinate-section").hidden = engine === "mrcc" && !["minimum", "ts", "esalc_freq"].includes(job);
}
byId("job").addEventListener("change", updateJob);
byId("action").addEventListener("change", () => {
  const action = value("action");
  byId("target-row").hidden = !["fix", "scan"].includes(action);
  byId("scan-row").hidden = action !== "scan";
});
for (const [file, field] of [["xyz-file", "xyz"], ["coordinate-file", "coordinates"]]) {
  byId(file).addEventListener("change", async event => {
    const source = event.target.files[0];
    if (!source) return;
    try {
      byId(field).value = await source.text();
      byId(field).dispatchEvent(new Event("input", {bubbles: true}));
    } catch (error) {
      status("status", error.message, true);
    }
  });
}

function updateCoordinateFile(lines) {
  const original = value("coordinates").trim().split(/\r?\n/).filter(Boolean);
  if (!original.length) original.push("coordinates version 1");
  if (original[0].trim() !== "coordinates version 1") {
    throw new Error("The first line must be coordinates version 1.");
  }
  if (original.at(-1).trim().toLowerCase() === "end") original.pop();
  byId("coordinates").value = [...original, ...lines, "end", ""].join("\n");
  byId("coordinates").dispatchEvent(new Event("input"));
}
function builder(button, callback) {
  byId(button).addEventListener("click", () => {
    try {
      callback();
      status("status", "Coordinate file updated.");
    } catch (error) {
      status("status", error.message, true);
    }
  });
}
function coordinateName(id) {
  const name = value(id).trim().toLowerCase();
  if (!/^[a-z_][a-z0-9_]*$/.test(name)) throw new Error("Enter a valid name.");
  return name;
}
builder("add-coordinate", () => {
  const name = coordinateName("coordinate-name");
  const expr = value("expression").trim();
  const action = value("action");
  const lines = expr ? [`let ${name} = ${expr}`] : [];
  const measured = `${value("target")} ${value("unit")}`;
  if (action === "let" && !expr) throw new Error("Enter an expression.");
  if (action !== "let") {
    if (action === "freeze") lines.push(`freeze ${name}`);
    else {
      if (!value("target") || (action === "scan" && !value("scan-end"))) {
        throw new Error("Enter numeric values for the scan or constraint.");
      }
      if (action === "fix") lines.push(`fix ${name} = ${measured}`);
      else lines.push(`scan ${name} from ${measured} to ${value("scan-end")} ${value("unit")} points ${value("scan-count")} relaxed`);
    }
  }
  updateCoordinateFile(lines);
});

function ringAtoms() {
  const raw = value("ring-atoms").trim();
  if (!/^[1-9]\d*(?:\s*[, ]\s*[1-9]\d*){3,5}$/.test(raw)) return [];
  const atoms = raw.split(/[\s,]+/).map(Number);
  return new Set(atoms).size === atoms.length ? atoms : [];
}
function refreshRingChoices() {
  const atoms = ringAtoms();
  const symbols = value("xyz").trimStart().split(/\r?\n/).slice(2).filter(line => line.trim())
    .map(line => line.trim().split(/\s+/, 1)[0]);
  const atomLabel = index => `${symbols[atoms[index]-1] || "#"}${atoms[index]}`;
  const size = atoms.length;
  const choices = [["planar", "Planar"]];
  if (size === 4) choices.push(["pucker_up", "Pucker +"], ["pucker_down", "Pucker −"]);
  if (size >= 5) {
    for (let i = 0; i < size; i += 1) {
      const current = atomLabel(i);
      const next = atomLabel((i+1)%size);
      const opposite = atomLabel((i+3)%size);
      for (const [side, sign] of [["up", "+"], ["down", "−"]]) {
        choices.push([`envelope${i+1}_${side}`, `Envelope ${current} ${sign}`]);
        if (size === 5) choices.push([`twist${i+1}_${side}`, `Twist ${current} ${sign} / ${next}`]);
        if (size === 6) {
          choices.push([`chair${i+1}_${side}`, `Chair ${current} ${sign}`]);
          choices.push([`boat${i+1}_${side}`, `Boat ${current}/${opposite} ${sign}`]);
          choices.push([`twist_boat${i+1}_${side}`, `Twist-boat ${current}/${opposite} ${sign}`]);
        }
      }
    }
  }
  byId("ring-description").textContent = size
    ? atoms.map((_, index) => `${index+1} → ${atomLabel(index)}`).join(" · ")
    : "Enter 4, 5 or 6 distinct atom indices from the XYZ file.";
  for (const id of ["ring-start", "ring-via", "ring-end"]) {
    const select = byId(id);
    const previous = select.value;
    select.replaceChildren(new Option(id === "ring-via" ? "No intermediate" : "Select", ""));
    if (size) select.append(...choices.map(([key, label]) => new Option(label, key)));
    select.value = Array.from(select.options).some(option => option.value === previous) ? previous : "";
  }
}
byId("ring-atoms").addEventListener("input", refreshRingChoices);
byId("xyz").addEventListener("input", refreshRingChoices);
refreshRingChoices();

function ringDeclaration() {
  const name = coordinateName("ring-name");
  const atoms = ringAtoms();
  if (!atoms.length) throw new Error("The ring must contain 4, 5 or 6 distinct atom indices.");
  const match = value("coordinates").split(/\r?\n/)
    .find(line => line.trim().toLowerCase().startsWith(`ring ${name} `));
  if (match) {
    const declared = match.split("=")[1]?.split("#")[0].replace(/[\s()]/g, "");
    if (declared !== atoms.join(",")) throw new Error("That ring name is already assigned to a different list of atoms.");
  }
  return {name, lines: match ? [] : [`ring ${name} = (${atoms.join(",")})`]};
}
builder("add-ring", () => updateCoordinateFile(ringDeclaration().lines));
builder("add-ring-scan", () => {
  const {name, lines} = ringDeclaration();
  const start = value("ring-start");
  const end = value("ring-end");
  const via = value("ring-via");
  const points = Number(value("ring-count"));
  if (!start || !end) throw new Error("Select a start and end conformation.");
  if (!Number.isInteger(points) || points < 2 || (via && points % 2 === 0)) {
    throw new Error("Use at least two points, with an odd number if an intermediate is specified.");
  }
  if (!(Number(value("ring-amplitude")) > 0)) throw new Error("Amplitude must be positive.");
  lines.push(`ring_scan ${name} from ${start}${via ? " via " + via : ""} to ${end} amplitude ${value("ring-amplitude")} ${value("ring-unit")} points ${points}`);
  updateCoordinateFile(lines);
});

byId("geometry-source").addEventListener("change", () => {
  byId("smiles-row").hidden = value("geometry-source") !== "smiles";
});
byId("prepare-geometry").addEventListener("click", async event => {
  const button = event.currentTarget;
  button.disabled = true;
  try {
    status("geometry-status", "Preparing geometry…");
    const result = await request("/api/mrcc-geometry", {
      source: value("geometry-source"), xyz: value("xyz"), smiles: value("smiles"),
      charge: value("charge"), multiplicity: value("multiplicity"), zaff0: byId("zaff0").checked,
    });
    byId("xyz").value = result.xyz;
    byId("charge").value = result.charge;
    byId("multiplicity").value = result.multiplicity;
    byId("xyz").dispatchEvent(new Event("input", {bubbles: true}));
    status("geometry-status", result.zaff0
      ? "Geometry prepared with ZAFF0 and empirical populations."
      : "Geometry ready. Check atom order before defining constraints.");
  } catch (error) {
    status("geometry-status", error.message, true);
  } finally {
    button.disabled = false;
  }
});

const form = byId("input-section");
function invalidateDownload() {
  if (downloadUrl) URL.revokeObjectURL(downloadUrl);
  downloadUrl = undefined;
  byId("download").hidden = true;
  byId("previews").replaceChildren();
}
form.addEventListener("input", invalidateDownload);
form.addEventListener("submit", async event => {
  event.preventDefault();
  const button = form.querySelector("button[type=submit]");
  button.disabled = true;
  invalidateDownload();
  try {
    await boot;
    const payload = {engine};
    for (const key of ["xyz", "method", "basis", "charge", "multiplicity", "backend", "job", "symmetry", "hessian", "keywords"]) {
      payload[key] = value(key);
    }
    payload.coordinates = byId("coordinate-section").hidden ? "" : value("coordinates");
    const file = byId("hessian-file").files[0];
    if (engine === "mrcc" && value("job") === "ts" && file) payload.hessian_file = await file.text();
    const result = await request("/api/esalc-input", payload);
    for (const [name, content] of Object.entries(result.files)) {
      if (name === "HESSIAN") continue;
      const section = document.createElement("section");
      const heading = document.createElement("h3");
      const text = document.createElement("pre");
      heading.textContent = name;
      text.textContent = content;
      section.append(heading, text);
      byId("previews").append(section);
    }
    const bytes = Uint8Array.from(atob(result.bundle), item => item.charCodeAt(0));
    downloadUrl = URL.createObjectURL(new Blob([bytes], {type: "application/zip"}));
    const download = byId("download");
    download.href = downloadUrl;
    download.download = engine + "-input.zip";
    download.hidden = false;
    const description = result.scan_points ? ` · ${result.scan_points} scan points` : "";
    status("status", `${result.constraints} constraints${description}. Run in the extracted folder: ${result.command}`);
  } catch (error) {
    status("status", error.message, true);
  } finally {
    button.disabled = false;
  }
});

function table(title, columns, rows) {
  if (!rows.length) return;
  const wrap = document.createElement("div");
  wrap.className = "esalc-table";
  const heading = document.createElement("h3");
  heading.textContent = title;
  const surface = document.createElement("table");
  const header = surface.createTHead().insertRow();
  for (const [, label] of columns) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = label;
    header.append(th);
  }
  const body = surface.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const [field] of columns) {
      const cell = tr.insertCell();
      const item = row[field];
      cell.textContent = item === undefined ? "–" : String(item);
    }
  }
  wrap.append(heading, surface);
  byId("output-results").append(wrap);
}

byId("output-file").addEventListener("change", event => {
  outputFile = event.target.files[0];
  if (outputFile) byId("output-text").value = "";
});
byId("output-text").addEventListener("input", () => {
  outputFile = undefined;
  byId("output-file").value = "";
  fileNames.get("output-file").textContent = "No file selected";
});
byId("analyze").addEventListener("click", async event => {
  const button = event.currentTarget;
  button.disabled = true;
  byId("output-results").replaceChildren();
  try {
    if (outputFile && outputFile.size > 31000000) throw new Error("Use a file up to 31 MB or paste the relevant section.");
    const output = outputFile ? await outputFile.text() : value("output-text");
    const result = await request("/api/mrcc-output", {output});
    const constraints = [["constraint", "Constraint"], ["target", "Target"], ["actual", "Actual"], ["residual", "Residual"]];
    if (result.kind === "scan") {
      status("output-status", `${result.scan_points} scan points.`);
      table("ESALC scan", [["point", "Point"], ...constraints, ["energy_hartree", "Energy (Eh)"]], result.rows);
      return;
    }
    const termination = {normal: "Normal termination", abnormal: "Abnormal termination", unknown: "No termination recorded"};
    const optimization = {converged: "Optimization converged", failed: "Optimization failed", unknown: ""};
    const energyLabel = result.energy_kind === "optimized" ? "Optimized energy" : "Last reported energy";
    const energy = result.energy_hartree === null ? "" : `${energyLabel}: ${result.energy_hartree} Eh`;
    const countLabels = {iterations: "iterations", function_evaluations: "energy evaluations", gradient_evaluations: "gradient evaluations"};
    const counts = Object.entries(result.counts).map(([field, count]) => `${count} ${countLabels[field]}`);
    status("output-status", [termination[result.termination], optimization[result.optimization], energy, ...counts].filter(Boolean).join(" · "));
    table("Optimization (atomic units)", [["step", "Step"], ["energy", "Energy"], ["rms_force", "RMS force"], ["max_force", "Max force"], ["rms_step", "RMS step"], ["max_step", "Max step"]], result.steps);
    for (const [name, modes] of [["MRCC frequencies", result.frequencies], ["Wilson GF frequencies", result.gf_frequencies]]) {
      const rows = modes.map((frequency, index) => ({
        index: index+1,
        frequency: frequency < 0 ? `${-frequency}i` : frequency,
      }));
      table(name, [["index", "Mode"], ["frequency", "Frequency (cm⁻¹)"]], rows);
    }
    table("ESALC constraints", constraints, result.constraints);
  } catch (error) {
    status("output-status", error.message, true);
  } finally {
    button.disabled = false;
  }
});
