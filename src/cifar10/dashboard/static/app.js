const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const pad = $("pad"), tiny = $("tiny"), heat = $("heat"), video = $("video");
const padCtx = pad.getContext("2d"), tinyCtx = tiny.getContext("2d", { willReadFrequently: true });
let classes = [], models = [], stream = null;
let input = null; // the 3072 bytes on screen
// Each counter lets a slow, outdated response be dropped.
let predictTicket = 0, errorsTicket = 0, cellTicket = 0;

const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
const percent = (v) => (v == null ? "n/a" : `${(v * 100).toFixed(1)}%`);
const current = () => $("model").value;

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `request failed (${response.status})`);
  return body;
}
function report(error) {
  $("status").hidden = !error;
  $("status").textContent = error ? error.message || String(error) : "";
}

/* ---------- input ---------- */
function blank() {
  padCtx.fillStyle = "#fff";
  padCtx.fillRect(0, 0, pad.width, pad.height);
}
function drawCover(source, width, height) {
  const side = Math.min(width, height);
  padCtx.imageSmoothingQuality = "high";
  blank();
  padCtx.drawImage(source, (width - side) / 2, (height - side) / 2, side, side, 0, 0, pad.width, pad.height);
}
/** Shrink the pad to 32x32 and return 3072 interleaved RGB bytes. */
function pixels() {
  // Halving in steps averages all pixels; one big jump would skip most of them.
  let source = pad;
  for (let size = 160; size >= 64; size /= 2) {
    const step = el("canvas", { width: size, height: size });
    step.getContext("2d").drawImage(source, 0, 0, size, size);
    source = step;
  }
  tinyCtx.imageSmoothingQuality = "high";
  tinyCtx.drawImage(source, 0, 0, 32, 32);
  const rgba = tinyCtx.getImageData(0, 0, 32, 32).data;
  return Uint8Array.from({ length: 3072 }, (_, i) => rgba[Math.floor(i / 3) * 4 + (i % 3)]);
}
function clearResults() {
  predictTicket++;
  $("bars").replaceChildren();
  heat.getContext("2d").clearRect(0, 0, 32, 32);
  $("heat-caption").textContent = "Why that answer";
  $("explain").disabled = true;
}
async function predict(body = pixels()) {
  clearResults();
  const ticket = predictTicket;
  input = body;
  if (!current()) return;
  try {
    const { probabilities } = await api(`/api/predict?model=${encodeURIComponent(current())}`, { method: "POST", body });
    if (ticket !== predictTicket) return;
    const ranked = probabilities.map((p, i) => [classes[i], p]).sort((a, b) => b[1] - a[1]);
    $("bars").replaceChildren(...ranked.map(([name, p]) => {
      const fill = el("span");
      fill.style.width = percent(p);
      return el("li", {}, el("span", { textContent: name }), el("div", { className: "track" }, fill),
        el("span", { className: "value", textContent: percent(p) }));
    }));
    $("explain").disabled = false;
    report();
  } catch (error) { report(error); }
}
async function explain() {
  const ticket = predictTicket;
  $("explain").disabled = true;
  try {
    const result = await api(`/api/occlusion?model=${encodeURIComponent(current())}`, { method: "POST", body: input });
    if (ticket !== predictTicket) return;
    const values = result.heat.flat();
    const peak = Math.max(...values.map(Math.abs), 1e-9);
    const image = tinyCtx.getImageData(0, 0, 32, 32);
    values.forEach((value, i) => {
      const at = i * 4, weight = Math.abs(value) / peak * 0.85;
      const grey = (image.data[at] + image.data[at + 1] + image.data[at + 2]) / 3;
      const colour = value > 0 ? [224, 48, 30] : [36, 87, 197];
      colour.forEach((c, channel) => { image.data[at + channel] = grey * (1 - weight) + c * weight; });
    });
    heat.getContext("2d").putImageData(image, 0, 0);
    $("heat-caption").textContent = `Why “${classes[result.class_index]}” (max ${percent(peak)})`;
  } catch (error) { report(error); }
  if (ticket === predictTicket) $("explain").disabled = false;
}

let last = null;
const point = (event) => {
  const box = pad.getBoundingClientRect();
  return [(event.clientX - box.left) * pad.width / box.width, (event.clientY - box.top) * pad.height / box.height];
};
function stroke(to) {
  padCtx.strokeStyle = $("ink").value;
  padCtx.lineWidth = Number($("brush").value);
  padCtx.lineCap = "round";
  padCtx.beginPath();
  padCtx.moveTo(...last);
  padCtx.lineTo(...to);
  padCtx.stroke();
  last = to;
}
pad.addEventListener("pointerdown", (event) => {
  pad.setPointerCapture(event.pointerId);
  last = point(event);
  stroke(last);
});
pad.addEventListener("pointermove", (event) => { if (last) stroke(point(event)); });
for (const type of ["pointerup", "pointercancel"]) {
  pad.addEventListener(type, () => { if (last) { last = null; predict(); } });
}

async function loadFile(file) {
  if (!file) return;
  try {
    const bitmap = await createImageBitmap(file);
    drawCover(bitmap, bitmap.width, bitmap.height);
    bitmap.close();
    predict();
  } catch { report(new Error("That file could not be read as an image.")); }
}
$("file").addEventListener("change", (event) => { loadFile(event.target.files[0]); event.target.value = ""; });
pad.addEventListener("dragover", (event) => event.preventDefault());
pad.addEventListener("drop", (event) => { event.preventDefault(); loadFile(event.dataTransfer.files[0]); });

function stopCamera() {
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  video.hidden = $("snap").hidden = true;
}
$("camera").addEventListener("click", async () => {
  if (stream) return stopCamera();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    video.hidden = $("snap").hidden = false;
    await video.play();
  } catch { stopCamera(); report(new Error("No webcam available, or permission was refused.")); }
});
$("snap").addEventListener("click", () => {
  if (!video.videoWidth) return;
  drawCover(video, video.videoWidth, video.videoHeight);
  stopCamera();
  predict();
});
$("clear").addEventListener("click", () => { blank(); pixels(); input = null; clearResults(); });
$("explain").addEventListener("click", explain);

/* ---------- test-set mistakes ---------- */
const decode = (base64) => Uint8Array.from(atob(base64), (char) => char.charCodeAt(0));
function paint(canvas, bytes) {
  const image = new ImageData(32, 32);
  for (let i = 0; i < 1024; i++) {
    for (let c = 0; c < 3; c++) image.data[i * 4 + c] = bytes[i * 3 + c];
    image.data[i * 4 + 3] = 255;
  }
  canvas.getContext("2d").putImageData(image, 0, 0);
}
async function showCell(truth, pred, button) {
  const ticket = ++cellTicket;
  $("matrix").querySelector("[aria-pressed=true]")?.setAttribute("aria-pressed", "false");
  button.setAttribute("aria-pressed", "true");
  $("cell-title").textContent = `True ${classes[truth]}, predicted ${classes[pred]}`;
  try {
    const found = await api(`/api/test/samples?model=${encodeURIComponent(current())}&true=${truth}&pred=${pred}`);
    if (ticket !== cellTicket) return;
    $("gallery").replaceChildren(...found.map((sample) => {
      const canvas = el("canvas", { width: 32, height: 32 });
      const original = decode(sample.pixels);
      paint(canvas, original);
      const tile = el("button", { type: "button", title: `Test image ${sample.index}: open in Try it` },
        canvas, percent(sample.confidence));
      tile.addEventListener("click", () => {
        padCtx.imageSmoothingEnabled = false;
        drawCover(canvas, 32, 32);
        padCtx.imageSmoothingEnabled = true;
        // Classify the original bytes, not a rescaled copy of the pad.
        paint(tiny, original);
        predict(original);
        $("try").scrollIntoView({ behavior: "smooth" });
      });
      return tile;
    }));
    if (!found.length) $("gallery").append("No images in this cell.");
  } catch (error) { report(error); }
}
async function showErrors() {
  const ticket = ++errorsTicket;
  cellTicket++;
  $("test-view").hidden = true;
  $("matrix").replaceChildren();
  $("gallery").replaceChildren();
  $("cell-title").textContent = "Pick a cell";
  $("test-note").textContent = "Scoring the 10,000 test images…";
  try {
    const { matrix, accuracy, num_samples } = await api(`/api/test/confusion?model=${encodeURIComponent(current())}`);
    if (ticket !== errorsTicket) return;
    $("test-note").textContent = `${percent(accuracy)} of ${num_samples.toLocaleString()} test images correct. Rows are the truth, columns the prediction. Shading ignores the correct diagonal so mistakes stand out.`;
    const worst = Math.max(1, ...matrix.flatMap((row, t) => row.filter((_, p) => p !== t)));
    const head = el("tr", {}, el("th"), ...classes.map((name) => el("th", { scope: "col" }, el("span", { textContent: name }))));
    const rows = matrix.map((row, t) => el("tr", {}, el("th", { scope: "row", textContent: classes[t] }),
      ...row.map((count, p) => {
        const button = el("button", { type: "button", textContent: count });
        button.setAttribute("aria-label", `true ${classes[t]}, predicted ${classes[p]}: ${count}`);
        button.setAttribute("aria-pressed", "false");
        if (p === t) button.style.fontWeight = "700";
        else button.style.background = `rgba(var(--cell), ${(count / worst) * 0.75})`;
        button.addEventListener("click", () => showCell(t, p, button));
        return el("td", {}, button);
      })));
    $("test-view").hidden = false;
    $("matrix").replaceChildren(el("thead", {}, head), el("tbody", {}, ...rows));
  } catch (error) {
    if (ticket === errorsTicket) $("test-note").textContent = error.message;
  }
}

/* ---------- training curves ---------- */
function shape(tag, attributes, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text != null) node.textContent = text;
  return node;
}
function chart(key, runs) {
  const svg = $(`chart-${key}`);
  const width = svg.clientWidth || 400, height = 220, left = 48, right = 8, top = 8, bottom = 22;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const series = runs.map(([name, records], i) => ({ name, i, points: records.filter((r) => Number.isFinite(r[key])) }));
  const all = series.flatMap((s) => s.points);
  if (!all.length) return svg.replaceChildren(shape("text", { x: left, y: height / 2 }, "No data yet"));
  const epochs = Math.max(2, ...all.map((r) => r.epoch));
  const accuracy = key.endsWith("accuracy");
  const max = accuracy ? 1 : Math.max(...all.map((r) => r[key])) * 1.05 || 1;
  const x = (epoch) => left + (epoch - 1) / (epochs - 1) * (width - left - right);
  const y = (value) => height - bottom - value / max * (height - top - bottom);
  const label = (v) => (accuracy ? `${Math.round(v * 100)}%` : key === "lr" ? v.toFixed(3) : v.toFixed(2));
  const parts = [];
  for (let k = 0; k <= 4; k++) {
    const v = max * k / 4;
    parts.push(shape("line", { x1: left, x2: width - right, y1: y(v), y2: y(v), stroke: "var(--line)" }));
    parts.push(shape("text", { x: left - 6, y: y(v) + 4, "text-anchor": "end" }, label(v)));
  }
  parts.push(shape("text", { x: left, y: height - 6 }, "epoch 1"));
  parts.push(shape("text", { x: width - right, y: height - 6, "text-anchor": "end" }, `${epochs}`));
  for (const { i, points } of series) {
    if (!points.length) continue;
    const colour = `var(--s${i % 4})`;
    parts.push(shape("polyline", { fill: "none", stroke: colour, "stroke-width": 2,
      points: points.map((r) => `${x(r.epoch)},${y(r[key])}`).join(" ") }));
    const end = points.at(-1);
    parts.push(shape("circle", { cx: x(end.epoch), cy: y(end[key]), r: 3, fill: colour }));
  }
  const cursor = shape("line", { y1: top, y2: height - bottom, stroke: "var(--muted)", visibility: "hidden" });
  svg.replaceChildren(...parts, cursor);
  svg.onpointermove = svg.onpointerdown = (event) => {
    const box = svg.getBoundingClientRect();
    const ratio = ((event.clientX - box.left) * width / box.width - left) / (width - left - right);
    const epoch = Math.round(1 + Math.min(1, Math.max(0, ratio)) * (epochs - 1));
    cursor.setAttribute("x1", x(epoch));
    cursor.setAttribute("x2", x(epoch));
    cursor.setAttribute("visibility", "visible");
    const values = series.flatMap((s) => s.points.filter((r) => r.epoch === epoch)
      .map((r) => `${s.name} ${accuracy ? percent(r[key]) : r[key].toPrecision(3)}`));
    $("readout").textContent = `Epoch ${epoch}: ${values.join(" · ") || "no data"}`;
  };
}
let curves = [];
function drawCharts() {
  for (const key of ["val_accuracy", "val_loss", "train_loss", "lr"]) chart(key, curves);
}

/* ---------- page ---------- */
function showStats() {
  const model = models.find((m) => m.name === current());
  const items = model ? [
    ["Parameters", model.parameters.toLocaleString()],
    ["Epochs", `${model.epochs_done} / ${model.epochs_total}`],
    ["Best val accuracy", percent(model.val_accuracy)],
    ["Test accuracy", model.test_accuracy == null ? "not run" : percent(model.test_accuracy)],
  ] : [];
  $("stats").replaceChildren(...items.map(([term, value]) =>
    el("div", {}, el("dt", { textContent: term }), el("dd", { textContent: value }))));
}
function select() {
  showStats();
  report();
  if (input) predict(input); else clearResults();
  showErrors();
}
async function start() {
  blank();
  try {
    const [listing, metrics] = await Promise.all([api("/api/models"), api("/api/metrics")]);
    ({ classes, models } = listing);
    curves = Object.entries(metrics).filter(([, records]) => records.length);
    $("legend").replaceChildren(...curves.map(([name], i) => {
      const item = el("li", { textContent: name });
      item.style.setProperty("--c", `var(--s${i % 4})`);
      return item;
    }));
    drawCharts();
    if (!models.length) {
      $("test-note").textContent = "No trained model yet.";
      return report(new Error("No trained model found. Run: uv run python -m cifar10.train --run-dir runs/resnet9, then reload."));
    }
    $("model").replaceChildren(...models.map((m) => el("option", { value: m.name, textContent: m.name === m.model ? m.name : `${m.name} (${m.model})` })));
    $("model").value = (models.find((m) => m.model === "resnet9") || models[0]).name;
    select();
  } catch (error) { report(error); }
}
$("model").addEventListener("change", select);
// Redraw at the real width so axis text never gets scaled down.
new ResizeObserver(() => requestAnimationFrame(drawCharts)).observe(document.querySelector(".charts"));
start();
