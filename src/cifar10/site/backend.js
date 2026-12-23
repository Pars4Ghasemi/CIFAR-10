// The static-site twin of dashboard/static/backend.js: models run in the browser
// with ONNX Runtime Web and test results are precomputed files.
// predict and occlusion mirror cifar10/dashboard/inference.py.
import * as ort from "../vendor/ort.wasm.min.mjs";

ort.env.wasm.wasmPaths = new URL("../vendor/", import.meta.url).href;
ort.env.wasm.numThreads = 1; // GitHub Pages cannot send the headers threads need
ort.env.wasm.proxy = true; // run in a worker so the page stays responsive

const PATCH = 8, STRIDE = 2, BATCH = 17, VALUES = 3 * 32 * 32;
const url = (path) => new URL(`../${path}`, import.meta.url);

async function get(path, type = "json") {
  const response = await fetch(url(path));
  if (!response.ok) throw new Error(`could not load ${path} (${response.status})`);
  return response[type]();
}
const cache = new Map();
function cached(key, load) {
  if (!cache.has(key)) {
    cache.set(key, load().catch((error) => { cache.delete(key); throw error; }));
  }
  return cache.get(key);
}

const site = () => cached("site", () => get("data/site.json"));
export const models = site;
export const metrics = () => get("data/metrics.json");

async function load(name) {
  const info = (await site()).models.find((m) => m.name === name);
  if (!info) throw new Error("unknown model");
  const session = await cached(`model ${name}`, async () => {
    const bytes = await get(`models/${encodeURIComponent(name)}.onnx`, "arrayBuffer");
    return ort.InferenceSession.create(new Uint8Array(bytes), { executionProviders: ["wasm"] });
  });
  return { info, session };
}

function softmax(logits) {
  const peak = Math.max(...logits);
  const exps = Array.from(logits, (v) => Math.exp(v - peak));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

let queue = Promise.resolve(); // one inference at a time
/** images: arrays of 3072 interleaved RGB bytes -> one probability list each. */
function probabilities({ info, session }, images) {
  const job = queue.then(async () => {
    const data = new Float32Array(images.length * VALUES);
    images.forEach((pixels, n) => {
      for (let i = 0; i < 1024; i++) {
        for (let c = 0; c < 3; c++) {
          data[n * VALUES + c * 1024 + i] = (pixels[i * 3 + c] / 255 - info.mean[c]) / info.std[c];
        }
      }
    });
    const { logits } = await session.run({ x: new ort.Tensor("float32", data, [images.length, 3, 32, 32]) });
    const out = images.map((_, n) => softmax(logits.data.subarray(n * 10, n * 10 + 10)));
    if (!out.flat().every(Number.isFinite)) throw new Error("the model produced non-finite outputs");
    return out;
  });
  queue = job.catch(() => {});
  return job;
}

export async function predict(name, pixels) {
  const [result] = await probabilities(await load(name), [pixels]);
  return { probabilities: result };
}

export async function occlusion(name, pixels) {
  const loaded = await load(name);
  const fill = loaded.info.mean.map((m) => Math.round(Math.fround(m * 255)));
  const boxes = [];
  for (let top = 0; top <= 32 - PATCH; top += STRIDE) {
    for (let left = 0; left <= 32 - PATCH; left += STRIDE) boxes.push([top, left]);
  }
  const images = [pixels, ...boxes.map(([top, left]) => {
    const copy = Uint8Array.from(pixels);
    for (let y = top; y < top + PATCH; y++) {
      for (let x = left; x < left + PATCH; x++) copy.set(fill, (y * 32 + x) * 3);
    }
    return copy;
  })];
  const probs = [];
  for (let start = 0; start < images.length; start += BATCH) {
    probs.push(...await probabilities(loaded, images.slice(start, start + BATCH)));
  }
  const target = probs[0].indexOf(Math.max(...probs[0]));
  const total = new Float64Array(1024), count = new Float64Array(1024);
  boxes.forEach(([top, left], n) => {
    const drop = probs[0][target] - probs[n + 1][target];
    for (let y = top; y < top + PATCH; y++) {
      for (let x = left; x < left + PATCH; x++) {
        total[y * 32 + x] += drop;
        count[y * 32 + x] += 1;
      }
    }
  });
  const heat = Array.from({ length: 32 }, (_, y) =>
    Array.from({ length: 32 }, (_, x) => total[y * 32 + x] / Math.max(1, count[y * 32 + x])));
  return { class_index: target, probability: probs[0][target], heat };
}

export async function confusion(name) {
  const result = await get(`data/confusion-${encodeURIComponent(name)}.json`);
  if (result.unavailable) throw new Error("This run has no test evaluation.");
  return result;
}

export async function samples(name, truth, pred) {
  const cells = await cached(`samples ${name} ${truth}`, () =>
    get(`data/samples-${encodeURIComponent(name)}-${truth}.json`));
  return cells[pred];
}
