// Data access for the local FastAPI server. The static site replaces this file
// with cifar10/site/backend.js, which implements the same functions in the browser.
async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `request failed (${response.status})`);
  return body;
}
const query = (model) => `?model=${encodeURIComponent(model)}`;

export const models = () => api("/api/models");
export const metrics = () => api("/api/metrics");
export const predict = (model, body) => api(`/api/predict${query(model)}`, { method: "POST", body });
export const occlusion = (model, body) => api(`/api/occlusion${query(model)}`, { method: "POST", body });
export const confusion = (model) => api(`/api/test/confusion${query(model)}`);
export const samples = (model, truth, pred) => api(`/api/test/samples${query(model)}&true=${truth}&pred=${pred}`);
