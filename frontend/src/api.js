import axios from "axios";

// Vite exposes env vars via import.meta.env.
// We fail fast with a clear message if the base URL is missing.
const API_BASE = import.meta.env.VITE_API_BASE;
if (!API_BASE) {
  // eslint-disable-next-line no-console
  console.error(
    "Missing VITE_API_BASE. Add it to your .env file, e.g. VITE_API_BASE=http://127.0.0.1:8000"
  );
}

export const api = axios.create({
  baseURL: API_BASE,
  timeout: 20000,
});

export async function getHealth() {
  const res = await api.get("/health");
  return res.data;
}

export async function getPcaPoints() {
  const res = await api.get("/viz/pca");
  return res.data; // { points: [{x,y,label}, ...] }
}

export async function getBoundary(gridSize = 200) {
  const res = await api.get("/viz/boundary", { params: { grid_size: gridSize } });
  return res.data; // { xs: [...], ys: [...], z: [[...], ...] }
}

export async function getRawRows(limit = 50, offset = 0) {
  const res = await api.get("/data/raw", { params: { limit, offset } });
  return res.data; // { total, limit, offset, rows: [...] }
}

export async function predict(payload) {
  const res = await api.post("/predict", payload);
  return res.data; // { prediction, pca: {x,y} }
}
