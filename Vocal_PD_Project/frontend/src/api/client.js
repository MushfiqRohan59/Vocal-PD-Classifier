const API_URL = process.env.REACT_APP_API_URL || "http://localhost:8000";

async function handleResponse(res) {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed (${res.status})`);
  }
  return res.json();
}

/**
 * GET /health
 * Returns { status, pipeline1_ready, pipeline1_run_id, ... }
 */
export async function getHealth() {
  const res = await fetch(`${API_URL}/health`);
  return handleResponse(res);
}

/**
 * NEW: GET /leaderboard
 * Fetches the static model accuracies without requiring an audio upload.
 */
export async function getLeaderboard() {
  const res = await fetch(`${API_URL}/leaderboard`);
  return handleResponse(res);
}

/**
 * POST /predict/dashboard
 * (Still here in case we ever want to revert, but unused by new Dashboard)
 */
export async function predictDashboard(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_URL}/predict/dashboard`, { method: "POST", body: form });
  return handleResponse(res);
}

/**
 * POST /predict/exploratory
 */
export async function predictExploratory(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_URL}/predict/exploratory`, { method: "POST", body: form });
  return handleResponse(res);
}

/**
 * Helper to build the URL for images/plots
 */
export function getArtifactUrl(pipeline, runId, modelName, type) {
  if (!runId || !modelName) return null;
  return `${API_URL}/artifacts/${pipeline}/${runId}/${modelName}/${type}`;
}