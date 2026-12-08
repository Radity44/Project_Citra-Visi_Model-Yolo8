const API_BASE = '/api';

export async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, options);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Request failed (${res.status})`);
  }
  return res.json();
}

export const api = {
  health: () => fetchJson('/health'),
  dataset: () => fetchJson('/dataset'),
  models: () => fetchJson('/models'),
  experiments: () => fetchJson('/experiments'),
  startExperiment: (name: string, confirmed: boolean) =>
    fetchJson(`/experiments/${name}/start?confirmed=${confirmed}`, { method: 'POST' }),
  stopExperiment: (name: string) =>
    fetchJson(`/experiments/${name}/stop`, { method: 'POST' }),
  experimentLogs: (name: string) => fetchJson(`/experiments/${name}/logs?tail=120`),
  evaluation: (name: string) => fetchJson(`/evaluation/${name}`),
  comparison: () => fetchJson('/comparison'),
  edgeTesting: () => fetchJson('/edge-testing'),
  history: (search = '', classFilter = 'All') =>
    fetchJson(`/history?search=${encodeURIComponent(search)}&class_filter=${encodeURIComponent(classFilter)}`),
  settings: () => fetchJson('/settings'),
  runInference: (formData: FormData) =>
    fetchJson('/inference', { method: 'POST', body: formData }),
};
