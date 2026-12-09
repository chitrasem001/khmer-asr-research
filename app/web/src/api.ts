import type { SubtitleEvent } from "./subtitles";
import type { ModelsResponse, ResultRow, Sample, TranscribeResponse } from "./types";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? res.statusText);
  }
  return res.json() as Promise<T>;
}

export const getModels = () => request<ModelsResponse>("/api/models");
export const getSamples = () => request<Sample[]>("/api/samples");
export const getResults = () => request<{ rows: ResultRow[] }>("/api/results");
export const audioUrl = (uttId: string) => `/api/audio/${encodeURIComponent(uttId)}`;

export function transcribe(params: {
  models: string[];
  uttId?: string;
  file?: File;
  reference?: string;
}): Promise<TranscribeResponse> {
  const form = new FormData();
  form.append("models", params.models.join(","));
  if (params.uttId) form.append("utt_id", params.uttId);
  if (params.file) form.append("file", params.file);
  if (params.reference) form.append("reference", params.reference);
  return request<TranscribeResponse>("/api/transcribe", { method: "POST", body: form });
}

/** POST a media file to /api/subtitles and call `onEvent` for each streamed JSON line. */
export async function streamSubtitles(
  file: File,
  model: string,
  onEvent: (event: SubtitleEvent) => void,
): Promise<void> {
  const form = new FormData();
  form.append("model", model);
  form.append("file", file);
  const res = await fetch("/api/subtitles", { method: "POST", body: form });
  if (!res.ok || !res.body) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? res.statusText);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let nl: number;
    while ((nl = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      if (line) onEvent(JSON.parse(line));
    }
  }
}
