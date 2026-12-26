import { useEffect, useState } from "react";

export interface Prediction {
  activity: string; confidence: number; scores: Record<string, number>; motion: number; still: boolean;
}
export interface Segment extends Prediction { start: number; end: number }
export interface VideoResult extends Prediction {
  segments: Segment[]; processing_ms: number; model: string;
  video: { duration: number; fps: number; width: number; height: number; frames: number };
}
export interface Health {
  status: "loading" | "ready" | "error"; error: string | null; model: string | null; architecture: string | null;
  device: string | null; warm_inference_ms: number | null;
  limits: { upload_mb: number; video_seconds: number; window_seconds: number; extensions: string[] };
}
export interface TestRow {
  model: string; family: string; accuracy: number; macro_precision: number; macro_recall: number; macro_f1: number;
  weighted_f1: number; fall_recall: number; accuracy_seed_mean: number; macro_f1_seed_mean: number;
  macro_f1_seed_std: number; fall_recall_seed_mean: number; latency_ms: number;
}
export interface ModelInfo {
  name: string; run: string; device: string; classes: string[]; architecture: string; parameters: number;
  trainable_parameters: number | null; warm_inference_ms: number;
  input: { frames: number; cached: number; resize: [number, number]; crop: number };
  training: { epochs: number; best_epoch: number; seconds: number; learning_rate: number; backbone_learning_rate: number | null; optimizer: string; batch_size: number };
  history: { epoch: number; train_loss: number; val_loss: number; train_accuracy: number; val_accuracy: number }[];
  validation: { accuracy: number; macro_f1: number };
  dataset: { train: number; test: number; per_class_train: number; per_class_test: number; folds: number };
  traditional: { model: string; macro_f1: number; accuracy: number }[];
  frozen_lstm?: { macro_f1: number; accuracy: number };
  networks: { name: string; macro_f1: number; accuracy: number; pretrained: boolean; active: boolean }[];
  test: null | { models: TestRow[]; confusion: number[][] | null; per_class_f1: Record<string, number> | null };
}

const ARCHITECTURES: Record<string, string> = { r3d18: "R3D-18 (3D CNN)", small3d: "Small 3D CNN", cnn_lstm: "CNN + LSTM", head: "CNN + LSTM" };
export const modelLabel = (h: Health | null) => (h?.architecture ? ARCHITECTURES[h.architecture] ?? h.architecture : "");

export const OFFLINE = "The server cannot be reached. Check that the start window is still open.";

/** Polls quickly while the model loads, slowly afterwards. `null` means: not asked yet. */
export function useHealth(): { health: Health | null; offline: boolean } {
  const [state, set] = useState<{ health: Health | null; offline: boolean }>({ health: null, offline: false });
  useEffect(() => {
    let timer = 0, alive = true;
    const ask = async () => {
      let next = 1500;
      try {
        const health: Health = await (await fetch("/api/health", { cache: "no-store" })).json();
        if (alive) set({ health, offline: false });
        if (health.status === "ready") next = 10000;
      } catch {
        if (alive) set(s => ({ ...s, offline: true }));
      }
      if (alive) timer = window.setTimeout(ask, next);
    };
    void ask();
    return () => { alive = false; clearTimeout(timer); };
  }, []);
  return state;
}

export async function getModelInfo(): Promise<ModelInfo> {
  const r = await fetch("/api/model/info").catch(() => { throw new Error(OFFLINE); });
  const body = await r.json().catch(() => null);
  if (!r.ok || !body) throw new Error(body?.detail ?? "The model information could not be loaded.");
  return body;
}

export interface Progress { stage: string; value: number }

/** Uploads a video and reports upload and analysis progress. XHR is used because fetch cannot report uploads. */
export function analyseVideo(file: File, onProgress: (p: Progress) => void): { result: Promise<VideoResult>; cancel: () => void } {
  const xhr = new XMLHttpRequest();
  const result = new Promise<VideoResult>((resolve, reject) => {
    let read = 0, settled = false;
    const parse = () => {
      const end = xhr.responseText.lastIndexOf("\n") + 1;
      for (const line of xhr.responseText.slice(read, end).split("\n")) {
        if (!line) continue;
        const e = JSON.parse(line);
        if (e.type === "progress") onProgress({ stage: e.stage, value: 0.3 + 0.7 * e.value });
        else { settled = true; e.type === "result" ? resolve(e) : reject(new Error(e.message)); }
      }
      read = end;
    };
    xhr.upload.onprogress = e => e.lengthComputable && onProgress({ stage: "Uploading video", value: 0.3 * e.loaded / e.total });
    xhr.onprogress = () => { if (xhr.status === 200) parse(); };
    xhr.onload = () => {
      if (xhr.status === 200) {
        parse();
        if (!settled) reject(new Error("The analysis was interrupted. Please try again."));
        return;
      }
      let message = `The server answered with error ${xhr.status}.`;
      try { message = JSON.parse(xhr.responseText).detail ?? message; } catch { /* not JSON */ }
      reject(new Error(message));
    };
    xhr.onerror = () => reject(new Error(OFFLINE));
    xhr.onabort = () => reject(new DOMException("cancelled", "AbortError"));
    xhr.open("POST", "/api/predict/video");
    xhr.setRequestHeader("Accept", "application/x-ndjson");
    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
  return { result, cancel: () => xhr.abort() };
}
