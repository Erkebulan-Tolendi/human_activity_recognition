import { useCallback, useEffect, useRef, useState } from "react";
import { addEntry } from "./history";
import type { Prediction } from "./api";

export type LiveStatus = "idle" | "starting" | "buffering" | "active" | "error";
export interface LivePrediction extends Prediction { at: number; inference_ms: number; camera_fps: number }

const FPS = 12;                 // enough for the 16 frames that the network uses from each 2.5 s window
const HEIGHT = 240;             // height of the training videos
const KEEP_SECONDS = 60;

function cameraError(e: unknown): string {
  const name = e instanceof DOMException ? e.name : "";
  if (name === "NotAllowedError") return "Camera access was refused. Allow the camera for this page in the browser's address bar, then press Start again. On a Mac, also check System Settings > Privacy & Security > Camera.";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "No camera was found. Connect one, or use Video Analysis instead.";
  if (name === "NotReadableError") return "The camera is in use by another program. Close it and try again.";
  return "The camera could not be started. Please try again or use Video Analysis.";
}

export function useLive() {
  const video = useRef<HTMLVideoElement>(null);
  const session = useRef<{ stop: () => void } | null>(null);
  const [status, setStatus] = useState<LiveStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [buffer, setBuffer] = useState(0);
  const [current, setCurrent] = useState<LivePrediction | null>(null);
  const [timeline, setTimeline] = useState<LivePrediction[]>([]);
  const [cameras, setCameras] = useState<MediaDeviceInfo[]>([]);
  const [camera, setCamera] = useState("");

  const stop = useCallback(() => {
    session.current?.stop();
    session.current = null;
    setStatus(s => (s === "error" ? s : "idle"));
    setCurrent(null);
    setBuffer(0);
  }, []);

  const start = useCallback(async (deviceId?: string) => {
    session.current?.stop();
    setError(null); setCurrent(null); setTimeline([]); setBuffer(0); setStatus("starting");
    let live = true, stream: MediaStream | null = null, ws: WebSocket | null = null, timer = 0, fallback = 0;
    const mine = {
      stop: () => {
        live = false;
        clearInterval(timer); clearInterval(fallback);
        ws?.close();
        stream?.getTracks().forEach(t => t.stop());
        if (video.current) video.current.srcObject = null;
      },
    };
    session.current = mine;
    const fail = (message: string) => {
      if (!live) return;
      mine.stop(); setCurrent(null); setError(message); setStatus("error");
    };

    if (!navigator.mediaDevices?.getUserMedia) {
      fail(window.isSecureContext ? "This browser does not support camera access." :
        "Browsers only allow the camera on secure pages. Open the https:// address, or use this page on the computer that runs the app (http://localhost).");
      return;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 }, ...(deviceId ? { deviceId: { exact: deviceId } } : {}) },
      });
    } catch (e) { fail(cameraError(e)); return; }
    if (!live) { stream.getTracks().forEach(t => t.stop()); return; }
    const track = stream.getVideoTracks()[0];
    track.onended = () => fail("The camera was disconnected.");
    setCamera(track.getSettings().deviceId ?? "");
    navigator.mediaDevices.enumerateDevices().then(d => live && setCameras(d.filter(x => x.kind === "videoinput")));
    const el = video.current!;
    el.srcObject = stream;
    await el.play().catch(() => undefined);
    if (!live) return;

    // A label enters the history when it has been stable for two updates in a row.
    let last = "", pending = "";
    const receive = (p: LivePrediction) => {
      if (!live) return;
      setStatus("active");
      setCurrent(p);
      setTimeline(t => [...t.filter(x => p.at - x.at < KEEP_SECONDS * 1000), p]);
      const label = p.still ? "still" : p.activity;
      if (label === pending && label !== last) {
        last = label;
        if (!p.still) addEntry({ source: "camera", name: "Live camera", activity: p.activity, still: false, confidence: p.confidence, ms: p.inference_ms });
      }
      pending = label;
    };

    const canvas = document.createElement("canvas");
    const pen = canvas.getContext("2d")!;
    const grab = (use: (blob: Blob, at: number) => void) => {
      if (!el.videoWidth) return;
      canvas.height = HEIGHT;
      canvas.width = Math.round(HEIGHT * el.videoWidth / el.videoHeight);
      const at = performance.now();
      pen.drawImage(el, 0, 0, canvas.width, canvas.height);
      canvas.toBlob(b => b && live && use(b, at), "image/jpeg", 0.85);
    };

    /** Used when the WebSocket cannot be opened, e.g. on phones that distrust the local certificate. */
    const useHttp = () => {
      const frames: { blob: Blob; at: number }[] = [];
      let busy = false;
      timer = window.setInterval(() => grab((blob, at) => {
        frames.push({ blob, at });
        while (at - frames[0].at > 2500) frames.shift();
        const span = (at - frames[0].at) / 1000;
        if (frames.length < 16 || span < 2) { setStatus("buffering"); setBuffer(Math.min(1, span / 2)); return; }
        if (busy) return;
        busy = true;
        const form = new FormData();
        frames.forEach((f, i) => form.append("frames", f.blob, `${i}.jpg`));
        form.append("seconds", String(span));
        fetch("/api/predict/frame-sequence", { method: "POST", body: form })
          .then(async r => {
            const body = await r.json();
            if (!r.ok) throw new Error(body.detail);
            receive({ ...body, at: Date.now(), camera_fps: (frames.length - 1) / span });
          })
          .catch(e => fail(`Live recognition stopped: ${e.message}`))
          .finally(() => { setTimeout(() => { busy = false; }, 300); });
      }), 1000 / FPS);
    };

    let opened = false;
    ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/live-recognition`);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      opened = true;
      timer = window.setInterval(() => {
        if (ws!.bufferedAmount > 200_000) return;             // slow network: skip frames instead of queueing them
        grab(async (blob, at) => {
          const image = new Uint8Array(await blob.arrayBuffer());
          const message = new Uint8Array(8 + image.length);
          new DataView(message.buffer).setFloat64(0, at, true);
          message.set(image, 8);
          if (ws!.readyState === WebSocket.OPEN) ws!.send(message);
        });
      }, 1000 / FPS);
    };
    ws.onmessage = e => {
      const m = JSON.parse(e.data);
      if (m.type === "buffering") { setStatus("buffering"); setBuffer(m.progress); }
      else if (m.type === "prediction") receive({ ...m, at: Date.now() });
      else if (m.type === "error") fail(m.message);
    };
    ws.onclose = () => {
      if (!live) return;
      if (opened) fail("The connection to the server was lost. Check that the start window is still open, then press Start.");
      else useHttp();
    };
  }, []);

  useEffect(() => () => session.current?.stop(), []);
  return { video, status, error, buffer, current, timeline, cameras, camera, start, stop };
}
