import { FileVideo, RotateCcw, Sparkles, UploadCloud, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Bar, Button, Card, Notice, PageTitle, Scores } from "../components/ui";
import { percent, shown } from "../lib/activities";
import { analyseVideo, modelLabel, type Health, type Progress, type VideoResult } from "../lib/api";
import { addEntry } from "../lib/history";

const FORMATS = [".mp4", ".mov", ".avi", ".webm", ".m4v", ".mkv"];
const time = (s: number) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
const size = (b: number) => (b < 1e6 ? `${Math.round(b / 1e3)} KB` : `${(b / 1e6).toFixed(1)} MB`);

export default function Video({ health }: { health: Health | null }) {
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState("");
  const [meta, setMeta] = useState<{ duration: number; width: number; height: number } | null>(null);
  const [previewFailed, setPreviewFailed] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [result, setResult] = useState<VideoResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const job = useRef<{ cancel: () => void } | null>(null);
  const player = useRef<HTMLVideoElement>(null);
  const picker = useRef<HTMLInputElement>(null);

  useEffect(() => () => job.current?.cancel(), []);
  useEffect(() => {
    if (!file) { setUrl(""); return; }
    const u = URL.createObjectURL(file);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [file]);

  const choose = (f: File | null | undefined) => {
    job.current?.cancel();
    setError(null); setResult(null); setProgress(null); setMeta(null); setPreviewFailed(false);
    if (picker.current) picker.current.value = "";
    if (!f) { setFile(null); return; }
    const limit = health?.limits.upload_mb ?? 300;
    if (!FORMATS.some(x => f.name.toLowerCase().endsWith(x))) { setFile(null); setError(`"${f.name}" is not a supported video. Please choose an MP4, MOV, AVI or WebM file.`); return; }
    if (f.size > limit * 1024 * 1024) { setFile(null); setError(`The file is ${size(f.size)}, but the limit is ${limit} MB. Please trim the video.`); return; }
    setFile(f);
  };

  const analyse = async () => {
    if (!file) return;
    setError(null); setResult(null); setProgress({ stage: "Uploading video", value: 0 });
    const current = analyseVideo(file, setProgress);
    job.current = current;
    try {
      const r = await current.result;
      setResult(r);
      addEntry({ source: "video", name: file.name, activity: r.activity, still: r.still, confidence: r.confidence, ms: r.processing_ms });
    } catch (e) {
      if (!(e instanceof DOMException)) setError((e as Error).message);
    } finally {
      if (job.current === current) { job.current = null; setProgress(null); }
    }
  };

  const seek = (t: number) => { if (player.current && !previewFailed) { player.current.currentTime = t; void player.current.play().catch(() => undefined); } };
  const v = result?.video ?? meta;
  const answer = result && shown(result);
  // Only clear segments count, so that a single doubtful window does not announce a second activity.
  const found = [...new Set((result?.segments ?? []).filter(s => !s.still && s.confidence >= .6).map(s => shown(s).label))];

  return (
    <>
      <PageTitle title="Video Analysis">
        Best results: one person, whole body visible, phone held sideways, one activity in 2 to 4 seconds. Up to {health?.limits.video_seconds ?? 120} seconds are accepted.
      </PageTitle>
      {error && <div className="mb-4"><Notice tone="bad">{error}</Notice></div>}
      <input ref={picker} id="file" type="file" accept={`video/*,${FORMATS.join(",")}`} className="sr-only" aria-label="Choose a video file" onChange={e => choose(e.target.files?.[0])} />

      {!file ? (
        <label htmlFor="file" role="button"
          onDragOver={e => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)}
          onDrop={e => { e.preventDefault(); setDragging(false); choose(e.dataTransfer.files[0]); }}
          className={`grid min-h-80 place-content-center justify-items-center gap-3 rounded-2xl border-2 border-dashed p-8 text-center transition-colors ${dragging ? "border-accent bg-accent/10" : "border-line bg-card hover:border-soft/60"}`}>
          <UploadCloud size={48} className="text-accent" aria-hidden />
          <b className="text-lg">Drop a video here, or click to choose one</b>
          <span className="text-sm text-soft">MP4, MOV, AVI or WebM, up to {health?.limits.upload_mb ?? 300} MB. The file is deleted from the server after the analysis.</span>
        </label>
      ) : (
        <div className="grid items-start gap-4 lg:grid-cols-[1.3fr_1fr]">
          <Card className="!p-3">
            <div className="grid aspect-video place-items-center overflow-hidden rounded-xl bg-black">
              {url && !previewFailed && (
                <video key={url} ref={player} src={url} controls playsInline muted className="size-full object-contain"
                  onLoadedMetadata={e => { const x = e.currentTarget; if (x.videoWidth && Number.isFinite(x.duration)) setMeta({ duration: x.duration, width: x.videoWidth, height: x.videoHeight }); else if (!x.videoWidth) setPreviewFailed(true); }}
                  onError={() => setPreviewFailed(true)} />
              )}
              {previewFailed && <p className="max-w-sm p-6 text-center text-soft"><FileVideo size={40} className="mx-auto mb-3" aria-hidden />This browser cannot play the format (common for AVI). The analysis works anyway.</p>}
            </div>
            <dl className="mt-3 grid grid-cols-2 gap-3 px-1 text-sm sm:grid-cols-4">
              {[["File", file.name], ["Size", size(file.size)], ["Duration", v ? time(v.duration) : "–"], ["Resolution", v ? `${v.width} × ${v.height}` : "–"]].map(([k, x]) =>
                <div key={k} className="min-w-0"><dt className="text-soft">{k}</dt><dd className="truncate font-medium" title={x}>{x}</dd></div>)}
            </dl>
            <div className="mt-4 flex flex-wrap gap-3">
              {progress
                ? <Button kind="quiet" icon={X} onClick={() => job.current?.cancel()}>Cancel</Button>
                : <Button icon={Sparkles} onClick={analyse} disabled={health?.status !== "ready"}>{health?.status === "loading" ? "Model is loading…" : result ? "Analyze Again" : "Analyze Video"}</Button>}
              <Button kind="quiet" icon={RotateCcw} onClick={() => choose(null)} disabled={!!progress}>Choose another video</Button>
            </div>
          </Card>

          <Card>
            <h2 className="text-sm text-soft">{found.length > 1 ? "Predicted activity, whole video on average" : "Predicted activity"}</h2>
            <div aria-live="polite" className="min-h-32 pt-2">
              {progress ? (
                <><p className="text-2xl font-semibold">Analyzing…</p><p className="mb-3 mt-1 text-sm text-soft">{progress.stage}</p><Bar value={progress.value} color="#338ced" className="h-3" /></>
              ) : result && answer ? (
                <>
                  <p className="flex items-center gap-3 text-4xl font-bold tracking-tight"><answer.icon size={38} color={answer.color} aria-hidden />{answer.label}</p>
                  {result.still
                    ? <div className="mt-4"><Notice>Almost nothing moves in this video. Standing still is not one of the five activities, so the scores below have no meaning.</Notice></div>
                    : <><p className="mt-4 flex items-baseline justify-between"><span className="text-soft">Confidence</span><b className="tabular text-2xl">{percent(result.confidence)}</b></p>
                      <Bar value={result.confidence} color={answer.color} className="mt-2 h-3" />
                      {found.length > 1
                        ? <p className="mt-3 text-sm text-warn">Several activities were found: {found.join(", ")}. Look at the segments below.</p>
                        : result.confidence < .5 && <p className="mt-3 text-sm text-warn">Low confidence: the model is not sure about this video.</p>}</>}
                </>
              ) : <p className="text-2xl font-semibold text-soft">Not analyzed yet</p>}
            </div>
            <div className="mt-5 border-t border-line pt-5"><Scores prediction={result} /></div>
            {result && <p className="mt-5 text-xs leading-relaxed text-soft">
              {result.segments.length > 1 ? `Average of the segments with movement (${result.segments.length} segments in total).` : "The video was analyzed in one piece."} {result.video.frames} frames at {result.video.fps.toFixed(0)} fps, processed in {(result.processing_ms / 1000).toFixed(1)} s by {modelLabel(health)}.</p>}
          </Card>
        </div>
      )}

      {result && result.segments.length > 1 && (
        <Card title="Segments" className="mt-4">
          <p className="-mt-2 mb-4 text-sm text-soft">Segments overlap by half. Select one to play the video from there.</p>
          <ul className="space-y-1">
            {result.segments.map(s => {
              const a = shown(s), d = result.video.duration;
              return (
                <li key={s.start}>
                  <button onClick={() => seek(s.start)} className="grid w-full grid-cols-[6.5rem_1fr_3.5rem] items-center gap-3 rounded-lg px-2 py-2 text-left text-sm hover:bg-raised sm:grid-cols-[8rem_7.5rem_1fr_3.5rem]">
                    <span className="tabular text-soft">{time(s.start)} – {time(s.end)}</span>
                    <span className="flex items-center gap-2"><a.icon size={16} color={a.color} aria-hidden />{a.label}</span>
                    <span className="relative hidden h-2.5 rounded-full bg-raised sm:block"><i className="absolute inset-y-0 rounded-full" style={{ left: percent(s.start / d), width: percent((s.end - s.start) / d), background: a.color }} /></span>
                    <span className="tabular text-right">{s.still ? "–" : percent(s.confidence, 0)}</span>
                  </button>
                </li>
              );
            })}
          </ul>
        </Card>
      )}
    </>
  );
}
