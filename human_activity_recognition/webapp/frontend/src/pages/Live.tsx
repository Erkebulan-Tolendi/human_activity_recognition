import { CameraOff, Play, Square } from "lucide-react";
import { useMemo } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { HistoryList } from "../components/HistoryList";
import { Bar, Button, Card, Notice, PageTitle, Scores } from "../components/ui";
import { ACTIVITIES, activity, percent, shown } from "../lib/activities";
import type { Health } from "../lib/api";
import { useHistory } from "../lib/history";
import { useLive } from "../lib/live";

const STATUS = { idle: ["Camera off", "bg-soft"], starting: ["Connecting", "bg-warn"], buffering: ["Collecting frames", "bg-warn"], active: ["Recognizing", "bg-good"], error: ["Stopped", "bg-bad"] };

export default function Live({ health }: { health: Health | null }) {
  const live = useLive();
  const recent = useHistory().filter(e => e.source === "camera").slice(0, 5);
  const running = live.status !== "idle" && live.status !== "error";
  const p = live.current, a = p && shown(p);
  const chart = useMemo(() => {
    const now = live.timeline.at(-1)?.at ?? 0;
    return live.timeline.map(t => ({ t: (t.at - now) / 1000, ...t.scores }));
  }, [live.timeline]);
  const [label, dot] = STATUS[live.status];

  return (
    <>
      <PageTitle title="Live Recognition">
        The network always looks at the last {health?.limits.window_seconds ?? 2.5} seconds, so an answer follows an action with a short delay.
      </PageTitle>
      {live.error && <div className="mb-4"><Notice tone="bad">{live.error}</Notice></div>}

      <div className="grid gap-4 lg:grid-cols-[1.45fr_1fr]">
        <Card className="!p-3">
          <div className="relative aspect-[4/3] overflow-hidden rounded-xl bg-black">
            <video ref={live.video} playsInline muted className="size-full object-contain" aria-label="Camera picture" />
            {!running && (
              <div className="absolute inset-0 grid place-content-center justify-items-center gap-3 p-6 text-center text-soft">
                <CameraOff size={40} aria-hidden />
                <p>Place the camera so that your whole body is visible, then press Start Camera.</p>
              </div>
            )}
            <span className="absolute left-3 top-3 flex items-center gap-2 rounded-full bg-black/70 px-3 py-1.5 text-xs font-medium"><i className={`size-2 rounded-full ${dot}`} />{label}</span>
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-3">
            {running
              ? <Button kind="danger" icon={Square} onClick={live.stop}>Stop Camera</Button>
              : <Button icon={Play} onClick={() => live.start(live.camera || undefined)} disabled={health?.status !== "ready"}>{health?.status === "loading" ? "Model is loading…" : "Start Camera"}</Button>}
            {live.cameras.length > 1 && (
              <label className="flex min-w-0 flex-1 items-center gap-2 text-sm text-soft">Camera
                <select value={live.camera} onChange={e => live.start(e.target.value)} className="min-w-0 flex-1 rounded-xl border border-line bg-raised px-3 py-2.5 text-ink">
                  {live.cameras.map((c, i) => <option key={c.deviceId} value={c.deviceId}>{c.label || `Camera ${i + 1}`}</option>)}
                </select>
              </label>
            )}
            {p && <span className="tabular ml-auto text-xs text-soft">{Math.round(p.inference_ms)} ms per prediction, {p.camera_fps.toFixed(0)} frames/s sent</span>}
          </div>
        </Card>

        <Card>
          <h2 className="text-sm text-soft">Predicted activity</h2>
          <div className="min-h-36 pt-2" aria-live="polite">
            {p && a ? (
              <>
                <p className="flex items-center gap-3 text-4xl font-bold tracking-tight"><a.icon size={38} color={a.color} aria-hidden />{a.label}</p>
                {p.still
                  ? <p className="mt-4 text-sm leading-relaxed text-soft">Almost nothing moves. Standing still is not one of the five activities, so the scores below have no meaning now.</p>
                  : <><p className="mt-4 flex items-baseline justify-between"><span className="text-soft">Confidence</span><b className="tabular text-2xl">{percent(p.confidence)}</b></p>
                    <Bar value={p.confidence} color={a.color} className="mt-2 h-3" /></>}
              </>
            ) : running ? (
              <><p className="text-2xl font-semibold">Watching…</p><p className="mb-3 mt-1 text-sm text-soft">Collecting the first seconds of video.</p><Bar value={live.buffer} color="#338ced" /></>
            ) : <p className="text-2xl font-semibold text-soft">No prediction yet</p>}
          </div>
          <div className={`mt-5 border-t border-line pt-5 transition-opacity ${p?.still ? "opacity-50" : ""}`}><Scores prediction={p} /></div>
          <p className="mt-4 text-xs leading-relaxed text-soft">Shown scores are the average of the last three predictions.</p>
        </Card>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-[1.45fr_1fr]">
        <Card title="Recognition timeline, last 60 seconds">
          {chart.length > 1 ? (
            <>
              <ResponsiveContainer width="100%" height={220}>
                <LineChart data={chart} margin={{ left: 0, right: 8, top: 4 }}>
                  <CartesianGrid vertical={false} stroke="#26303b" />
                  <XAxis dataKey="t" type="number" domain={[-60, 0]} ticks={[-60, -45, -30, -15, 0]} tickFormatter={v => (v === 0 ? "now" : `${Math.round(v)} s`)} tick={{ fill: "#a3afbb", fontSize: 12 }} axisLine={false} tickLine={false} />
                  <YAxis domain={[0, 1]} ticks={[0, .5, 1]} tickFormatter={v => percent(v, 0)} width={44} tick={{ fill: "#a3afbb", fontSize: 12 }} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={{ background: "#1b232c", border: "1px solid #26303b", borderRadius: 10 }} labelFormatter={v => `${Number(v).toFixed(1)} s`} formatter={(v, n) => [percent(Number(v)), activity(String(n)).label]} />
                  {Object.entries(ACTIVITIES).map(([k, x]) => <Line key={k} dataKey={k} stroke={x.color} strokeWidth={2} dot={false} isAnimationActive={false} />)}
                </LineChart>
              </ResponsiveContainer>
              <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-soft">
                {Object.values(ACTIVITIES).map(x => <li key={x.label} className="flex items-center gap-1.5"><i className="h-0.5 w-4" style={{ background: x.color }} />{x.label}</li>)}
              </ul>
            </>
          ) : <p className="py-16 text-center text-soft">The scores of all five activities will be drawn here.</p>}
        </Card>
        <Card title="Recent predictions">
          {recent.length ? <HistoryList entries={recent} /> : <p className="py-10 text-center text-soft">An activity is listed once it has been stable for two updates.</p>}
        </Card>
      </div>
    </>
  );
}
