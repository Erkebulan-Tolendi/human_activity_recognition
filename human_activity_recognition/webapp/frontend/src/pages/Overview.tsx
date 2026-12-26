import { ArrowRight, Camera, Film } from "lucide-react";
import { Bar as ChartBar, BarChart, Cell, LabelList, ResponsiveContainer, XAxis, YAxis } from "recharts";
import { HistoryList } from "../components/HistoryList";
import { Card, PageTitle } from "../components/ui";
import { ACTIVITIES, activity } from "../lib/activities";
import { modelLabel, type Health } from "../lib/api";
import { useHistory } from "../lib/history";

export default function Overview({ health }: { health: Health | null }) {
  const history = useHistory();
  const recognised = history.filter(e => !e.still);
  const counts = Object.keys(ACTIVITIES).map(k => ({ name: activity(k).label, color: activity(k).color, count: recognised.filter(e => e.activity === k).length }));
  const facts = [
    ["Model", health?.status === "ready" ? modelLabel(health) : health?.status === "error" ? "Not available" : "Loading…"],
    ["Runs on", { mps: "Apple GPU", cuda: "NVIDIA GPU", cpu: "CPU" }[health?.device ?? ""] ?? "–"],
    ["Time per prediction", health?.warm_inference_ms ? `${Math.round(health.warm_inference_ms)} ms` : "–"],
    ["Analyses this session", String(history.length)],
  ];
  return (
    <>
      <PageTitle title="Human Activity Recognition System">
        A neural network watches a short video and decides which of five activities a person is doing. Use the camera or a video file.
      </PageTitle>

      <div className="grid gap-4 md:grid-cols-2">
        <Mode href="#/live" icon={Camera} title="Live Recognition" text="Start the camera and move. The answer updates while you act." />
        <Mode href="#/video" icon={Film} title="Video Analysis" text="Upload MP4, MOV, AVI or WebM. Longer videos are analyzed in segments." />
      </div>

      <dl className="mt-4 grid grid-cols-2 gap-px overflow-hidden rounded-2xl border border-line bg-line lg:grid-cols-4">
        {facts.map(([k, v]) => (
          <div key={k} className="min-w-0 bg-card p-5">
            <dt className="text-sm text-soft">{k}</dt>
            <dd className="mt-1 break-words text-lg font-semibold">{v}</dd>
          </div>
        ))}
      </dl>

      <h2 className="mb-3 mt-8 font-semibold">Five supported activities</h2>
      <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
        {Object.values(ACTIVITIES).map(a => (
          <li key={a.label} className="rounded-2xl border border-line bg-card p-4">
            <a.icon size={26} color={a.color} aria-hidden />
            <p className="mt-3 font-semibold">{a.label}</p>
            <p className="mt-0.5 text-sm text-soft">{a.hint}</p>
          </li>
        ))}
      </ul>

      <div className="mt-8 grid gap-4 lg:grid-cols-2">
        <Card title="Activity distribution">
          {recognised.length ? (
            <div role="img" aria-label={counts.map(c => `${c.name}: ${c.count}`).join(", ")}>
              <ResponsiveContainer width="100%" height={230}>
                <BarChart data={counts} layout="vertical" margin={{ left: 0, right: 32 }}>
                  <XAxis type="number" hide allowDecimals={false} />
                  <YAxis type="category" dataKey="name" width={72} axisLine={false} tickLine={false} tick={{ fill: "#a3afbb", fontSize: 13 }} />
                  <ChartBar dataKey="count" barSize={18} radius={[0, 4, 4, 0]} isAnimationActive={false}>
                    {counts.map(c => <Cell key={c.name} fill={c.color} />)}
                    <LabelList dataKey="count" position="right" fill="#e8edf2" fontSize={13} />
                  </ChartBar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : <p className="py-10 text-center text-soft">Recognised activities will be counted here.</p>}
        </Card>
        <Card title="Recent recognitions" action={history.length > 0 && <a href="#/history" className="text-sm text-accent hover:underline">Show all</a>}>
          {history.length ? <HistoryList entries={history.slice(0, 5)} /> : <p className="py-10 text-center text-soft">Nothing yet. Start the camera or upload a video.</p>}
        </Card>
      </div>
    </>
  );
}

const Mode = ({ href, icon: Icon, title, text }: { href: string; icon: typeof Camera; title: string; text: string }) => (
  <a href={href} className="group flex items-center gap-4 rounded-2xl border border-line bg-gradient-to-br from-raised to-card p-5 transition-colors hover:border-accent">
    <span className="grid size-14 shrink-0 place-items-center rounded-2xl bg-accent/15 text-accent"><Icon size={28} aria-hidden /></span>
    <span className="flex-1"><b className="text-lg">{title}</b><span className="mt-0.5 block text-sm text-soft">{text}</span></span>
    <ArrowRight className="shrink-0 text-soft transition-transform group-hover:translate-x-1 group-hover:text-accent" aria-hidden />
  </a>
);
