import { ArrowRight, BrainCircuit, Crop, Film, Images, ListChecks, Percent, ScanLine } from "lucide-react";
import { useEffect, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Bar, Button, Card, Notice, PageTitle } from "../components/ui";
import { activity } from "../lib/activities";
import { getModelInfo, type Health, type ModelInfo } from "../lib/api";

const f3 = (v: number) => v.toFixed(3);
const RUNS: Record<string, string> = {
  r3d18_ft_last: "R3D-18, last stage fine-tuned", r3d18_ft_all: "R3D-18, all layers fine-tuned", r3d18_frozen: "R3D-18, new classifier only",
  cnn_lstm_ft_last: "CNN + LSTM, last CNN stage fine-tuned", cnn_lstm_ft_all: "CNN + LSTM, all layers fine-tuned",
  cnn_lstm_scratch: "CNN + LSTM, from scratch", small3d_scratch: "Small 3D CNN, from scratch",
};
const runName = (n: string) => {
  const [base, lr] = n.split("_lr");
  return (RUNS[base] ?? n) + (lr ? ` (learning rate ${lr})` : "");
};

export default function Model({ health }: { health: Health | null }) {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const ready = health?.status === "ready";
  useEffect(() => {
    if (!ready) return;
    setError(null);
    getModelInfo().then(setInfo, e => setError(e.message));
  }, [ready, attempt]);

  if (error) return <><PageTitle title="Model">Technical details of the project.</PageTitle><Notice tone="bad">{error}</Notice><Button className="mt-4" onClick={() => setAttempt(a => a + 1)}>Try again</Button></>;
  if (!info) return <><PageTitle title="Model">Technical details of the project.</PageTitle><p className="text-soft">Waiting for the model…</p></>;

  const [h, w] = info.input.resize;
  const steps = [
    { icon: Film, name: "Video input", text: "Camera or file" },
    { icon: Images, name: "Frame extraction", text: `${info.input.frames} frames, evenly spaced` },
    { icon: Crop, name: "Preprocessing", text: `Resize ${w}×${h}, crop ${info.input.crop}×${info.input.crop}, normalize` },
    { icon: ScanLine, name: "Feature extraction", text: info.architecture === "CNN + LSTM" ? "2D CNN per frame" : "3D convolutions over space and time" },
    { icon: BrainCircuit, name: "Trained model", text: `${info.architecture}, ${(info.parameters / 1e6).toFixed(1)} M weights` },
    { icon: ListChecks, name: "Classification", text: "Five class scores" },
    { icon: Percent, name: "Result", text: "Activity and confidence" },
  ];
  const facts: [string, string][] = [
    ["Architecture", info.architecture], ["Weights", `${(info.parameters / 1e6).toFixed(1)} million`],
    ["Trained on this dataset", info.trainable_parameters ? `${(info.trainable_parameters / 1e6).toFixed(1)} million weights` : "–"],
    ["Pretraining", info.architecture === "R3D-18" ? "Kinetics-400" : info.architecture === "CNN + LSTM" ? "ImageNet" : "None"],
    ["Optimizer", info.training.optimizer], ["Learning rate (new / pretrained layers)", `${info.training.learning_rate} / ${info.training.backbone_learning_rate ?? "–"}`],
    ["Batch size", String(info.training.batch_size)], ["Epochs (best / run)", `${info.training.best_epoch} / ${info.training.epochs}`],
  ];

  return (
    <>
      <PageTitle title="Model">
        Research question: do networks that learn from video recognize activities better than traditional models on handcrafted motion features?
      </PageTitle>

      <Card title="From video to prediction">
        <ol className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7">
          {steps.map((s, i) => (
            <li key={s.name} className="relative rounded-xl bg-raised p-4">
              <s.icon size={22} className={i === 4 ? "text-warn" : "text-accent"} aria-hidden />
              <b className="mt-3 block text-sm">{s.name}</b><span className="mt-1 block text-xs leading-relaxed text-soft">{s.text}</span>
              {i < steps.length - 1 && <ArrowRight size={16} className="absolute right-3 top-4 text-soft" aria-hidden />}
            </li>
          ))}
        </ol>
      </Card>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Card title="Selected model">
          <p className="-mt-2 mb-4 break-words text-sm text-soft">{runName(info.run)}. Chosen by its macro F1 on the validation films.</p>
          <dl className="divide-y divide-line text-sm">
            {facts.map(([k, v]) => <div key={k} className="flex justify-between gap-4 py-2"><dt className="text-soft">{k}</dt><dd className="text-right font-medium">{v}</dd></div>)}
          </dl>
        </Card>
        <Card title="Dataset: HMDB51, five classes">
          <p className="-mt-2 mb-4 text-sm leading-relaxed text-soft">Short clips from films and web videos, official split 1. Clips of one film never appear in both training and validation.</p>
          <dl className="mb-5 grid grid-cols-3 gap-3 text-center">
            {[["Training", info.dataset.train], ["Test", info.dataset.test], ["Classes", info.classes.length]].map(([k, v]) =>
              <div key={k} className="rounded-xl bg-raised p-3"><dd className="text-2xl font-bold">{v}</dd><dt className="text-xs text-soft">{k}</dt></div>)}
          </dl>
          <ul className="space-y-2 text-sm">
            {info.classes.map(c => { const a = activity(c); return <li key={c} className="flex items-center gap-2.5"><a.icon size={17} color={a.color} aria-hidden />{a.label}<span className="ml-auto text-soft">{info.dataset.per_class_train} training, {info.dataset.per_class_test} test clips</span></li>; })}
          </ul>
        </Card>
      </div>

      {info.test ? <TestResults info={info} /> : (
        <div className="mt-4"><Notice tone="info">The final evaluation on the 150 test clips has not been run yet. Until then, only validation results are shown. They were used to choose the model, so they are slightly optimistic.</Notice></div>
      )}

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Card title="Networks on the validation films">
          <ResultList rows={info.networks.map(n => ({ name: runName(n.name), value: n.macro_f1, active: n.active, color: n.pretrained ? "#338ced" : "#e76624" }))} />
          <p className="mt-4 flex flex-wrap gap-x-4 gap-y-1 text-xs text-soft"><Key color="#338ced">pretrained</Key><Key color="#e76624">from scratch</Key><span>Macro F1, one validation fold. Chance: 0.200.</span></p>
        </Card>
        <Card title="Cross-validation on the training films">
          <ResultList rows={[
            ...(info.frozen_lstm ? [{ name: "Frozen CNN + LSTM (frames)", value: info.frozen_lstm.macro_f1, color: "#338ced" }] : []),
            ...[...info.traditional].sort((a, b) => b.macro_f1 - a.macro_f1).map(m => ({ name: `${m.model} (optical flow)`, value: m.macro_f1, color: "#00a888" })),
          ]} />
          <p className="mt-4 flex flex-wrap gap-x-4 gap-y-1 text-xs text-soft"><Key color="#338ced">deep learning</Key><Key color="#00a888">traditional</Key><span>Macro F1, mean of five film-grouped folds. Not directly comparable with the single fold on the left.</span></p>
        </Card>
        <Curve title="Loss during training" info={info} keys={["train_loss", "val_loss"]} />
        <Curve title="Accuracy during training" info={info} keys={["train_accuracy", "val_accuracy"]} />
      </div>

      <Card title="What to keep in mind" className="mt-4">
        <ul className="list-disc space-y-2 pl-5 text-sm leading-relaxed text-soft">
          <li>The model knows five activities only. Anything else, such as standing or waving, is still assigned to one of them. Scenes without movement are detected separately.</li>
          <li>Confidence compares the five classes with each other. A wrong answer can have a high confidence.</li>
          <li>It learned from {info.dataset.train} clips, mostly from films, so home videos can be harder. It is a research prototype, not a safety system for fall detection.</li>
        </ul>
      </Card>
    </>
  );
}

const Key = ({ color, children }: { color: string; children: string }) => <span className="flex items-center gap-1.5"><i className="size-2.5 rounded-sm" style={{ background: color }} />{children}</span>;

const ResultList = ({ rows }: { rows: { name: string; value: number; color: string; active?: boolean }[] }) => (
  <ul className="space-y-3">
    {rows.map(r => (
      <li key={r.name} className="text-sm">
        <span className="mb-1 flex justify-between gap-3"><span className={r.active ? "font-semibold" : ""}>{r.name}{r.active && <em className="ml-2 rounded-md bg-accent/20 px-1.5 py-0.5 text-xs not-italic text-accent">in use</em>}</span><b className="tabular">{f3(r.value)}</b></span>
        <Bar value={r.value} color={r.color} />
      </li>
    ))}
  </ul>
);

const Curve = ({ title, info, keys }: { title: string; info: ModelInfo; keys: [string, string] }) => (
  <Card title={title}>
    <ResponsiveContainer width="100%" height={230}>
      <LineChart data={info.history} margin={{ left: 0, right: 8, top: 4 }}>
        <CartesianGrid vertical={false} stroke="#26303b" />
        <XAxis dataKey="epoch" tick={{ fill: "#a3afbb", fontSize: 12 }} axisLine={false} tickLine={false} />
        <YAxis width={36} tick={{ fill: "#a3afbb", fontSize: 12 }} axisLine={false} tickLine={false} />
        <Tooltip contentStyle={{ background: "#1b232c", border: "1px solid #26303b", borderRadius: 10 }} labelFormatter={v => `Epoch ${v}`} formatter={(v, n) => [f3(Number(v)), n]} />
        <ReferenceLine x={info.training.best_epoch} stroke="#a3afbb" strokeDasharray="4 4" />
        <Line name="Training" dataKey={keys[0]} stroke="#338ced" strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line name="Validation" dataKey={keys[1]} stroke="#e76624" strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
    <p className="mt-2 flex flex-wrap gap-4 text-xs text-soft"><Key color="#338ced">training</Key><Key color="#e76624">validation</Key><span>Dashed line: epoch in use</span></p>
  </Card>
);

function TestResults({ info }: { info: ModelInfo }) {
  const t = info.test!;
  return (
    <>
      <Card title="Results on the 150 test clips" className="mt-4">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[720px] text-sm">
            <thead className="text-soft"><tr>{["Model", "Accuracy", "Precision", "Recall", "Macro F1", "Fall recall", "Macro F1, three runs", "Time per clip"].map((h, i) => <th key={h} className={`border-b border-line px-2 py-2.5 font-medium ${i ? "text-right" : "text-left"}`}>{h}</th>)}</tr></thead>
            <tbody>
              {t.models.map(m => (
                <tr key={m.model} className={`border-b border-line/60 last:border-0 ${m.model === info.name ? "bg-accent/10 font-semibold" : ""}`}>
                  <td className="px-2 py-3">{m.model}</td>
                  {[m.accuracy, m.macro_precision, m.macro_recall, m.macro_f1, m.fall_recall].map((v, i) => <td key={i} className="tabular px-2 text-right">{f3(v)}</td>)}
                  <td className="tabular px-2 text-right">{f3(m.macro_f1_seed_mean)} ± {f3(m.macro_f1_seed_std)}</td>
                  <td className="tabular px-2 text-right">{Math.round(m.latency_ms)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-soft">Highlighted: the model used by this website. It was chosen on validation data, not on these results.</p>
      </Card>
      {t.confusion && (
        <Card title="Confusion matrix of the model in use" className="mt-4">
          <div className="overflow-x-auto">
            <table className="text-center text-sm">
              <thead><tr><th className="p-2 text-left text-xs font-normal text-soft">True ↓ / Predicted →</th>{info.classes.map(c => <th key={c} className="p-2 font-medium">{activity(c).label}</th>)}</tr></thead>
              <tbody>{t.confusion.map((row, i) => <tr key={i}><th className="p-2 text-left font-medium">{activity(info.classes[i]).label}</th>
                {row.map((v, j) => <td key={j} className="tabular size-16 rounded-lg border-2 border-card" style={{ background: `rgb(51 140 237 / ${.06 + .74 * v / info.dataset.per_class_test})` }}>{v}</td>)}</tr>)}</tbody>
            </table>
          </div>
        </Card>
      )}
    </>
  );
}
