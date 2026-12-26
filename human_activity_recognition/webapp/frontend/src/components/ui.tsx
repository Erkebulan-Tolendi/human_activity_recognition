import type { LucideIcon } from "lucide-react";
import type { ReactNode } from "react";
import { ACTIVITIES, activity, percent } from "../lib/activities";
import type { Prediction } from "../lib/api";

export const Card = ({ title, action, children, className = "" }: { title?: string; action?: ReactNode; children: ReactNode; className?: string }) => (
  <section className={`rounded-2xl border border-line bg-card p-5 ${className}`}>
    {title && <div className="mb-4 flex items-center justify-between gap-3"><h2 className="font-semibold">{title}</h2>{action}</div>}
    {children}
  </section>
);

export const PageTitle = ({ title, children }: { title: string; children: ReactNode }) => (
  <header className="mb-6">
    <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">{title}</h1>
    <p className="mt-1.5 max-w-2xl text-soft">{children}</p>
  </header>
);

const BUTTON = {
  primary: "bg-accent text-[#04101d] hover:bg-[#5aa3f3]",
  quiet: "border border-line bg-raised text-ink hover:border-soft/60",
  danger: "bg-bad text-[#2a0606] hover:bg-[#f78e8c]",
};
export const Button = ({ kind = "primary", icon: Icon, children, ...rest }: { kind?: keyof typeof BUTTON; icon?: LucideIcon } & React.ButtonHTMLAttributes<HTMLButtonElement>) => (
  <button {...rest} className={`inline-flex items-center justify-center gap-2 rounded-xl px-4 py-2.5 font-semibold transition-colors disabled:opacity-45 ${BUTTON[kind]} ${rest.className ?? ""}`}>
    {Icon && <Icon size={18} aria-hidden />}{children}
  </button>
);

export const Notice = ({ tone = "warn", children }: { tone?: "warn" | "bad" | "info"; children: ReactNode }) => {
  const color = { warn: "border-warn/40 bg-warn/10", bad: "border-bad/40 bg-bad/10", info: "border-accent/40 bg-accent/10" }[tone];
  return <div role={tone === "bad" ? "alert" : "status"} className={`rounded-xl border px-4 py-3 text-sm leading-relaxed ${color}`}>{children}</div>;
};

export const Bar = ({ value, color, className = "h-2" }: { value: number; color: string; className?: string }) => (
  <div className={`overflow-hidden rounded-full bg-raised ${className}`}>
    <div className="h-full rounded-full transition-[width] duration-300" style={{ width: percent(Math.min(1, Math.max(0, value))), background: color }} />
  </div>
);

/** All five scores, always in the same order so that the bars do not jump around. */
export const Scores = ({ prediction }: { prediction: Prediction | null }) => (
  <ul className="space-y-3">
    {Object.keys(ACTIVITIES).map(key => {
      const a = activity(key), v = prediction?.scores[key] ?? 0, Icon = a.icon;
      return (
        <li key={key} className="grid grid-cols-[6.5rem_1fr_3.5rem] items-center gap-3 text-sm">
          <span className="flex items-center gap-2"><Icon size={16} color={a.color} aria-hidden />{a.label}</span>
          <Bar value={v} color={a.color} />
          <span className="tabular text-right text-soft">{prediction ? percent(v) : "–"}</span>
        </li>
      );
    })}
  </ul>
);
