import { Activity, Camera, Cpu, Film, History as HistoryIcon, LayoutDashboard } from "lucide-react";
import { lazy, Suspense, useEffect, useState } from "react";
import { modelLabel, OFFLINE, useHealth } from "./lib/api";
import { Notice } from "./components/ui";

const PAGES = [
  { path: "", label: "Overview", icon: LayoutDashboard, view: lazy(() => import("./pages/Overview")) },
  { path: "live", label: "Live Recognition", short: "Live", icon: Camera, view: lazy(() => import("./pages/Live")) },
  { path: "video", label: "Video Analysis", short: "Video", icon: Film, view: lazy(() => import("./pages/Video")) },
  { path: "model", label: "Model", icon: Cpu, view: lazy(() => import("./pages/Model")) },
  { path: "history", label: "History", icon: HistoryIcon, view: lazy(() => import("./pages/History")) },
];
const route = () => location.hash.replace(/^#\/?/, "");

export default function App() {
  const [path, setPath] = useState(route);
  const { health, offline } = useHealth();
  useEffect(() => {
    const change = () => { setPath(route()); window.scrollTo(0, 0); };
    addEventListener("hashchange", change);
    return () => removeEventListener("hashchange", change);
  }, []);
  const page = PAGES.find(p => p.path === path) ?? PAGES[0];
  const View = page.view;
  const state = offline ? ["Server offline", "bg-bad"] : !health || health.status === "loading" ? ["Loading model", "bg-warn animate-pulse"]
    : health.status === "error" ? ["Model error", "bg-bad"] : ["Model ready", "bg-good"];

  return (
    <div className="min-h-dvh lg:pl-64">
      <aside className="fixed inset-y-0 left-0 z-20 hidden w-64 flex-col border-r border-line bg-card/60 p-4 lg:flex">
        <Brand />
        <nav className="mt-8 space-y-1" aria-label="Pages">
          {PAGES.map(p => <NavLink key={p.path} page={p} active={p === page} />)}
        </nav>
        <Status text={state[0]} dot={state[1]} detail={modelLabel(health)} />
      </aside>
      <header className="flex items-center justify-between border-b border-line px-4 py-3 lg:hidden">
        <Brand />
        <span className="flex items-center gap-2 text-xs text-soft"><i className={`size-2 rounded-full ${state[1]}`} />{state[0]}</span>
      </header>
      <main className="mx-auto max-w-6xl px-4 pb-28 pt-6 sm:px-8 lg:pb-12 lg:pt-10">
        {offline && <div className="mb-6"><Notice tone="bad">{OFFLINE}</Notice></div>}
        {health?.status === "error" && <div className="mb-6"><Notice tone="bad">The model could not be loaded: {health.error}</Notice></div>}
        <Suspense fallback={<p className="text-soft">Loading page…</p>}><View health={health} /></Suspense>
      </main>
      <nav aria-label="Pages" className="fixed inset-x-0 bottom-0 z-20 grid grid-cols-5 border-t border-line bg-card pb-[env(safe-area-inset-bottom)] lg:hidden">
        {PAGES.map(p => (
          <a key={p.path} href={`#/${p.path}`} aria-current={p === page ? "page" : undefined}
            className={`flex flex-col items-center gap-1 py-2.5 text-xs ${p === page ? "text-accent" : "text-soft"}`}>
            <p.icon size={20} aria-hidden />{p.short ?? p.label}
          </a>
        ))}
      </nav>
    </div>
  );
}

const Brand = () => (
  <a href="#/" className="flex items-center gap-3 px-2">
    <span className="grid size-10 place-items-center rounded-xl bg-accent text-[#04101d]"><Activity size={22} aria-hidden /></span>
    <span><b className="block leading-tight tracking-wide">HUMAN AI</b><span className="text-xs text-soft">Activity Recognition</span></span>
  </a>
);

const NavLink = ({ page, active }: { page: (typeof PAGES)[number]; active: boolean }) => (
  <a href={`#/${page.path}`} aria-current={active ? "page" : undefined}
    className={`flex items-center gap-3 rounded-xl px-3 py-2.5 font-medium transition-colors ${active ? "bg-raised text-ink" : "text-soft hover:text-ink"}`}>
    <page.icon size={19} className={active ? "text-accent" : ""} aria-hidden />{page.label}
  </a>
);

const Status = ({ text, dot, detail }: { text: string; dot: string; detail: string }) => (
  <div className="mt-auto rounded-xl border border-line bg-bg/60 p-3">
    <p className="flex items-center gap-2 text-sm font-medium"><i className={`size-2 rounded-full ${dot}`} />{text}</p>
    {detail && <p className="mt-1 truncate text-xs text-soft" title={detail}>{detail}</p>}
  </div>
);
