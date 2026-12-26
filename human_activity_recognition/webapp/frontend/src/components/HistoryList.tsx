import { Camera, Film } from "lucide-react";
import { percent, shown } from "../lib/activities";
import type { Entry } from "../lib/history";

export const HistoryList = ({ entries }: { entries: Entry[] }) => (
  <ul className="divide-y divide-line">
    {entries.map(e => {
      const a = shown(e), Source = e.source === "camera" ? Camera : Film;
      return (
        <li key={e.id} className="flex items-center gap-3 py-2.5 first:pt-0 last:pb-0">
          <a.icon size={20} color={a.color} className="shrink-0" aria-hidden />
          <span className="min-w-0 flex-1">
            <b className="block font-medium">{a.label}</b>
            <span className="flex items-center gap-1.5 text-xs text-soft"><Source size={12} className="shrink-0" aria-hidden /><span className="truncate">{e.name}</span></span>
          </span>
          <span className="tabular text-right text-sm">{e.still ? "–" : percent(e.confidence)}
            <time className="block text-xs text-soft">{new Date(e.time).toLocaleTimeString()}</time></span>
        </li>
      );
    })}
  </ul>
);
