import { useSyncExternalStore } from "react";

export interface Entry {
  id: string; time: number; source: "camera" | "video"; name: string;
  activity: string; still: boolean; confidence: number; ms: number;
}

const KEY = "human-ai-history";
const listeners = new Set<() => void>();
let entries: Entry[] = [];
try { entries = JSON.parse(sessionStorage.getItem(KEY) ?? "[]"); } catch { /* private mode: keep in memory */ }

function update(next: Entry[]) {
  entries = next.slice(0, 300);
  try { sessionStorage.setItem(KEY, JSON.stringify(entries)); } catch { /* see above */ }
  listeners.forEach(l => l());
}

// crypto.randomUUID only exists on secure pages, so a counter is used.
let counter = 0;
export const addEntry = (e: Omit<Entry, "id" | "time">) =>
  update([{ ...e, id: `${Date.now()}-${counter++}`, time: Date.now() }, ...entries]);
export const clearHistory = () => update([]);
export const useHistory = () =>
  useSyncExternalStore(l => { listeners.add(l); return () => { listeners.delete(l); }; }, () => entries);
