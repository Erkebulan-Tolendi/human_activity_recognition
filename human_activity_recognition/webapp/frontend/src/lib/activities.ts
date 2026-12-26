import { Armchair, ArrowUpFromLine, Footprints, PersonStanding, TriangleAlert, Wind, type LucideIcon } from "lucide-react";

export interface Activity { label: string; color: string; icon: LucideIcon; hint: string }

export const ACTIVITIES: Record<string, Activity> = {
  walk: { label: "Walking", color: "#338ced", icon: Footprints, hint: "Moving on foot at normal speed" },
  run: { label: "Running", color: "#e76624", icon: Wind, hint: "Moving fast on foot" },
  sit: { label: "Sitting", color: "#00a888", icon: Armchair, hint: "Sitting down from standing" },
  jump: { label: "Jumping", color: "#d28e05", icon: ArrowUpFromLine, hint: "Leaving the ground" },
  fall_floor: { label: "Falling", color: "#e24d8b", icon: TriangleAlert, hint: "Falling to the floor" },
};

const STILL: Activity = { label: "No movement", color: "#8b97a3", icon: PersonStanding, hint: "" };

export const activity = (name: string): Activity => ACTIVITIES[name] ?? { ...STILL, label: name };
/** What is shown as the answer: a still scene has no matching class. */
export const shown = (r: { activity: string; still: boolean }): Activity => (r.still ? STILL : activity(r.activity));
export const percent = (v: number, digits = 1) => `${(100 * v).toFixed(digits)}%`;
