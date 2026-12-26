import { Trash2 } from "lucide-react";
import { Button, Card, PageTitle } from "../components/ui";
import { percent, shown } from "../lib/activities";
import { clearHistory, useHistory } from "../lib/history";

export default function History() {
  const entries = useHistory();
  return (
    <>
      <PageTitle title="Recognition History">Kept in this browser tab only and removed when the tab is closed. Videos are never stored.</PageTitle>
      <Card title={`${entries.length} ${entries.length === 1 ? "entry" : "entries"}`} action={<Button kind="quiet" icon={Trash2} disabled={!entries.length} onClick={clearHistory}>Clear history</Button>}>
        {entries.length ? (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[640px] text-left text-sm">
              <thead className="text-soft"><tr>{["Date and time", "Input", "Source", "Activity", "Confidence", "Processing"].map(h => <th key={h} className="border-b border-line px-2 py-2.5 font-medium">{h}</th>)}</tr></thead>
              <tbody>
                {entries.map(e => {
                  const a = shown(e);
                  return (
                    <tr key={e.id} className="border-b border-line/60 last:border-0">
                      <td className="tabular whitespace-nowrap px-2 py-3">{new Date(e.time).toLocaleString()}</td>
                      <td className="whitespace-nowrap px-2">{e.source === "camera" ? "Camera" : "Uploaded video"}</td>
                      <td className="max-w-52 truncate px-2 text-soft" title={e.name}>{e.name}</td>
                      <td className="px-2"><span className="flex items-center gap-2 font-medium"><a.icon size={16} color={a.color} aria-hidden />{a.label}</span></td>
                      <td className="tabular px-2">{e.still ? "–" : percent(e.confidence)}</td>
                      <td className="tabular whitespace-nowrap px-2">{e.ms < 1000 ? `${Math.round(e.ms)} ms` : `${(e.ms / 1000).toFixed(1)} s`}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : <p className="py-12 text-center text-soft">No recognitions yet. <a href="#/live" className="text-accent hover:underline">Start the camera</a> or <a href="#/video" className="text-accent hover:underline">upload a video</a>.</p>}
      </Card>
    </>
  );
}
