// Subtitle cues and SRT / WebVTT writers. Cues come from /api/subtitles and can be edited in the
// browser, so the files are written here from the current (edited) cues.

export interface Cue {
  start: number;
  end: number;
  text: string;
}

export type SubtitleEvent =
  | { type: "info"; duration: number; regions: number; model: string; device: string }
  | { type: "progress"; done: number; total: number }
  | { type: "result"; seconds: number; cues: Cue[] }
  | { type: "error"; detail: string };

function clock(seconds: number, sep: string): string {
  let ms = Math.round(seconds * 1000);
  const h = Math.floor(ms / 3_600_000);
  ms -= h * 3_600_000;
  const m = Math.floor(ms / 60_000);
  ms -= m * 60_000;
  const s = Math.floor(ms / 1000);
  ms -= s * 1000;
  const pad = (n: number, w = 2) => String(n).padStart(w, "0");
  return `${pad(h)}:${pad(m)}:${pad(s)}${sep}${pad(ms, 3)}`;
}

/** Short clock for the list: m:ss.s */
export function shortClock(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = seconds - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
}

export function toSrt(cues: Cue[]): string {
  return cues
    .map((c, i) => `${i + 1}\n${clock(c.start, ",")} --> ${clock(c.end, ",")}\n${c.text}\n`)
    .join("\n");
}

export function toVtt(cues: Cue[]): string {
  return "WEBVTT\n\n" + cues.map((c) => `${clock(c.start, ".")} --> ${clock(c.end, ".")}\n${c.text}\n`).join("\n");
}
