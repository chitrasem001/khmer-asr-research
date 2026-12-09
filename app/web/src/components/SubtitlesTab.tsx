import { useEffect, useMemo, useRef, useState } from "react";
import { streamSubtitles } from "../api";
import { shortClock, toSrt, toVtt, type Cue } from "../subtitles";
import type { ModelInfo } from "../types";

const DEFAULT_MODEL = "mms-m2-100h"; // fast, and the model that times every character

function download(name: string, text: string, type: string) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

export default function SubtitlesTab({ models }: { models: ModelInfo[] }) {
  const [file, setFile] = useState<File | null>(null);
  const [model, setModel] = useState(
    models.some((m) => m.id === DEFAULT_MODEL) ? DEFAULT_MODEL : models[0]?.id ?? "",
  );
  const [cues, setCues] = useState<Cue[]>([]);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [status, setStatus] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [now, setNow] = useState(0);
  const player = useRef<HTMLVideoElement & HTMLAudioElement>(null);

  const mediaUrl = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => { if (mediaUrl) URL.revokeObjectURL(mediaUrl); }, [mediaUrl]);
  // The subtitle track follows the edited cues.
  const vttUrl = useMemo(
    () => (cues.length ? URL.createObjectURL(new Blob([toVtt(cues)], { type: "text/vtt" })) : null),
    [cues],
  );
  useEffect(() => () => { if (vttUrl) URL.revokeObjectURL(vttUrl); }, [vttUrl]);

  const isVideo = file?.type.startsWith("video/") ?? false;
  const active = cues.findIndex((c) => now >= c.start && now < c.end);
  const baseName = (file?.name ?? "subtitles").replace(/\.[^.]+$/, "");

  const generate = async () => {
    if (!file) return;
    setBusy(true);
    setError(null);
    setCues([]);
    setProgress(null);
    setStatus("Uploading and decoding…");
    try {
      await streamSubtitles(file, model, (e) => {
        if (e.type === "info") {
          setStatus(`${shortClock(e.duration)} of audio, ${e.regions} speech segments · ${e.model} on ${e.device.toUpperCase()}`);
          setProgress({ done: 0, total: e.regions });
        } else if (e.type === "progress") {
          setProgress({ done: e.done, total: e.total });
        } else if (e.type === "result") {
          setCues(e.cues);
          setStatus(`Done in ${e.seconds} s · ${e.cues.length} subtitle lines. Click a line to jump there; edit text before downloading.`);
        } else {
          setError(e.detail);
        }
      });
    } catch (err) {
      setError((err as Error).message);
      setStatus("");
    } finally {
      setBusy(false);
    }
  };

  const seek = (t: number) => {
    const p = player.current;
    if (!p) return;
    p.currentTime = t + 0.01;
    void p.play();
  };

  const edit = (i: number, text: string) =>
    setCues((cur) => cur.map((c, k) => (k === i ? { ...c, text } : c)));

  return (
    <section className="stack">
      <div className="card">
        <div className="row">
          <h2>Subtitles for audio or video</h2>
          <span className="note">Up to 30 min · split at pauses · SRT / VTT for CapCut, Premiere, YouTube</span>
        </div>
        <div className="row" style={{ justifyContent: "flex-start" }}>
          <label className="btn">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M12 16V4M7 9l5-5 5 5M4 20h16" />
            </svg>
            {file ? "Change file" : "Choose a video or audio file"}
            <input
              type="file"
              accept="video/*,audio/*"
              className="visually-hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) {
                  setFile(f);
                  setCues([]);
                  setProgress(null);
                  setStatus("");
                  setError(null);
                }
                e.target.value = "";
              }}
            />
          </label>
          {file && <span className="tag">{file.name}</span>}
          <label className="row" style={{ gap: 8 }}>
            <span className="small">Text from</span>
            <select value={model} onChange={(e) => setModel(e.target.value)} disabled={busy} style={{ width: "auto" }}>
              {models.map((m) => (
                <option key={m.id} value={m.id}>{m.label}</option>
              ))}
            </select>
          </label>
          <button type="button" className="btn primary" onClick={generate} disabled={!file || busy}>
            {busy ? "Working…" : "Make subtitles"}
          </button>
        </div>
        {progress && progress.total > 0 && busy && (
          <div className="meter" role="progressbar" aria-valuemin={0} aria-valuemax={progress.total} aria-valuenow={progress.done}>
            <div style={{ width: `${(100 * progress.done) / progress.total}%`, background: "var(--accent)" }} />
          </div>
        )}
        <div className="note" role="status">{status}</div>
        <div className="note">
          Timing always comes from the MMS model (one prediction every 20 ms). MMS text is fastest;
          Whisper text is often more accurate on clean speech but takes about real time on this laptop.
        </div>
      </div>

      {error && <div className="error">{error}</div>}

      {file && mediaUrl && (
        <div className="grid2 subs-layout">
          <div className="card">
            {isVideo ? (
              <video ref={player} controls src={mediaUrl} onTimeUpdate={(e) => setNow(e.currentTarget.currentTime)} style={{ width: "100%", borderRadius: 10, background: "#000" }}>
                {vttUrl && <track key={vttUrl} kind="subtitles" srcLang="km" label="ខ្មែរ" src={vttUrl} default />}
              </video>
            ) : (
              <audio ref={player} controls src={mediaUrl} onTimeUpdate={(e) => setNow(e.currentTarget.currentTime)} style={{ width: "100%" }} />
            )}
            <div className="ref km live-caption" lang="km" aria-live="polite">
              {active >= 0 ? cues[active].text : <span className="note">The current subtitle shows here during playback.</span>}
            </div>
            {cues.length > 0 && (
              <div className="row" style={{ justifyContent: "flex-start" }}>
                <button type="button" className="btn" onClick={() => download(`${baseName}.km.srt`, toSrt(cues), "application/x-subrip")}>Download .srt</button>
                <button type="button" className="btn" onClick={() => download(`${baseName}.km.vtt`, toVtt(cues), "text/vtt")}>Download .vtt</button>
              </div>
            )}
          </div>

          {cues.length > 0 && (
            <div className="card cue-list">
              <h2>Subtitle lines</h2>
              <ol>
                {cues.map((c, i) => (
                  <li key={i} className={i === active ? "cue active" : "cue"}>
                    <button type="button" className="cue-time mono" onClick={() => seek(c.start)} title="Play from here">
                      {shortClock(c.start)} → {shortClock(c.end)}
                    </button>
                    <input
                      className="km cue-text"
                      lang="km"
                      value={c.text}
                      onChange={(e) => edit(i, e.target.value)}
                      aria-label={`Subtitle ${i + 1} text`}
                    />
                  </li>
                ))}
              </ol>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
