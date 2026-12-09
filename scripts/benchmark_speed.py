"""Inference speed of several models on the same GPU and the same test clips.

Earlier speed numbers came from different GPUs (laptop for zero-shot and 10 h models, A40 for the
rest), so they could not be compared. This script times every model on one machine, one clip at a
time (as in the demo and live use), after one warm-up clip, with greedy fp16 decoding.

    python scripts/benchmark_speed.py --clips-per-speaker 12

Writes experiments/speed_benchmark/{results.json,per_clip.csv}.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
import transformers

from khmer_asr.data.audio import clip_path
from khmer_asr.models.asr import ModelSpec, Transcriber
from khmer_asr.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default="configs/demo.yaml", help="Model list (the demo's)")
    parser.add_argument("--clips-per-speaker", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="experiments/speed_benchmark")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    test = pd.read_csv(ROOT / "data" / "manifests" / "test.csv")
    audio_dir = ROOT / "data" / "processed" / "audio"
    test = test[[clip_path(audio_dir, u).exists() for u in test["utt_id"]]]
    clips = test.groupby("speaker_id").sample(n=args.clips_per_speaker, random_state=args.seed)
    clips = clips.sort_values("utt_id").reset_index(drop=True)
    audio = [sf.read(clip_path(audio_dir, u), dtype="float32")[0] for u in clips["utt_id"]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{len(clips)} clips, {clips['duration'].sum() / 60:.1f} min of audio, device {device}", flush=True)

    rows, summary = [], []
    for m in cfg["models"]:
        spec = ModelSpec(m["name_or_path"], m.get("revision"), m["family"], m["language"],
                         m.get("max_new_tokens", 440))
        t0 = time.perf_counter()
        model = Transcriber(spec, device=device, fp16=device == "cuda")
        load_s = time.perf_counter() - t0
        model.transcribe([audio[0]])  # warm-up, not timed
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        times = []
        for (_, clip), wav in zip(clips.iterrows(), audio, strict=True):
            if device == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            hyp = model.transcribe([wav])[0]
            if device == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t
            times.append(dt)
            rows.append({"model": m["id"], "utt_id": clip["utt_id"], "duration": clip["duration"],
                         "seconds": dt, "hyp_chars": len(hyp)})
        audio_s = float(clips["duration"].sum())
        s = pd.Series(times)
        summary.append({
            "model": m["id"], "label": m["label"], "family": m["family"],
            "clips": len(times), "audio_seconds": round(audio_s, 1),
            "rtf": round(s.sum() / audio_s, 4),
            "median_latency_s": round(float(s.median()), 3),
            "p90_latency_s": round(float(s.quantile(0.9)), 3),
            "load_seconds": round(load_s, 1),
            "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None,
            "parameters_millions": round(model.num_parameters / 1e6),
        })
        print(f"{m['id']:26s} RTF {summary[-1]['rtf']:.4f}  median {summary[-1]['median_latency_s']:.2f} s"
              f"  p90 {summary[-1]['p90_latency_s']:.2f} s", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "per_clip.csv", index=False, encoding="utf-8")
    (out / "results.json").write_text(json.dumps({
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "batch_size": 1, "decoding": "greedy, fp16",
        "clips": len(clips), "clips_per_speaker": args.clips_per_speaker, "seed": args.seed,
        "models": summary,
    }, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
