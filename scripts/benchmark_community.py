"""Score recent community Khmer ASR models with the thesis protocol (zero-shot, no training).

The models run from their own code in a separate Python environment, so their dependencies never
touch the thesis environment:

    C:\\AI-Research\\bench_models\\.venv\\Scripts\\python scripts\\benchmark_community.py ^
        --model krama-onnx --set fleurs

Scoring is identical to scripts/evaluate.py: normalization protocol v1, CER with spaces removed,
per-clip predictions saved. Results go to experiments/community_eval/<model>/<set>/.

Several of these models were trained on the DDD corpus, including speakers and sentences of our
test set; their scores on `test` and `seen` are therefore not comparable with ours and are reported
only with that warning. FLEURS is the fair comparison.
"""
import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import soundfile as sf

from khmer_asr.evaluation.metrics import cer

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT.parent / "bench_models"
SETS = {
    "fleurs": ("data/manifests/fleurs_km_test.csv", "data/processed/fleurs_audio"),
    "test": ("data/manifests/test.csv", "data/processed/audio"),
    "seen": ("data/manifests/test_seen_speakers.csv", "data/processed/audio"),
}
# What each model's card says about its training data, recorded with every result.
TRAINED_ON_DDD = {"krama-onnx": "all of it (449,458 clips, 20 speakers)",
                  "qwen3-asr-khmer": "about 700 h (about 384k clips)"}


def clip_file(audio_dir: Path, utt_id: str) -> Path:
    return audio_dir / f"{utt_id.replace(':', '__')}.flac"


def load_krama_onnx():
    """Krama's encoder (INT8 ONNX) with our own front end and greedy CTC decoding.

    Only the published model files are used (encoder.int8.onnx, logmel_params.npz, vocab.json,
    config.json); the repository's Python helper is not run. The log-mel front end follows the
    parameters in config.json (25 ms window, 10 ms hop, 512-point FFT, 128 mel bins, mel floor);
    decoding is greedy CTC over the model's Khmer cluster units, as for the thesis's own models.
    """
    import numpy as np
    import onnxruntime as ort
    from numpy.lib.stride_tricks import sliding_window_view

    d = MODELS_DIR / "krama-onnx"
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    tokens = json.loads((d / "vocab.json").read_text(encoding="utf-8"))["tokens"]
    params = np.load(d / "logmel_params.npz", allow_pickle=False)
    window = params["window"].astype(np.float32)
    mel = params["mel_filters"].astype(np.float32)
    lm, special = cfg["logmel"], cfg["special_tokens"]
    frame, hop, fft = lm["frame_length"], lm["hop_length"], lm["fft_length"]
    blank, first = special["blank_id"], special["first_cluster_id"]
    session = ort.InferenceSession(str(d / cfg["files"]["encoder"]), providers=["CPUExecutionProvider"])

    def features(wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        padded = np.pad(wav.astype(np.float32), (frame // 2, 0))
        n = (len(padded) - (frame + 1)) // hop + 1
        if n <= 0:
            return np.zeros((1, 0, mel.shape[1]), np.float32), np.zeros((1, 0), bool)
        frames = sliding_window_view(padded, frame)[::hop][:n]
        spec = np.abs(np.fft.rfft(frames * window, n=fft, axis=-1)).astype(np.float32)
        feats = np.log(spec @ mel + np.float32(lm["mel_floor"])).astype(np.float32)
        mask = (np.arange(n) * hop + frame) < len(wav) + frame // 2
        return (feats * mask[:, None])[None].astype(np.float32), mask[None]

    def pieces(wav: np.ndarray, max_s: float = 25.0) -> list[np.ndarray]:
        """Clips over 25 s are cut at the quietest 0.1 s between 72% and 100% of the limit."""
        limit, win = int(max_s * 16000), 1600
        out, start = [], 0
        while len(wav) - start > limit:
            lo, hi = start + int(0.72 * limit), start + limit - win
            starts = np.arange(lo, hi + 1, win // 2)
            energy = [float(np.dot(wav[x:x + win], wav[x:x + win])) for x in starts]
            cut = int(starts[int(np.argmin(energy))] + win // 2)
            out.append(wav[start:cut])
            start = cut
        out.append(wav[start:])
        return [p for p in out if len(p) > 800]

    def run(wav: np.ndarray) -> str:
        text = []
        for piece in pieces(wav):
            feats, mask = features(piece)
            if feats.shape[1] == 0:
                continue
            logits, enc_mask = session.run(["logits", "encoder_mask"],
                                           {"input_features": feats, "feature_mask": mask})
            path = logits[0, : int(enc_mask[0].sum())].argmax(-1)
            prev = -1
            for idx in path.tolist():
                if idx != prev and idx != blank and idx >= first:
                    text.append(tokens[idx])
                prev = idx
        return "".join(text)

    source = {"repo": "Nukthean/krama-asr-khmer-onnx", "revision": cfg.get("model_revision"),
              "variant": "INT8 ONNX encoder, CPU", "decoding": "greedy CTC (our implementation)",
              "front_end": "our log-mel implementation from config.json parameters"}
    return run, source


ADAPTERS = {
    "krama-onnx": load_krama_onnx,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(ADAPTERS))
    parser.add_argument("--set", required=True, choices=sorted(SETS))
    parser.add_argument("--limit", type=int, default=None, help="First N clips (smoke test)")
    args = parser.parse_args()

    manifest, audio_dir = SETS[args.set]
    clips = pd.read_csv(ROOT / manifest)
    if args.limit:
        clips = clips.head(args.limit)
    out = ROOT / "experiments" / "community_eval" / args.model / args.set
    out.mkdir(parents=True, exist_ok=True)
    # Progress is saved every 100 clips, so a stopped run resumes where it left off.
    partial = out / "predictions.partial.csv"
    done = pd.read_csv(partial) if partial.exists() and not args.limit else pd.DataFrame()
    rows = done.to_dict("records")
    seen = set(done["utt_id"]) if len(done) else set()
    if seen:
        print(f"resuming: {len(seen)} clips already done", flush=True)
    run, source = ADAPTERS[args.model]()
    for k, clip in enumerate(clips.itertuples(), 1):
        if clip.utt_id in seen:
            continue
        t0 = time.perf_counter()
        wav, sr = sf.read(clip_file(ROOT / audio_dir, clip.utt_id), dtype="float32")
        assert sr == 16000, f"{clip.utt_id} is {sr} Hz"
        hyp = run(wav)
        rows.append({"utt_id": clip.utt_id, "speaker_id": clip.speaker_id, "duration": clip.duration,
                     "reference": clip.text, "hypothesis": hyp,
                     "seconds": round(time.perf_counter() - t0, 3)})
        if k % 100 == 0:
            if not args.limit:
                pd.DataFrame(rows).to_csv(partial, index=False, encoding="utf-8")
            print(f"{k}/{len(clips)} clips", flush=True)
    pred = pd.DataFrame(rows)
    seconds = float(pred["seconds"].sum())
    pred = pred.drop(columns="seconds")
    refs, hyps = pred["reference"].tolist(), pred["hypothesis"].fillna("").tolist()
    metrics = {
        "cer": cer(refs, hyps),
        "cer_with_spaces": cer(refs, hyps, ignore_spaces=False),
        "clips": len(pred),
        "audio_hours": round(float(pred["duration"].sum()) / 3600, 3),
        "seconds": round(seconds, 1),
        "rtf": round(seconds / float(pred["duration"].sum()), 4),
        "cer_by_speaker": {s: cer(g["reference"].tolist(), g["hypothesis"].fillna("").tolist())
                           for s, g in pred.groupby("speaker_id")},
    }
    pred.to_csv(out / "predictions.csv", index=False, encoding="utf-8")
    partial.unlink(missing_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps({
        "date": datetime.now().isoformat(timespec="seconds"), "model": args.model, "source": source,
        "set": args.set, "manifest": manifest, "normalization": "v1 (khmer_asr.preprocessing.text)",
        "trained_on_ddd_corpus": TRAINED_ON_DDD.get(args.model, "not stated on the card"),
        "comparable_with_thesis_models": args.set == "fleurs" or args.model not in TRAINED_ON_DDD,
        "python": platform.python_version(), "limit": args.limit,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{args.model} on {args.set}: CER {metrics['cer'] * 100:.2f}% ({len(pred)} clips, "
          f"{seconds:.0f} s) -> {out}")


if __name__ == "__main__":
    main()
