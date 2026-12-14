"""Export every number the slide deck shows to deck_data.json, from the same result files and
functions as the paper (paper/build_paper.py), so deck and paper cannot disagree.

    python paper/slides/export_deck_data.py   ->  paper/slides/deck_data.json
    node   C:/AI-Research/presentation/pptx_build/build_deck.js   (reads it)
"""
import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bp", ROOT / "paper" / "build_paper.py")
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)
from khmer_asr.evaluation.stats import clip_errors


def cer(run: str, split: str) -> float | None:
    m = bp.metric(run, split)
    return round(m["cer"] * 100, 2) if m else None


def paired(a: str, b: str, split: str) -> list[float]:
    return [round(x * 100, 2) for x in bp.paired(a, b, split)]


def main() -> None:
    audit = bp.load_json(bp.MANIFESTS / "audit_report.json")
    split = bp.load_json(bp.MANIFESTS / "split_report.json")
    test_spk = set(split["config"]["split"]["test_speakers"])
    train_spk = set(split["splits"]["train"]["hours_by_speaker"])
    speakers = sorted(audit["speakers"], key=lambda s: s["hours"], reverse=True)
    data = {"speakers": [{"id": s["speaker_id"], "hours": round(s["hours"], 2),
                          "role": "test" if s["speaker_id"] in test_spk
                          else "train" if s["speaker_id"] in train_spk else "excluded"}
                         for s in speakers]}

    zs = []
    for r in bp.load_results():
        lo, hi = r["ci"]
        zs.append({"model": r["label"], "clips": r["metrics"]["clips"],
                   "cer": round(r["metrics"]["cer"] * 100, 1),
                   "ci": [round(lo * 100, 1), round(hi * 100, 1)]})
    data["zero_shot"] = sorted(zs, key=lambda z: z["cer"])

    ft = []
    for fam, label, hours, run in bp.FINETUNED + bp.M2_RUNS + [bp.FULL_RUN]:
        if bp.metric(run, "test") is None:
            continue
        info = bp.load_json(bp.EXPERIMENTS / run / "run_info.json")
        ft.append({"family": fam, "label": label, "hours": hours, "run": run,
                   "test": cer(run, "test"), "fleurs": cer(run, "fleurs"), "seen": cer(run, "seen"),
                   "train_min": round(info["train_seconds"] / 60),
                   "cost": info["estimated_gpu_cost_usd"]})
    data["finetuned"] = ft
    data["zero_shot_mms"] = {"test": cer(bp.ZERO_SHOT, "test"), "fleurs": cer(bp.ZERO_SHOT, "fleurs"),
                             "seen": cer(bp.ZERO_SHOT, "seen")}
    data["m2_vs_new"] = {"10": {s: paired("m2_mms_khm_init_10h", "m1_mms", s) for s in ("test", "fleurs")},
                         "100": {s: paired("m2_mms_khm_init_100h", "s_mms_100h", s)
                                 for s in ("test", "fleurs", "seen")},
                         "m2_100_vs_zero_shot_fleurs": paired("m2_mms_khm_init_100h", bp.ZERO_SHOT, "fleurs")}

    # Community model on FLEURS, split by whether the reference contains Latin letters.
    k_dir = bp.COMMUNITY_DIR / "fleurs"
    models = [("Krama (community, ~1,570 h)", None), ("M2 MMS 100 h", "m2_mms_khm_init_100h"),
              ("MMS new adapter 100 h", "s_mms_100h"), ("Whisper small 872 h", bp.FULL_RUN[3]),
              ("MMS zero-shot", bp.ZERO_SHOT)]
    rows = []
    for name, run in models:
        pred = pd.read_csv((k_dir if run is None else bp.eval_dir(run, "fleurs")) / "predictions.csv")
        e = clip_errors(pred)
        lat = pred["reference"].str.contains(r"[A-Za-z]").to_numpy()

        def c(mask, e=e) -> float:
            return round(e[mask]["errors"].sum() / e[mask]["ref_chars"].sum() * 100, 2)
        rows.append({"model": name, "all": c(lat | ~lat), "khmer_only": c(~lat), "with_latin": c(lat),
                     "n_latin": int(lat.sum()), "n": len(pred)})
    krama = pd.read_csv(k_dir / "predictions.csv").sort_values("utt_id").reset_index(drop=True)
    m2 = (pd.read_csv(bp.eval_dir("m2_mms_khm_init_100h", "fleurs") / "predictions.csv")
          .set_index("utt_id").loc[krama["utt_id"]].reset_index())
    d = bp.paired_diff_ci(clip_errors(krama), clip_errors(m2))
    k_test = bp.COMMUNITY_DIR / "test" / "metrics.json"
    data["community"] = {"fleurs": rows, "krama_minus_m2": [round(x * 100, 2) for x in d],
                         "krama_minutes": round(bp.load_json(k_dir / "metrics.json")["seconds"] / 60),
                         "krama_test_cer": (round(bp.load_json(k_test)["cer"] * 100, 2)
                                            if k_test.exists() else None)}

    cls = pd.read_csv(bp.EXPERIMENTS / "error_analysis" / "class_rates.csv")
    cls = cls[cls["set"] == "test"]
    data["error_classes"] = [
        {"class": c, "chars": int(g["chars"].iloc[0]),
         **{m: round(float(g[g["model"] == lab]["error_rate"].iloc[0]) * 100, 1)
            for m, lab in (("zero_shot", "MMS-1B zero-shot"), ("m2", "MMS-1B khm init (M2) 100 h"),
                           ("whisper872", "Whisper small 872 h"))}}
        for c, g in cls.groupby("class", sort=False)]
    v2 = pd.read_csv(bp.EXPERIMENTS / "normalization_v2" / "comparison.csv")
    v2 = v2[v2["set"] == "test"].set_index("run")
    data["v2"] = {r: [round(v2.loc[r, "cer_v1"] * 100, 2), round(v2.loc[r, "cer_v2"] * 100, 2)]
                  for r in (bp.FULL_RUN[3], "m2_mms_khm_init_100h")}
    costs = [bp.load_json(p)["estimated_gpu_cost_usd"]
             for p in bp.EXPERIMENTS.glob("*/run_info.json")]
    data["training_cost_usd"] = round(sum(costs), 2)
    data["training_runs"] = len(costs)

    def run_info(run: str) -> dict:
        return bp.load_json(bp.EXPERIMENTS / run / "run_info.json")

    def steps(info: dict) -> int:
        return info["resolved_config"]["training"]["max_steps"]
    mms, full = run_info("s_mms_100h"), run_info(bp.FULL_RUN[3])
    data["training"] = {
        "mms_trainable_m": round(mms["setup_notes"]["trainable_parameters"] / 1e6, 2),
        "mms_total_m": 965, "whisper_total_m": 242,
        "subset_steps": [steps(run_info(r)) for r in ("m1_mms", "s_mms_50h", "s_mms_100h")],
        "subset_epochs": round(mms["final_eval"]["epoch"], 2),
        "full_steps": steps(full), "full_epochs": round(full["final_eval"]["epoch"], 2),
        "lr": {"whisper": run_info("s_whisper_small_100h")["resolved_config"]["training"]["learning_rate"],
               "mms": mms["resolved_config"]["training"]["learning_rate"]},
        "batch": mms["resolved_config"]["training"]["per_device_train_batch_size"],
        "warmup": mms["resolved_config"]["training"]["warmup_steps"],
    }
    out = Path(__file__).with_name("deck_data.json")
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
