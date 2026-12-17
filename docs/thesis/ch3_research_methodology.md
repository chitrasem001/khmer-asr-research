# Chapter 3 — Methodology

Draft. Merges the former Chapter 3 (Dataset and Methodology) and Chapter 4 (Implementation and Experimental Setup), following the RUPP research report format. The split and the normalization protocol are provisional until approved; the test set is then locked (`lock_test: true` in `configs/data.yaml`).

---

## 3.1 Research Design

The study is quantitative and experimental: pretrained models are fine-tuned under controlled
conditions, one variable is changed at a time (whether to fine-tune, how much data, which model
family, how the adapter is initialized), and every model is scored with the same metric on the same
held-out test sets. This chapter describes how the study was carried out. Section 3.2 describes the corpus and the full
audit that found its structure; Section 3.3 builds a split that holds out both test speakers and every
sentence they read; Sections 3.4 and 3.5 define the text-normalization protocol and the metrics;
Section 3.6 sets out the experiments, each of which changes one variable. Sections 3.7 and 3.8 describe
the models and how they were trained, Section 3.9 the software, hardware, cost and reproducibility
measures, and Section 3.10 the demonstration application. Every figure in this chapter is computed by
code in the repository from the dataset at a pinned revision; where useful, the file that holds a
figure is named in brackets.

## 3.2 Dataset Description

The study uses the **Khmer ASR Cultural Dataset** from Digital Divide Data (n.d.), licensed CC BY-SA
4.0, at the pinned revision `e872b0c58b4bbbe30c0244def61e39e7b57ea093`. It contains read sentences
on Cambodian cultural topics, stored as 4,447 parquet files with audio and metadata (speaker,
transcript, topic, duration).

**Data availability.** All experiments in this study used the corpus while it was openly
downloadable (last download 31 October 2026). By 11 November 2026 the publisher had made it *gated
with manual approval* on Hugging Face: downloading now requires an access request that Digital Divide
Data approves. The licence (CC BY-SA 4.0) is unchanged. Reproducing the experiments therefore needs
approved access. The split manifests (clip IDs and transcripts), predictions and run logs released
with this study contain no audio and remain public, with attribution to Digital Divide Data.

### 3.2.1 Full-Corpus Audit

The dataset card is internally inconsistent, so before any modelling we audited **every file**,
reading only the metadata columns so that the 128 GB of audio did not have to be downloaded
(`scripts/audit_dataset.py`, about 7 minutes; [`data/manifests/audit_report.json`]).

*Table 3.1. Dataset card versus our audit.*

| Item | Dataset card | Our audit |
|---|---|---|
| Utterances | 450,396 | 450,396 |
| Total audio | 727.94 h | **1,073.91 h** |
| Speakers with audio | 12 | **20** (9 female, 11 male, aged 18–66) |
| Unique sentences | not stated | 112,516 |
| Topics / subtopics | 61 / 1,749 | 70 / 2,087 |
| Sample rate | 16 kHz | 16 kHz, **except 71 files at 48 kHz** |

Clip durations have a median of 8.06 s (5th–95th percentile 4.5–14.4 s). 636 clips have no
duration, one is shorter than 0.5 s and 36 are longer than 30 s (the longest 1,190 s). Transcripts
have a median of 100 characters and a maximum of 384; none is empty.

### 3.2.2 Every Sentence Is Read by Four Speakers

The most consequential finding is that the corpus is built from **112,516 sentences, each read
by several speakers**: 112,487 sentences are read by exactly four different speakers, in groups of
two female and two male readers (26 by five, two by six, one by one). This is not stated on the
card. It means that any split which holds out speakers only — let alone a random split — still
puts the test sentences into training, read by other people. A model could then be scored partly on
text it has memorized. Section 3.3 builds a split that prevents this.

### 3.2.3 Unbalanced Speakers

Speaker hours are very unbalanced: the three largest speakers hold 61% of the audio
(256.6, 221.2 and 175.1 h), while three speakers have only 16 clips each (about 0.05 h).

![Figure 3.1. Hours of audio per speaker and role in the split.](../../paper/fig_speakers.png)

*Note.* Log scale. Speaker m-adt4-0002 is not used for training because every sentence it read was also read by a test speaker.

*Table 3.2. Speakers, hours and role in the split.*

| Speaker | Hours | Role | Speaker | Hours | Role |
|---|---|---|---|---|---|
| m-adt2-0002 | 256.57 | train | m-adt3-0001 | 13.93 | **test** |
| f-adt2-0002 | 221.16 | train | f-adt1-0003 | 6.82 | **test** |
| f-adt1-0002 | 175.10 | train | m-adt2-0001 | 6.63 | train |
| m-adt1-0003 | 98.34 | train | f-adt1-0004 | 6.15 | train |
| m-adt1-0004 | 87.23 | train | m-adt4-0002 | 5.95 | not used for training |
| m-adt1-0005 | 44.98 | train | m-adt2-0003 | 3.79 | train |
| f-adt1-0005 | 41.73 | train | f-adt2-0001 | 0.05 | train |
| f-adt3-0001 | 29.77 | train | m-adt1-0001 | 0.04 | train |
| m-adt4-0001 | 29.58 | train | f-adt1-0001 | 0.04 | train |
| m-adt1-0002 | 23.76 | **test** | | | |
| f-adt4-0001 | 22.29 | **test** | | | |

*Note.* Group codes come from the dataset; adt4 = aged 60 or over.

### 3.2.4 A Batch Stored at the Wrong Sample Rate

The audit also records the sample rate of every upload batch. The 71 files named `*-of-00724` are
stored at **48 kHz**, although the dataset declares 16 kHz. A pipeline that decodes the raw audio
bytes without resampling feeds these clips to a model at the wrong speed. We discovered this through
near-total recognition failure on exactly these clips in the first baseline run (one test speaker at
19% CER while the others were at 7–10%); the affected clips were 129 test clips, 27 seen-speaker
test clips and 1,794 training clips (4.9 h). All audio is now resampled to 16 kHz mono at extraction
with a high-quality resampler (soxr), evaluation refuses any clip that is not 16 kHz, and the first
baseline results were discarded and rerun.

## 3.3 A Leakage-Free Split

### 3.3.1 Rule

1. Test speakers never appear in training.
2. **No sentence read by a test speaker appears in training**, whoever reads it.
3. Training speakers' readings of the test sentences are set aside. A sample of them forms a second
   test set of **unseen sentences read by known speakers** (`test_seen_speakers`).
4. A validation set of whole held-out sentences, read by training speakers, is used for checkpoint
   selection only; the test sets are never used for any choice.

Sentence identity is the normalized, space-free transcript (Section 3.4), so two readings of the
same sentence with different spacing or character order still count as the same sentence. Clips are
identified as `<file>:<row>`, which is unique and points directly to the audio.

### 3.3.2 Choice of Test Speakers

Because a test speaker removes every sentence they read from training, the choice of test speakers
decides how much training data is lost. We compared four options (`docs/reports.md`, Report 1):

*Table 3.3. Split options (pool sizes before sampling).*

| Option | Test speakers | Test pool (h) | Train pool (h) | Set aside (h) |
|---|---|---|---|---|
| A: older speakers (46+) | 5 | 101.5 | 935.7 | 36.7 |
| B: four small young speakers | 4 | 40.5 | 928.6 | 104.8 |
| C: 1 F + 1 M mid-size | 2 | 65.5 | 816.6 | 191.8 |
| **D: 2 F + 2 M, mixed age** | 4 | 66.8 | 875.8 | 131.3 |

Option A would remove all older voices from training and so test age generalization rather than
general accuracy; B tests only small, young speakers; C has only one speaker per gender. **Option D**
(f-adt1-0003, f-adt4-0001, m-adt1-0002, m-adt3-0001) covers both genders and ages from 23 to 60
while keeping most of the data for training. It is the provisional choice.

A side effect of option D is that speaker **m-adt4-0002** (5.95 h, one of only three speakers aged
60 or over) drops out of training entirely, because every sentence this speaker read was also read by
a test speaker. Some of this speaker's readings of test sentences fall into the seen-speaker test set
(73 of its 1,891 clips); Chapter 4 shows that removing them changes no result by more than 0.05
points.

### 3.3.3 Filtering and Final Split

Clips with a missing duration (636), shorter than 0.5 s (1) or longer than 30 s (36) are dropped
(673 in total). From the test speakers' pool a fixed sample of 2.5 h per speaker is drawn (seed 42).

*Table 3.4. Final split.*

| Split | Clips | Hours | Speakers | Sentences | Use |
|---|---|---|---|---|---|
| Train | 376,255 | 872.02 | 15 | 94,060 | Fine-tuning |
| Validation | 1,288 | 3.00 | 12 | 321 | Checkpoint selection |
| **Test** | **3,712** | **9.99** | **4** | **3,600** | Main results (unseen speakers and sentences) |
| Test, seen speakers | 1,891 | 5.00 | 10 | 1,839 | Unseen sentences, known speakers |

*Note.* Option D, seed 42 [`data/manifests/split_report.json`].

Leakage checks run on every build: no speaker and no sentence key is shared between the test set and
training (`khmer_asr.data.validation.find_split_overlap`). The training manifest is not committed
(30 MB) but is rebuilt from the configuration and checked against recorded hashes
(`train_utt_ids_sha256 = 3dde14af…`, `test_csv_sha256 = 7788d6df…`, line endings normalized), which
also proves the split is reproducible on another machine; every cloud training run rebuilt it and
matched.

### 3.3.4 Training Subsets

For the data-scaling experiment, nested subsets of 10, 50 and 100 hours are drawn from the training
split **by whole parquet file**, in one seeded random order of files, until the target is reached
(10 h ⊂ 50 h ⊂ 100 h). Drawing whole files rather than random clips keeps audio extraction cheap
(a random 10-hour clip sample would touch almost every file of the 128 GB corpus); the cost is that
small subsets cover fewer topics.

*Table 3.5. Training subsets.*

| Subset | Clips | Hours | Files |
|---|---|---|---|
| 10 h | 4,561 | 10.40 | 51 |
| 50 h | 21,193 | 50.02 | 226 |
| 100 h | 43,348 | 100.58 | 435 |
| Full | 376,255 | 872.02 | 3,759 |

### 3.3.5 Out-of-Domain Test Set

**FLEURS** Khmer (`google/fleurs`, `km_kh`, revision `70bb2e8`, CC BY 4.0) (Conneau et al., 2022) is used as an
out-of-domain test: 771 clips, 3.15 h, 335 sentences, recorded by different speakers under different
conditions with different text. Its raw transcripts are normalized with the same protocol as ours,
so our FLEURS numbers are only approximately comparable with published FLEURS results.

## 3.4 Text Normalization (Protocol v1)

The rules were derived from the inventory of **all 190 distinct characters** in the 112,516
sentences (`data/manifests/char_inventory.csv`). One function, `normalize_khmer_text`, is applied to
training targets and to both sides of every score.

*Table 3.6. Normalization rules.*

| Found in the transcripts | Sentences | Rule |
|---|---|---|
| Zero-width characters | 6,233 | Remove |
| Punctuation (។ ៖ " « » ( ) , -) | e.g. ។ in 112,259 | Replace with a space (not spoken) |
| Spoken marks % & # @, symbols, repetition sign ៗ | — | Keep (read aloud) |
| Arabic / Khmer digits | 85 / 4,475 | Map Arabic to Khmer digits |
| Latin words | 1,642 | Keep, lowercased |
| Legacy character order: subscript ro first / vowel before subscript / nikahit before u | 737 / 114 / 39 | Reorder to the standard order |
| Newlines / double spaces | 500 / 1,704 | Collapse whitespace |

Text is first put in Unicode NFC form, and deprecated characters (found in 2 sentences) are
replaced. Khmer digits are
kept rather than mapped to Arabic digits because they dominate the corpus (4,475 sentences against
85). Latin words are kept because they are spoken (for example vitamin names). After the rules, one
doubled-ro typo remains in the corpus and is left as is. Unit tests cover every rule.

**Known gap.** The error analysis (Chapter 4) shows that the corpus uses two sound-identical
spellings in two places — subscript da and ta, and the two forms of the vowel in ឲ្យ / ឱ្យ — and
that these are the most frequent errors of every model. Protocol v1 does not merge them. A protocol
v2 that does is proposed but must be decided before the test set is locked; until then it is reported
only as a sensitivity check.

## 3.5 Evaluation Metrics

- **Primary: character error rate without spaces.** CER = (S + D + I) / N, computed on normalized
  text with all spaces removed, summed over the corpus (not averaged per clip). Khmer word spacing is
  optional and inconsistent (1,704 sentences contain double spaces), so spaces would add errors
  unrelated to recognition.
- **Secondary:** CER with spaces; the substitution, deletion and insertion rates; CER per speaker;
  the number of clips above 100% CER (decoding loops) and of empty outputs; real-time factor (RTF);
  parameter count and peak GPU memory.
- **WER is not reported**, because it would depend on a Khmer word segmenter.
- **Uncertainty.** 95% bootstrap intervals over clips (1,000 resamples, seed 42) for each CER, and
  paired bootstrap intervals for the difference between two models on the same clips (Bisani & Ney, 2004). Because
  errors of one speaker are correlated, intervals over clips may be optimistic (Section 6.3).

All scoring goes through `khmer_asr.evaluation.metrics`, so normalization is identical everywhere.

## 3.6 Experimental Design

Each experiment changes **one variable** relative to a reference run; all use the same test sets,
normalization and evaluation code, and checkpoints are selected on validation only.

*Table 3.7. Experiments.*

| ID | Experiment | Variable changed | RQ |
|---|---|---|---|
| M0 | Pretrained models without fine-tuning | — (baseline) | RQ1 |
| M1 | Fine-tune Whisper small and MMS-1B on 10 h | Khmer fine-tuning | RQ1 |
| S | Same, on 50 h and 100 h (3.5 passes each), and Whisper on the full split (1 pass) | Training hours | RQ2 |
| M2 | MMS adapter started from the released Khmer adapter, 10 h and 100 h | Adapter initialization | RQ3 |
| M3 | Compare the two families across all of the above | Model family | RQ4 |

Robustness checks: a second training seed for both 10-hour MMS runs, scoring on the seen-speaker
test set, and a character-level error analysis.

## 3.7 Models

*Table 3.8. Pretrained models.*

| Model | Family | Parameters | Licence | Role |
|---|---|---|---|---|
| Whisper small | Encoder-decoder | 242 M | Apache-2.0 | Zero-shot, fine-tuned |
| Whisper medium | Encoder-decoder | 764 M | Apache-2.0 | Zero-shot |
| Whisper large-v3-turbo | Encoder-decoder | 809 M | Apache-2.0 | Zero-shot |
| MMS-1B-all (Khmer adapter) | CTC | 965 M | CC BY-NC 4.0 | Zero-shot, fine-tuned |

*Note.* Model revisions are pinned in `configs/baseline.yaml`.

Whisper small and MMS-1B were chosen for fine-tuning: MMS is the best zero-shot model, and Whisper
small fails zero-shot exactly as the larger Whisper models do but is the cheapest to train.

### 3.7.1 Zero-Shot Evaluation (M0)

Whisper is forced to transcribe Khmer (language `km`, task `transcribe`); MMS loads its released
Khmer adapter (`khm`). Decoding is greedy in fp16. Zero-shot Whisper repeats a character until its
440-token limit on almost every clip, which would make the full test set take about 16 GPU-hours on
the laptop, so Whisper is scored on a seeded sample of 100 test clips per speaker (400 clips) and 200
FLEURS clips; MMS is scored on the full sets. A diagnostic run on 40 test clips (10 per speaker) checks
language identification without forcing, and whether fp32 decoding gives the same output as fp16.

## 3.8 Training Configuration

### 3.8.1 Whisper Small: Full Fine-Tuning

All weights are trained with learning rate 1e-5, the decoder
prompt fixed to Khmer transcription. Whisper's decoder has 448 positions, so training and validation
transcripts longer than that are dropped (31 training clips at 10 h, 359 at 100 h, 3,447 in the full
split; 6 validation clips). The test set keeps every clip; the 24 test transcripts that exceed the
limit count against Whisper.

### 3.8.2 MMS-1B: Adapter Training

The 1B-parameter base is frozen; only the language adapter layers and
the output layer are trained (about 2.3 M parameters), with learning rate 1e-3 as in the MMS adapter
recipe. The released Khmer vocabulary has no symbols for the digits ៤ ៦ ៨ ៩, so the output layer uses
a new character vocabulary built from the training text (111 characters at 10 h, 116 at 50 and 100 h).

### 3.8.3 M2: Adapter Initialized from the Released Khmer Adapter

Identical to the MMS runs except that,
before training, the 288 adapter tensors are copied from the released `khm` adapter, and every
output-layer row for a character that the released vocabulary also contains is copied (105 of 111
rows at 10 h, 110 of 116 at 100 h). The rest — the word delimiter, è and the four missing digits —
keep their new initialization. As a check, the initialized model scores 10.07% CER on 40 validation
clips before any training (zero-shot MMS: 10.2% on the full validation set), whereas a new output
layer scores 249.71%.

### 3.8.4 Common Settings

Batch size 16, 100 warm-up steps then linear decay, fp16 mixed precision,
gradient checkpointing, seed 42. Each subset is trained for **3.5 passes** (1,000 / 4,638 / 9,485
steps for 10 / 50 / 100 h), so only the amount of data changes between sizes. The full-data Whisper
run makes **one pass** (24,000 steps) to fit the budget. Validation runs 4 times per subset run (every 250
steps at 10 h, 1,160 at 50 h, 2,372 at 100 h) and 6 times in the full run (every 4,000 steps); the checkpoint with the lowest
validation CER is kept. Validation uses all 1,288 clips for MMS and a 300-clip sample for Whisper,
whose autoregressive decoding is slower.

*Table 3.9. Training configuration.*

| Setting | Whisper small | MMS-1B (new adapter and M2) |
|---|---|---|
| Parameters in the model | 242 M | 965 M |
| Parameters trained | all 242 M (full fine-tuning) | 2.30 M (adapter + output layer; base frozen) |
| Output vocabulary | Whisper's tokenizer | 111 characters (10 h), 116 (50 h, 100 h) |
| Optimizer | AdamW (β₁ 0.9, β₂ 0.999, ε 1e-8, no weight decay) | same |
| Learning rate | 1e-5 | 1e-3 |
| Schedule | 100 warm-up steps, then linear decay to 0 | same |
| Batch size | 16 clips (no gradient accumulation) | same |
| Gradient clipping | max norm 1.0 | same |
| Precision | fp16 mixed precision, gradient checkpointing | same |
| Steps (10 / 50 / 100 h) | 1,000 / 4,638 / 9,485 (3.5 epochs) | same |
| Full split (872 h) | 24,000 steps (≈1.03 epochs) | not trained |
| Checkpoint selection | lowest validation CER (4 evaluations per run, 6 for 872 h) | same |
| Seeds | 42 | 42; 10-hour runs repeated with 43 |

*Note.* From each run's `run_info.json`. Optimizer settings are the Hugging Face Transformers defaults, which the code does not override (checked in version 5.20.2; the runs used 5.21.0).

An **epoch** is one pass over the training subset. With 16 clips per step, 1,000 steps cover the
4,561 clips of the 10-hour subset 3.5 times, and the step counts for 50 and 100 hours were set to keep
3.5 epochs, so that only the amount of data changes between sizes.

### 3.8.5 Second Seed

The two 10-hour MMS runs are repeated with training seed 43 on the same data subset
(the subset is drawn with the experiment seed, 42, so only initialization and data order change).

## 3.9 Implementation and Computing Environment

### 3.9.1 Software

The code is a Python package (`src/khmer_asr`) with thin command-line scripts (`scripts/`) (Table 3.10).

*Table 3.10. Software components.*

| Component | Module / script | Role |
|---|---|---|
| Audit | `data/audit.py`, `scripts/audit_dataset.py` | Metadata-only audit of all files |
| Split | `data/split.py`, `scripts/prepare_dataset.py` | Filtering, leakage-free split, hashes |
| Audio | `data/audio.py`, `scripts/extract_audio.py` | Extract clips to 16 kHz FLAC, resampling the 48 kHz batch |
| Subsets | `data/subsets.py` | Nested whole-file training subsets |
| Normalization | `preprocessing/text.py` | Protocol v1 |
| Training | `training/data.py`, `training/finetune.py`, `scripts/train.py` | Datasets, collators, model setup, one-command runs |
| Evaluation | `evaluation/metrics.py`, `evaluation/run.py`, `scripts/evaluate.py` | CER, error rates, RTF, predictions |
| Analysis | `evaluation/error_analysis.py`, `scripts/error_analysis.py` | Character-level error analysis |
| Demo | `app/` | Web demo (FastAPI + React): compare models on test clips or uploads, live microphone captions, subtitles |
| Subtitles | `inference/subtitles.py` | Split long media at pauses, time characters with CTC, write SRT/WebVTT |

Main libraries: PyTorch, Hugging Face Transformers, jiwer (alignment and error counts), soxr
(resampling), pandas. Exact versions are pinned in `requirements.lock.txt` and recorded per run
(`pip_freeze.txt`): on the laptop Python 3.12.10, PyTorch 2.6.0 (CUDA 12.4), Transformers 5.20.2; on
the cloud GPU Python 3.12.3, PyTorch 2.9.1 (CUDA 12.8), Transformers 5.21.0. The package has 49 unit
tests and passes a linter (ruff). Every run records its git commit, seed, configuration, GPU, time
and cost.

### 3.9.2 Hardware

- **Development and zero-shot evaluation:** a laptop with an NVIDIA GeForce RTX 4060 Laptop GPU
  (8 GB).
- **Fine-tuning:** one NVIDIA A40 (48 GB) rented from RunPod (secure cloud, 0.59 USD per hour).
  A pod is created per round of experiments; it rebuilds and hash-checks the split, extracts the
  audio it needs, runs the experiments in sequence, scores every model, uploads the weights to a
  private model repository, backs up all logs with a checksum, and stops itself.

### 3.9.3 Runs, Time and Cost

*Table 3.11. Fine-tuning runs, time and cost.*

| Run | Data | Steps | Best validation CER | Training (min) | Cost (USD) |
|---|---|---|---|---|---|
| Whisper small | 10 h | 1,000 | 17.86% | 18 | 0.18 |
| Whisper small | 50 h | 4,638 | 3.81% | 59 | 0.63 |
| Whisper small | 100 h | 9,485 | 2.40% | 113 | 1.14 |
| Whisper small | 872 h | 24,000 | 1.26% | 282 | 3.22 |
| MMS-1B, new adapter | 10 h | 1,000 | 8.85% | 51 | 0.55 |
| MMS-1B, new adapter | 50 h | 4,638 | 6.38% | 234 | 2.37 |
| MMS-1B, new adapter | 100 h | 9,485 | 5.33% | 464 | 4.57 |
| MMS-1B, M2 | 10 h | 1,000 | 7.82% | 51 | 0.55 |
| MMS-1B, M2 | 100 h | 9,485 | 4.54% | 469 | 4.67 |
| MMS-1B, new adapter, seed 43 | 10 h | 1,000 | 8.85% | 52 | 0.58 |
| MMS-1B, M2, seed 43 | 10 h | 1,000 | 7.68% | 52 | 0.51 |

*Note.* One NVIDIA A40. Training time excludes audio extraction and evaluation; cost = (extraction + training) × 0.59 USD/h.

Training and audio extraction for the 11 runs cost 18.97 USD; including pod setup, evaluation and
storage, the cloud bill for all fine-tuning was about 23 USD of the 200 USD budget. Peak GPU memory
was 8.6 GB for Whisper small and 16.1–16.7 GB for MMS-1B, so every run fits a 24 GB GPU as well.
MMS trains only 2.3 M parameters but is slower per step than Whisper small, because every step runs
its 1B-parameter encoder.

### 3.9.4 Evaluation of Fine-Tuned Models

Every fine-tuned model is scored with the same script as the zero-shot baselines (greedy decoding,
fp16; batch 16 for Whisper, 8 for MMS) on the test set, FLEURS and the seen-speaker test set, and its
per-clip predictions are saved. All bootstrap intervals, paired tests and the error analysis are
computed from these saved predictions, so they need no further GPU time. Speed (RTF) is recorded but
not compared across runs, because models were scored on different GPUs (laptop for zero-shot and the
first 10-hour models, A40 for the rest).

### 3.9.5 Reproducibility

- The dataset, every model and FLEURS are pinned to revisions; the split is rebuilt from
  configuration and verified by hash. Since November 2026 the dataset requires approved access
  (Section 3.2).
- Every run directory holds its resolved configuration, console log, training log
  (`log_history.json`), run record (`run_info.json`) and package list; all are in git. Model weights
  (0.9–3.6 GB each) are in a private model repository and are not committed.
- Unattended cloud runs back up their results with a SHA-256 checksum before the pod stops; results
  are copied back and the checksum verified before a pod is deleted.
- Code: github.com/chitrasem001/khmer-asr-research.

## 3.10 Demonstration Application and Khmer Subtitles

The models are packaged in a local web application (Khmer ASR Studio) with four views: comparing
models on a test clip or an upload, with character errors highlighted; **live microphone
captions**, refreshed every 1.5 s by the fast CTC model (about 0.13–0.21 s per update on the laptop
GPU); **subtitles** for audio or video files; and the results tables.

The subtitle view addresses a practical need of Khmer content creators: timed captions. A file (up
to 30 minutes) is decoded to 16 kHz with ffmpeg, split at pauses into pieces of at most 12 s, and
transcribed piece by piece. Timing comes from the CTC model, which predicts one symbol per 20 ms: the
frames that emit a character give its time. When Whisper writes the text, the CTC model is forced to
align that exact text to the audio (CTC forced alignment), so Whisper's wording gets the CTC model's
timing. Characters are then grouped into lines of at most 40 characters or 6 s; a long line is
broken only where a new Khmer cluster starts — never before a vowel sign, subscript or other mark —
at a space if there is one, otherwise at the longest silence, which usually falls between words.
The result can be edited in the browser and downloaded as SRT or WebVTT.

On a 92 s recording made of eight test clips separated by pauses, every one of the 34 subtitle lines
fell inside the clip it belongs to, with both text sources. The MMS path took 2.4 s and the Whisper
path 87 s on the laptop GPU. Subtitle timing was not evaluated further, because the corpus has no
word-level timestamps; it is a demonstration, not a reported result.

## 3.11 Summary

The study uses one large corpus of read Khmer speech, audited in full, and FLEURS as an out-of-domain
test. A split that holds out four speakers and every sentence they read gives a test set of 3,712
clips (9.99 h) that no model has heard in any form, and a second test set of unseen sentences read by
known speakers measures how much a model relies on familiar voices. One normalization protocol and a
space-insensitive CER are applied identically everywhere. Two pretrained families are compared —
Whisper small, fine-tuned in full, and MMS-1B, adapted through a 2.3 M-parameter adapter — with
nested 10, 50 and 100-hour subsets trained for the same 3.5 epochs, a full-data Whisper run, and one
Khmer-specific strategy (M2). All runs used one rented GPU and are recorded so that every result in
Chapter 4 can be reproduced.
