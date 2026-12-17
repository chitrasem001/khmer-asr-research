# Chapter 1 — Introduction

Draft for the research report *An Experimental Study of Fine-Tuning Strategies for Pretrained Models in Khmer
ASR* (Sem Chitra; advisor Dr. Chhim Bunchhun). Citations follow APA 7th edition (`references.md`).
Results are provisional until the test set is locked (split option D and the normalization protocol
are awaiting approval).

---

## 1.1 Background to the Study

Automatic speech recognition (ASR) turns spoken audio into text. It underlies voice search,
captioning, transcription of meetings and archives, and spoken interfaces for people who find typing
hard. For widely spoken, well-resourced languages, modern systems are accurate enough for everyday
use. For many other languages they are not, because the models were trained on little or no speech
in those languages.

Khmer, the national language of Cambodia, is one of these under-resourced languages for ASR. Large
multilingual models now list Khmer among the languages they cover — Whisper (Radford et al., 2022) and MMS (Pratap et al., 2023) among
them — but their accuracy out of the box is poor. A recent multilingual study reports a character
error rate (CER) of 103.19% for zero-shot Whisper-large-v3 on the FLEURS Khmer test set, and 25.99%
after fine-tuning (*published*; Singh et al., 2026). Even commercial speech models reach only 13–30% CER on Khmer
in SEA-SpeechBench (*published*; Liao et al., 2026).

Two recent developments make better Khmer ASR possible. First, pretrained models can be adapted to
a new language with modest data and compute, either by fine-tuning all their weights or by training
a small language-specific part (Chapter 2). Second, a large open Khmer speech corpus is now
available: the Digital Divide Data Khmer ASR Cultural Dataset (Digital Divide Data, n.d.). Our audit of this corpus counts
450,396 utterances and 1,073.9 hours of read speech from 20 speakers (*ours*, Chapter 3).

## 1.2 Problem Statement

Fine-tuning pretrained models on Khmer clearly helps, but it is not known **which choices drive the
improvement or how large each effect is**. Published Khmer results cannot answer this, for three
reasons:

1. **They are not comparable.** Studies use different test sets, different text normalization and
   different handling of spaces — which matters for a language written without spaces between
   words — and many do not document these choices (Chapter 2).
2. **They change several things at once.** A reported score reflects the model, the training data,
   its amount and the fine-tuning method together, so the effect of each cannot be separated.
3. **Their test sets may leak.** In the largest open corpus every sentence is read by four different
   speakers. A random train/test split, or one that only holds out speakers, puts test sentences
   into training, so a model is partly graded on text it has already seen (Chapter 3).

Without a controlled, leakage-free comparison, a developer of Khmer speech technology cannot tell
which model to start from, how much transcribed data is worth collecting, or whether a Khmer-specific
adaptation is worth its cost.

## 1.3 Aim and Objectives of the Study

**Aim.** The aim of this study is to measure, under controlled and leakage-free conditions,
how much fine-tuning strategies for pretrained speech models reduce character errors in Khmer
automatic speech recognition, and which strategy suits which kind of speech.

**Research questions.** To reach this aim, the study answers four research questions:

- **RQ1 — Fine-tuning.** How much does fine-tuning a pretrained ASR model on Khmer reduce CER,
  compared with the same model without fine-tuning?
- **RQ2 — Data quantity.** How does the amount of fine-tuning data affect CER on a fixed test set?
- **RQ3 — Khmer-specific strategy.** Does one Khmer-specific strategy reduce CER beyond plain
  fine-tuning? The strategy studied is starting the adapter of a multilingual model from its released
  Khmer adapter instead of from scratch.
- **RQ4 — Model family.** How do a CTC model (MMS) and an encoder-decoder model (Whisper) compare on
  CER in and out of domain, and on training cost?

**Objectives.** To answer them, the study has six objectives:

1. Audit the full Khmer corpus and build a **leakage-free split** that holds out both test speakers
   and every sentence they read.
2. Define and document **one Khmer text-normalization protocol** and a space-insensitive CER, applied
   identically to training targets and to every score.
3. Measure **zero-shot baselines** for Whisper and MMS on this split and on FLEURS.
4. Fine-tune both families under **controlled conditions**, changing one variable at a time: whether
   to fine-tune, how much data (10, 50, 100 h and the full split), and how the adapter is initialized.
5. Report **uncertainty** (bootstrap intervals, paired tests, a second training seed) and analyse the
   **errors** the models make.
6. Release the code, configurations, split manifests and run logs so that every number can be
   reproduced.

## 1.4 Rationale of the Study

Published Khmer speech-recognition results cannot be compared with one another, so a developer cannot tell which approach works best (Section 1.2). This
study is needed to close that gap, and it contributes to research on Khmer speech technology and to
its practice in four ways:

- **Academic contribution.** It gives the first controlled measurements, for Khmer, of the gain from
  fine-tuning (RQ1), the effect of data quantity (RQ2), the effect of a Khmer-specific starting point
  for a language adapter (RQ3), and the difference between a CTC and an encoder-decoder model family
  (RQ4), each with confidence intervals. Starting from the released Khmer adapter improves MMS at
  every data size and gives the most robust model.
- **Methodological contribution.** A full audit of the largest open Khmer corpus corrects its
  dataset card (hours, speakers), shows that every sentence is read by four speakers, and finds an
  upload batch stored at 48 kHz instead of 16 kHz. From it the study builds a leakage-free
  evaluation protocol: a split that holds out both speakers and their sentences, a normalization
  protocol derived from the corpus's full character inventory, a space-insensitive CER and automatic
  leakage checks. Two findings matter beyond this corpus: testing on seen speakers would overstate
  fully fine-tuned models by about a third, and the most frequent "errors" are spelling variants that
  the corpus itself mixes.
- **Practical contribution.** The results tell a developer of Khmer speech technology which model to
  start from for which kind of speech, how much transcribed data is worth collecting, and what the
  adaptation costs (about 23 USD of GPU time for all eleven training runs).
- **Applied and open contribution.** The code, configurations, split manifests and logs of every run
  are released so that every number can be reproduced, together with a demonstration application that
  compares models and produces timed Khmer subtitles.

## 1.5 Limitation and Scope

The scope of the study is deliberately narrow, so that every comparison is controlled:

- **Speech type.** Read speech on cultural topics from one corpus, plus FLEURS as an out-of-domain
  test. Spontaneous and conversational speech are out of scope.
- **Speakers.** The corpus has 20 speakers; four are held out for testing. Conclusions about
  individual speakers or about gender are not drawn from four test speakers.
- **Models.** Two pretrained families: Whisper small (full fine-tuning) and MMS-1B (adapter
  training). Larger Whisper models were evaluated zero-shot only, because of the GPU budget.
- **Metric.** CER with spaces removed is the primary metric; word error rate is not reported, as it
  would depend on a word segmenter.
- **Resources.** About 23 USD of rented GPU time (one NVIDIA A40) was used for all fine-tuning, out
  of a 200 USD budget. Every experiment fits a single 48 GB GPU.
- **Licences.** MMS is licensed for non-commercial use only (CC BY-NC 4.0); Whisper is Apache-2.0.
  The dataset is CC BY-SA 4.0.

The limitations that follow from this scope are discussed in Section 6.3.

## 1.6 Structure of Study

This report is organized into six chapters. Following this introduction, Chapter 2 reviews pretrained
speech models, methods for adapting them to one language, Khmer speech resources, the properties of
the Khmer script that affect recognition and evaluation, recent Khmer models, and evaluation practice,
and it states the research gap.

Chapter 3 describes the methodology: the corpus and its audit, the leakage-free split, the
text-normalization protocol, the metrics, the experimental design, the models and their training
configuration, the computing environment, and the demonstration application.

Chapter 4 presents the results: zero-shot baselines, fine-tuning and data scaling, the Khmer-specific
adapter initialization, the comparison of model families and of seen and unseen speakers, the error
analysis, and a comparison with a recent community model. Chapter 5 discusses what these results mean,
why the two model families behave differently, how the results relate to earlier work, and what they
imply for practice. Chapter 6 concludes with answers to the research questions, the contributions,
limitations and recommendations for future work.
