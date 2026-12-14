# Chapter 2 — Literature Review

Draft for the thesis *An Experimental Study of Fine-Tuning Strategies for Pretrained Models in Khmer
ASR* (Sem Chitra; advisor Dr. Mao Makara). Last literature search: **5 Nov 2026** (arXiv, ACL
Anthology, IEEE Xplore through web search, general web; repeat before submission). Three sources
(Srun et al., 2022; Lim, 2016; R28) could only be checked through their abstracts and listings; their full texts are still to be
read.

Conventions: numbers reported by other authors are marked *published*; numbers from this thesis
are marked *ours*. Model cards are not peer-reviewed and are marked as such. References are listed
at the end; every entry was opened and checked when it was added (dates in `docs/decisions.md`).

---

## 2.1 Overview

Automatic speech recognition (ASR) for Khmer sits where three lines of work meet: large pretrained
speech models that cover many languages, methods for adapting those models cheaply to one
language, and the practical problems of a low-resource language with its own script. This chapter
reviews each line, then the small body of Khmer-specific work, and ends with the gap this thesis
addresses (Section 2.9, Table 2.2) and a short conclusion (Section 2.10).

## 2.2 From Pipelines to End-to-End Recognition

Classical ASR combined an acoustic model (hidden Markov models with Gaussian mixtures, later with
neural networks), a pronunciation lexicon and an n-gram language model. The first Khmer
broadcast-news recognizer was built this way and had to choose between word and sub-word units
because written Khmer does not mark word boundaries (Seng et al., 2008). Later Khmer systems kept the hybrid design
with neural acoustic models: a DNN-HMM isolated-word recognizer for a 194-word vocabulary recorded on
mobile phones reached 93.31% word accuracy for unseen speakers (*published*; Lim, 2016), and a convolutional
time-delay neural network (CNN-TDNN) acoustic model for large-vocabulary continuous Khmer ASR improved
on a plain TDNN by 14% relative on average (*published*; Srun et al., 2022).

End-to-end models replace this pipeline with one network trained from audio and text pairs. Two
families matter for this thesis:

- **CTC models.** Connectionist temporal classification (Graves et al., 2006) trains a network to emit one label
  (or a blank) per audio frame and sums over all alignments, so no frame-level segmentation is
  needed. Decoding is fast and non-autoregressive, and the output is a character sequence, which
  suits a script without word spaces. MMS (Section 2.3) is a CTC model.
- **Attention encoder-decoder models.** A Transformer (Vaswani et al., 2017) encoder reads the audio and an
  autoregressive decoder writes the text token by token, conditioning on what it has already
  written. This gives an internal language model but also the failure modes of autoregression:
  repetition loops and a hard limit on output length. Whisper (Section 2.3) is of this type.

## 2.3 Pretrained Multilingual Speech Models

**Self-supervised pretraining.** wav2vec 2.0 (Baevski et al., 2020) learns speech representations from unlabeled
audio by masking spans of latent features and solving a contrastive task; with very little labeled
data it reaches strong English results (*published*). XLSR (Conneau et al., 2020) extends the method to unlabeled
audio in many languages and finds cross-lingual pretraining better than monolingual pretraining
after fine-tuning; XLS-R (Babu et al., 2021) scales this to up to 2B parameters and nearly half a million hours in
128 languages (*published*). These models need a fine-tuning step with labeled data before they can
transcribe anything.

**Massively multilingual supervised models.**

- **Whisper** (Radford et al., 2022) is an encoder-decoder trained with weak supervision on about 680,000 hours of
  audio–transcript pairs collected from the web, and transcribes many languages zero-shot. Its
  decoder has 448 positions, which bounds the length of a transcript.
- **MMS** (Pratap et al., 2023) builds on wav2vec 2.0 pretraining and covers 1,107 languages for ASR. A shared 1B-
  parameter model is specialized to a language by loading a small *language adapter* and a
  language-specific output layer; the released Khmer (`khm`) adapter makes MMS a Khmer recognizer
  out of the box.
- **Omnilingual ASR** (Omnilingual ASR Team, 2025) extends coverage to more than 1,600 languages with models from 300M to
  7B parameters and is designed so communities can add a language from a few samples
  (*published*). It appeared after the models in this thesis were chosen; a community Khmer model
  built on it is listed in Table 2.1.

**Which pretraining adapts better?** Rouditchenko et al. (2023) compare self-supervised (XLS-R) and
weakly supervised (Whisper) pretraining for languages unseen or rare in pretraining and find that
the number of hours of a language seen in pretraining predicts which model adapts better. Khmer is
a rare language for both families, so the question cannot be settled from the literature and has to
be measured — one motivation for comparing a CTC and an encoder-decoder model here (RQ4).

## 2.4 Adapting Pretrained Models to One Language

Fine-tuning all weights of a large model works well but is expensive and produces a full copy per
language or task. **Parameter-efficient** methods train a small number of new weights instead:

- **Adapters** (Houlsby et al., 2019) insert small bottleneck layers between the frozen layers of a pretrained network;
  on text classification they come within 0.4% of full fine-tuning while adding 3.6% parameters
  per task (*published*). MMS's language adapters (Pratap et al., 2023) apply the same idea to speech.
- **LoRA** (Hu et al., 2021) adds trainable low-rank matrices to frozen weight matrices and, for GPT-3, cuts
  trainable parameters by about 10,000 times with no added inference latency (*published*).

Two choices recur in all of these methods and are central to this thesis: **what is trained**
(all weights, as in our Whisper runs, versus a small adapter on a frozen base, as in our MMS runs)
and **where the trainable part starts** (random initialization versus an existing adapter). The
second choice is the strategy tested in our M2 experiment: the released Khmer adapter of MMS is used
as the starting point instead of a random one. We found no study that measures this choice for
Khmer.

**Controlled fine-tuning studies.** The closest methodological template is a controlled study of
Whisper fine-tuning for Assamese, another low-resource language with its own script, which changes
one factor at a time on a fixed test set and reports a 93.10% relative CER reduction over zero-shot
Whisper (*published*; Das et al., 2026). This thesis follows the same one-variable-at-a-time design.

## 2.5 Benchmarks and Data for Khmer

- **FLEURS** (Conneau et al., 2022) provides about 12 hours of read speech per language, including Khmer (`km_kh`),
  with a fixed test split. It is the most common shared yardstick for Khmer results and is used
  here as the out-of-domain test set.
- **Common Voice** (Ardila et al., 2020) is a crowdsourced multilingual corpus collected and validated by volunteers;
  some Khmer community models are trained on it (Table 2.1).
- **SEACrowd** (Lovenia et al., 2024) collects data and benchmarks for Southeast Asian languages, and
  **SEA-SpeechBench** (Liao et al., 2026) evaluates speech understanding across the region. On SEA-SpeechBench,
  commercial speech LLMs reach 13–30% CER on Khmer while open 3–30B models range from 77% to 571%
  (*published*) — evidence that general-purpose speech models are far from solving Khmer.
- **ECCC court speech** used in the WAT Khmer speech-translation task (WAT, n.d.) is another Khmer speech
  resource, in a different domain and task.
- **The DDD Khmer ASR Cultural Dataset** (Digital Divide Data, n.d.; CC BY-SA 4.0) is the largest open Khmer ASR corpus.
  Its card reports 727.94 hours and 12 speakers; our full audit finds 1,073.9 hours, 20 speakers and,
  crucially, that every sentence is read by four speakers (*ours*, Chapter 3). It is the training
  and main test corpus of this thesis.

## 2.6 The Khmer Script and What It Means for ASR

Khmer is written in an abugida: consonant letters carry an inherent vowel, and vowels are written as
dependent signs placed before, after, above or below the consonant. Several properties of the script
shape both modelling and evaluation:

1. **No spaces between words.** Spaces mark phrases rather than words and are used inconsistently.
   Word error rate therefore depends on a word segmenter, and character error rate (CER) is the
   more reliable metric; this thesis reports CER with spaces removed as the primary metric and a
   space-sensitive CER as secondary (Chapter 3).
2. **Subscript consonants.** Consonant clusters are written with a subscript form, encoded in
   Unicode as the sign COENG followed by a consonant. Errors on these signs are a distinct error
   class (*ours*, Chapter 4).
3. **Two consonant series.** Consonants belong to two series that share many sounds and differ in
   how the following vowel is pronounced, so pairs such as ក/គ or ច/ជ can sound alike in context.
4. **Spelling variation.** Some sound-identical spellings are both in use — for example subscript
   da and ta, and the two forms of the vowel in ឲ្យ / ឱ្យ. A recognizer cannot recover a writer's
   choice from audio; our error analysis finds these are the most frequent errors of every model
   (*ours*, Chapter 4).
5. **Encoding order.** The same visible text can be typed in different Unicode orders (legacy
   orders of vowels and subscripts), so text must be normalized before training and scoring.

Prior Khmer work rarely documents how it handles points 1, 4 and 5, which is one reason reported
numbers are hard to compare (Section 2.7).

## 2.7 Recent Research on Khmer ASR

**Peer-reviewed work.** Beyond the HMM-era broadcast-news system (Seng et al., 2008), the most relevant recent
results come from multilingual studies: BuzzASR (Singh et al., 2026) trains one Whisper-large-v3 model per language
and reports, for Khmer FLEURS, 103.19% CER zero-shot and 25.99% after full fine-tuning
(*published*). Hybrid HMM-based systems are covered in Section 2.2 (Srun et al., 2022; Lim, 2016). One application paper
builds a voice-first Khmer tutoring system (InnerEcho) around a fine-tuned Whisper small model and
reports 3.1% CER and 6.8% WER on "Khmer educational speech" (*published*; "RAG-powered Khmer audio learning," n.d.); from its abstract, the
training data, the test set and whether its speakers are held out are not described, so the number
cannot be compared with ours. No peer-reviewed study we found fine-tunes a modern pretrained model on
the DDD corpus or compares model families for Khmer under one protocol.

**Community models (model cards, not peer-reviewed).**

*Table 2.1. Khmer models with reported results.*

| Model | Base | Training data (as stated) | Reported result |
|---|---|---|---|
| BuzzASR/khmer (BuzzASR, n.d.; Singh et al., 2026) | Whisper-large-v3 | FLEURS, Common Voice | 25.99% CER, FLEURS |
| sengtha/whisper-base-khmer (sengtha, n.d.) | Whisper base | DDD corpus + phone/room audio | 22.8% CER FLEURS; ~19% in-domain |
| Darayut/Omnilingual-ASR-Khm (Darayut, n.d.) | Omnilingual CTC 300M | unnamed Khmer corpus + code-switching | 12.03% CER, FLEURS |
| songhieng/whisper-small-khmer-v1 (songhieng, n.d.) | Whisper small | not checked | not checked |
| gagan3012/wav2vec2-xlsr-khmer (gagan3012, n.d.) | wav2vec2-XLSR | Common Voice, OpenSLR Khmer | not checked |
| seanghay/Qwen3-ASR-0.6B-Khmer (seanghay, 2026) | Qwen3-ASR 0.6B | ≈700 h (≈384k clips) of the DDD corpus | own held-out DDD set |
| Nukthean/krama-asr-khmer (Nukthean, 2026a) | 343M; Gemma speech encoder, Khmer-cluster decoder | 1,568.77 h in 8 domains, incl. **all of the DDD corpus** (449,458 clips, 20 speakers) and FLEURS train | 6.32% CER FLEURS test (755 clips, beam 5) |
| muyleanging/Sota-ASR-Khmer (muyleanging, 2026) | 26M, trained from scratch | ≈1,574 h real + synthetic, incl. ≈1,062 h of the DDD corpus | 7.81% CER FLEURS test (655 clips, beam 5) |
| noson71/NOSON_ASR (noson71, 2026) | Whisper large-v3-turbo | Khmer–English code-switching data | 19.98% CER FLEURS Khmer test (771 clips) |

*Note.* Results as stated on the model cards; not verified by us.

These numbers cannot be compared with each other or with ours: test sets, normalization rules and
the treatment of spaces differ or are not stated, and models trained on the DDD corpus may have seen
test sentences, since the corpus has no official split and every sentence is read by four speakers.

**Recent models (late 2026).** Between July and December 2026 several Khmer models appeared on Hugging
Face (the last four rows of Table 2.1; cards read on 9 December 2026). They are larger efforts than
earlier community fine-tunes — up to about 1,600 hours of training speech — but three of the four
train on the DDD corpus, two on all or nearly all of it. Any test drawn from that corpus therefore
contains speakers and sentences these models have heard, so it cannot rank them fairly against each
other or against the models of this thesis; FLEURS is the only shared test that none of them trains
on, and even there the cards use different clip subsets (655, 755 or 771 clips) and normalization. One
card normalizes ឲ្យ and អោយ to ឱ្យ before scoring (Nukthean, 2026a) — the same spelling variant that the error
analysis of this thesis identifies (Chapter 4). A fifth model listed in November 2026,
phonsobon/khmer-asr-Conformer-CTC, was no longer available on 9 December 2026. None of these models
is described in a peer-reviewed paper, and none compares training choices under one protocol; they
strengthen the case for a leakage-aware benchmark rather than close the gap in Section 2.9.

## 2.8 Evaluation Practice

**Leakage-free splits.** Holding out speakers is standard in ASR evaluation. In the DDD corpus this
is not enough: a held-out speaker's sentences are also read by training speakers, so a model can be
tested on text it memorized. Our split holds out both speakers and every sentence they read
(Chapter 3), and we measure the size of the effect directly: fine-tuned Whisper is 27–34% more
accurate on speakers it trained on than on new ones (*ours*, Chapter 4).

**Uncertainty.** Bisani and Ney (2004) introduced bootstrap confidence intervals for ASR error rates
and showed that resampling sentences gives narrower intervals than resampling speakers. This thesis
reports 95% bootstrap intervals over clips and paired bootstrap tests between systems on the same
clips; because errors from one speaker are correlated, intervals over clips may be optimistic, and
speaker-level resampling (or a blockwise bootstrap; Liu & Peng, 2019)) is a stricter alternative noted as a
limitation.

**Normalization.** Results depend on how both sides of a score are normalized (Section 2.6). FLEURS
ships its own normalized transcripts; we apply one documented protocol to every corpus instead, so
our FLEURS numbers are only approximately comparable to published ones.

## 2.9 Research Gap

*Table 2.2. What existing Khmer work covers, and what this thesis adds.*

| Aspect | Prior Khmer work | This thesis |
|---|---|---|
| Test set | FLEURS or unstated; DDD-trained models without a documented split | Leakage-free split of the DDD corpus (unseen speakers and sentences) + FLEURS |
| Normalization | Rarely documented | Protocol v1 from the corpus's full character inventory |
| Model families | One per study | CTC (MMS) and encoder-decoder (Whisper), same protocol |
| Data quantity | Not varied | Nested 10 / 50 / 100 h subsets, plus full 872 h |
| Khmer-specific strategy | Not isolated | Adapter initialisation from the released Khmer adapter, one variable changed |
| Uncertainty | Single numbers | Bootstrap intervals, paired tests, second seed |
| Speaker familiarity | Not measured | Seen- vs unseen-speaker test sets |

Our searches (arXiv, ACL Anthology, IEEE Xplore and the general web; last on 5 Nov 2026) found no
controlled study of modern pretrained models fine-tuned on
Khmer that isolates, on one leakage-free test set with a documented normalization protocol, (1) the
gain from fine-tuning, (2) the effect of data quantity, (3) the effect of a Khmer-specific strategy
and (4) the difference between model families. The Khmer ASR papers found either use hybrid HMM
systems (Seng et al., 2008; Srun et al., 2022; Lim, 2016) or fine-tune a pretrained model inside an application without a controlled
comparison ("RAG-powered Khmer audio learning," n.d.); other recent Khmer work in these venues concerns scene-text recognition rather than
speech (Nom et al., 2024). This thesis addresses that gap with research questions RQ1–RQ4.


## 2.10 Conclusion

Large multilingual models cover Khmer, but without adaptation they either fail (Whisper) or remain
far from the accuracy reached for well-resourced languages. The literature offers two families of
models to start from — CTC models built on self-supervised pretraining, such as MMS, and
encoder-decoder models trained with weak supervision, such as Whisper — and two ways to adapt them:
fine-tuning every weight, or training a small adapter on a frozen base, starting either from scratch
or from an existing adapter. Which combination works best for Khmer, and at what data size, cannot be
read from published work, because Khmer results use different test sets, normalization and training
data, and models trained on the largest open corpus may have seen their test sentences. The next
chapter therefore builds a leakage-free evaluation protocol and a controlled experimental design to
measure these choices one at a time.
