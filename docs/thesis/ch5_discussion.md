# Chapter 5 — Discussion

Draft. New chapter required by the structure of the RUPP sample thesis. It interprets the results of
Chapter 4 and introduces no new measurements; every number is taken from Chapter 4. Explanations of
*why* a result occurred are interpretations unless an experiment tested them, and are worded as such.

---

## 5.1 Overview of Findings

The experiments give a consistent picture. Without Khmer training, the two model families behave in
opposite ways: Whisper cannot write Khmer at all, while MMS with its released Khmer adapter is already
usable (9.71% CER). Fine-tuning improves both, and every increase in training data up to the full
872 hours still helps. Starting the MMS adapter from the released Khmer adapter is better than starting
from scratch at every data size and on every test set. Which family is best depends on the speech:
fully fine-tuned Whisper wins on speech like its training corpus, the adapter-trained MMS on other
speech, and much of Whisper's in-domain advantage comes from speakers it has already heard. Finally,
the most frequent errors of every model are spellings the corpus itself mixes, and a community model
trained on sixteen times more data is clearly better out of domain. This chapter discusses what these
findings mean, how they relate to earlier work, and what they imply for building and evaluating Khmer
ASR.

## 5.2 Fine-Tuning and Data Quantity

**Two different starting points.** The zero-shot diagnostics (Table 4.2) show that Whisper small and
medium identify the audio as Khmer on almost every clip and still loop, and that fp32 decoding gives the
same output as fp16. The failure is therefore neither language identification nor numerical precision:
Whisper hears Khmer but has not learned to write it. MMS, in contrast, ships a language adapter and an
output layer trained on Khmer, so it starts as a working recognizer. Fine-tuning has to teach Whisper to
write Khmer and only has to refine MMS — which explains why Whisper's gain is so much larger (136% to
19.43% with 10 hours) than MMS's (9.71% to 8.43%).

**How much can be learned.** The two families also differ in how much of the model is trained.
Whisper small updates all 242 M parameters; MMS updates a 2.3 M-parameter adapter and output layer on a
frozen 1-billion-parameter base (Table 3.9). Our interpretation is that this difference in capacity
shapes the scaling curves (Figure 4.1): with 10 hours, full fine-tuning has too little data for its
many parameters and Whisper is far behind; by 100 hours it has caught up and overtaken MMS (4.70% vs
5.24%), and with 872 hours it reaches 2.85%. The adapter improves steadily but more slowly, because it
can change the frozen model's behaviour only through a small number of weights. The experiments did
not isolate capacity from the other differences between the families (architecture, pretraining data,
tokenization), so this explanation is plausible rather than proven.

**More data keeps paying.** No curve flattened within the range studied: doubling the data from 50 to
100 hours still cut test CER by 27% for Whisper and 15% for MMS, and Whisper's validation error was
still falling at the end of its single pass over 872 hours. For anyone building Khmer ASR, collecting
and transcribing more speech remains worthwhile; the corpus used here is not yet large enough to show
diminishing returns.

## 5.3 The Value of a Khmer-Specific Starting Point

Starting the MMS adapter from Meta's released Khmer adapter instead of from scratch (M2) lowered CER by
0.99 points at 10 hours and 0.61 points at 100 hours on the test set, by similar amounts on FLEURS, and
at 100 hours by 0.71 points on the seen-speaker test, at no extra training cost (Table 4.4). Three observations help
explain the result.

First, the gain **shrinks as data grows** but does not vanish. This is the pattern expected when a
starting point carries prior knowledge: with little data the prior matters most, and with more data
the training corpus supplies more of the same information.

Second, the released adapter **protects out-of-domain accuracy**. A new adapter trained on 10 hours of
this corpus is *worse* on FLEURS than the zero-shot model (16.72% vs 15.49%) — it fits the corpus at the
expense of generality — and only recovers with 100 hours. The M2 adapter never loses this ground, and
at 100 hours it is the only fine-tuned model in the study that is better than zero-shot MMS on FLEURS
(14.36%). A plausible reason is that the released adapter was trained on Khmer speech different from
ours, so starting from it preserves knowledge that the cultural-domain corpus does not contain.

Third, the result is **robust**: every paired interval excludes zero, and a second training seed moves
the 10-hour results by at most 0.16 points, far less than the M2 gain.

The strategy is simple, but it was not measured for Khmer before, and it has a practical consequence
beyond Khmer: whenever a model ships a released adapter for the target language, fine-tuning should
start from it.

## 5.4 In-Domain versus Out-of-Domain Performance

The comparison of families (RQ4) does not have a single winner. The best Whisper model is 1.77 points
better than the best MMS model on the test set but 4.25 points worse on FLEURS, although it saw almost
nine times more training data (Section 4.5). Two results suggest why.

**Whisper learns the voices it trains on.** On unseen sentences read by speakers seen in training,
fully fine-tuned Whisper is 27% (100 h) to 34% (872 h) more accurate than on new speakers, while MMS
gains only 8–11% and zero-shot MMS gains nothing (Table 4.5). Full fine-tuning adapts the whole model to
the training speakers and recording conditions; the adapter adapts much less. The same mechanism would
explain why Whisper's advantage on the in-domain test set — read speech recorded like the training
data — does not carry over to FLEURS, which has different speakers, microphones and text. This is an
interpretation consistent with both results, not a separately tested cause.

**Whisper has structural limits.** Its decoder writes at most 448 tokens, so it cannot produce the
longest transcripts (15.3% CER on the 24 longest test clips against 6.2% for M2), and it can still
loop on a few clips. CTC models such as MMS have neither problem, because they emit one symbol per
audio frame without conditioning on their own output.

**Cost cuts the other way.** MMS trains only 2.3 M parameters but runs its 1-billion-parameter encoder
at every step, so it took about four times longer per step than Whisper small on the same GPU
(464 vs 113 minutes for 100 hours). In this study the cheaper model to train was the larger one to
update.

The practical reading is that the "best model" for Khmer depends on the target speech. For speech that
resembles the training data, fully fine-tuned Whisper is the most accurate choice; for varied or unknown
speech, the adapter-trained MMS is the safer one.

## 5.5 Understanding Model Errors

**Spelling variants are an evaluation problem, not a recognition problem.** The two most frequent
errors of every model are subscript da written as subscript ta, and ឲ written as ឱ (Section 4.6.1).
Both pairs sound the same, and the corpus uses both spellings — so no model can know from audio which
one the writer chose. These "errors" inflate every CER; counting each pair as one form lowers test CER
by 3–8% relative without changing any ranking. The finding argues for documenting such variants in any
Khmer evaluation protocol, and for deciding before a test set is locked whether to merge them
(normalization protocol v2).

**Digits and English words are the real weak points.** Clips containing digits or Latin-script words
have 1.6 to 4.6 times a model's overall CER. For zero-shot MMS part of the problem is structural — its
released vocabulary cannot write four of the ten Khmer digits. For the fine-tuned models the likely
cause is scarcity: digits (388 characters) and Latin letters (515) are rare in the test references and,
we expect, in the training text. Fine-tuned Whisper writes 62% of Latin letters as Khmer characters,
transliterating English words — behaviour learned from a corpus whose transcripts are almost entirely
in Khmer script.

**English words also distort FLEURS.** A third of the FLEURS Khmer references (253 of 771) contain
English words in Latin letters, and every model, including the community model, scores 19–27% on
them. On the Khmer-only clips the community model scores 6.82%, against 11.37% on all clips
(Section 4.7). Published FLEURS Khmer results can therefore differ by several points depending only on
how the reference transcripts were cleaned — one more reason why Khmer results are hard to compare.

**Speaker differences are not evidence of a gender gap.** Every model is worse on the two female test
speakers, but mostly because of one speaker (f-adt1-0003). With four test speakers, this is a speaker
effect.

## 5.6 Positioning Within Existing Literature

**Zero-shot failure and fine-tuning gains.** The failure of zero-shot Whisper agrees with the 103.19%
CER reported for Whisper-large-v3 on FLEURS Khmer (Singh et al., 2026), and the large gain from
fine-tuning follows the pattern of the controlled Assamese study (Das et al., 2026), which this thesis
takes as its methodological template. BuzzASR's fine-tuned Whisper-large-v3 reports 25.99% CER on
FLEURS Khmer (*published*); our best models score 14.36% (MMS, M2) and 18.61% (Whisper small) on FLEURS
under our own normalization. Because the normalization, the clip set and the training data differ,
these numbers suggest at most that in-domain Khmer training data can matter more than model size; they
are not a direct comparison.

**Which pretraining adapts better.** Rouditchenko et al. (2023) find that the amount of a language seen
in pretraining predicts whether self-supervised or weakly supervised pretraining adapts better. Our
results add a Khmer data point with a qualification: the answer also depends on the amount of
fine-tuning data and on the test domain. The CTC model with a released Khmer adapter is better with
little data and out of domain; the fully fine-tuned encoder-decoder is better with much in-domain data.

**Community models.** Several Khmer models released in late 2026 train on the same corpus, two of them
on all or nearly all of it (Section 2.7). The audit in Chapter 3 shows why such models cannot be ranked
on any test drawn from that corpus: every sentence is read by four speakers, so a model trained on the
corpus has heard the test sentences. On FLEURS, the one fair shared test, the community model Krama is
2.99 points better than our best model. On our own test set it scores 2.20%, but that number is
not a result: Krama has heard every test speaker and sentence in training. This does not contradict the findings of this thesis; it
confirms the data-scaling result, since Krama trained on about sixteen times more, and more varied,
speech. What the community models do not provide — and what this thesis does — is a controlled
measurement of which training choices produce the improvement.

**Evaluation practice.** Holding out speakers is standard in ASR evaluation; this study shows that for
the largest open Khmer corpus it is not enough, and measures the consequence: a split that let test
speakers into training would flatter fully fine-tuned Whisper by about a third. Earlier Khmer results
rarely document their split or normalization (Section 2.9), so this is a concrete reason to treat
undocumented Khmer numbers with caution.

## 5.7 Implications for Practice

- **Choose the model by the target speech.** For speech similar to the training corpus, fine-tune
  Whisper small on as much data as available (2.85% CER here); it is licensed Apache-2.0 and can be used
  commercially. For varied or unknown speech, use MMS with the adapter started from the released Khmer
  adapter (14.36% on FLEURS); its licence (CC BY-NC 4.0) restricts it to non-commercial use.
- **Start from a released adapter when one exists.** It costs nothing and helped at every data size.
- **Keep collecting data.** No scaling curve flattened by 872 hours, and the community model trained on
  far more data is better again.
- **Prepare long audio.** Whisper must receive segmented audio; the demonstration application splits
  recordings at pauses before transcription (Section 3.10).
- **Target the weak points.** Digits, numbers read aloud and English loanwords need more training
  examples, or post-processing.
- **Evaluate honestly.** Hold out both speakers and sentences, document the normalization (including
  spelling variants), use a space-insensitive CER and add an out-of-domain test set.

## 5.8 Summary

Fine-tuning turns Whisper from unusable into the most accurate model in domain, and it improves MMS
steadily; more data keeps helping. A Khmer-specific starting point for the MMS adapter gives a
consistent, free improvement and the most robust model. The family comparison depends on the domain,
and much of Whisper's in-domain advantage comes from familiar speakers, which a leakage-free split
exposes. The most frequent errors are spelling variants, an evaluation artefact; digits and English
words are the genuine weak points. These results agree with earlier work where it is comparable, and
they explain why results on the largest open Khmer corpus must be read with its structure in mind.
Chapter 6 states the conclusions and recommendations that follow.
