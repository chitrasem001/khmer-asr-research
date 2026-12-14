// Build the thesis progress deck (PowerPoint) from deck_data.json.
//
//   python paper/slides/export_deck_data.py
//   set NODE_PATH=C:\AI-Research\presentation\pptx_build\node_modules
//   node paper/slides/build_deck.js        ->  paper/slides/khmer_asr_thesis_update.pptx
//
// Every result number comes from deck_data.json (exported from the experiment files by the same
// code as the paper); only labels and the narrative are written here.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.APPLY_THEME);

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));
const OUT = path.join(__dirname, "khmer_asr_thesis_update.pptx");

// Model colours match the paper's figures: MMS blue, Whisper orange, M2 green, community purple.
const THEME = {
	name: "Khmer ASR Thesis",
	headFontFace: "Cambria",
	bodyFontFace: "Calibri",
	colors: {
		dk1: "1B1F2A", lt1: "FFFFFF", dk2: "1F2A44", lt2: "EEF1F6",
		accent1: "2A78D6", accent2: "EB6834", accent3: "1A9E77",
		accent4: "7B4FC9", accent5: "8C8C86", accent6: "C99A2E",
		hlink: "2A78D6", folHlink: "7B4FC9",
	},
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Khmer ASR Thesis: Progress Update";
pres.author = "Sem Chitra";
const C = pres.SchemeColor;

const W = 13.333;
const M = 0.6; // side margin
const FOOT = "Fine-tuning pretrained models for Khmer ASR · Sem Chitra · RUPP";

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
	title: "TITLE",
	background: { color: C.text2 },
	objects: [
		{ placeholder: { options: { name: "kicker", type: "body", x: M, y: 1.35, w: 9, h: 0.45, fontSize: 14, color: C.accent6, bold: true, charSpacing: 2 }, text: "" } },
		{ placeholder: { options: { name: "title", type: "title", x: M, y: 1.9, w: 11.6, h: 2.1, fontSize: 40, bold: true, color: C.background1, fontFace: THEME.headFontFace, valign: "top", align: "left" }, text: "" } },
		{ placeholder: { options: { name: "body", type: "body", x: M, y: 4.25, w: 11, h: 2.2, fontSize: 16, color: C.background2, valign: "top" }, text: "" } },
	],
});
pres.defineSlideMaster({
	title: "CONTENT",
	background: { color: C.background1 },
	margin: [0.5, 0.6, 0.7, 0.6],
	objects: [
		{ placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W - 2 * M, h: 0.95, fontSize: 28, bold: true, color: C.text2, fontFace: THEME.headFontFace, valign: "middle", align: "left" }, text: "" } },
		{ text: { text: FOOT, options: { x: M, y: 7.0, w: 9, h: 0.3, fontSize: 10, color: C.accent5, margin: 0 } } },
	],
	slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent5, align: "right" },
});

// ---------------------------------------------------------------- helpers
const pct = (x, d = 2) => `${x.toFixed(d)}%`;
const BODY = { fontSize: 15, color: C.text1, valign: "top", isTextBox: true };

function content(title, section) {
	const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
	s.addText(title, { placeholder: "title" });
	return s;
}

function bullets(slide, items, box) {
	slide.addText(items.map((t, i) => ({
		text: t,
		options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 8 },
	})), { ...BODY, ...box });
}

// A card: tinted box, bold heading, short body. Every card on a slide has the same height.
function card(slide, x, y, w, h, head, body, accent = C.text2, name = "card") {
	slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
		x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: name,
	});
	slide.addText([
		{ text: head, options: { bold: true, fontSize: 16, color: accent, breakLine: true } },
		{ text: body, options: { fontSize: 13, color: C.text1 } },
	], { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: h - 0.3, valign: "top", isTextBox: true, paraSpaceAfter: 4 });
}

// Big number with a label under it.
function stat(slide, x, y, w, value, label, color = C.text2) {
	slide.addText(value, { x, y, w, h: 1.0, fontSize: 54, bold: true, color, fontFace: THEME.headFontFace, margin: 0, isTextBox: true });
	slide.addText(label, { x, y: y + 1.0, w, h: 0.8, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true });
}

function table(slide, header, rows, box, colW, highlightRows = []) {
	const head = header.map((h) => ({ text: h, options: { bold: true, color: C.background1, fill: { color: C.text2 } } }));
	const body = rows.map((r, i) => r.map((c) => ({
		text: String(c),
		options: highlightRows.includes(i) ? { bold: true, fill: { color: C.background2 } } : {},
	})));
	slide.addTable([head, ...body], {
		...box, colW, fontSize: 13, color: C.text1, fontFace: THEME.bodyFontFace,
		border: { type: "solid", pt: 0.5, color: HEX.lt2 }, margin: [0.04, 0.08, 0.04, 0.08], valign: "middle",
	});
}

const note = (slide, x, y, w, text) => slide.addText(text, { x, y, w, h: 0.45, fontSize: 11, color: C.accent5, italic: true, margin: 0, valign: "top", isTextBox: true });
const run = (r) => D.finetuned.find((f) => f.run === r);
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt" };
const axis = { catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, valGridLine: { color: "E4E3DD", size: 0.75 }, catGridLine: { style: "none" } };

const w872 = run("f_whisper_small_872h");
const m2_100 = run("m2_mms_khm_init_100h");
const m2_10 = run("m2_mms_khm_init_10h");
const zsm = D.zero_shot_mms;
const comm = D.community;
const krama = comm.fleurs[0];

// ================================================================ 1 Why
pres.addSection({ title: "Why this study" });
{
	const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Why this study" });
	s.addText("MASTER'S THESIS · PROGRESS UPDATE · DECEMBER 2026", { placeholder: "kicker" });
	s.addText("Fine-Tuning Pretrained Models for Khmer Speech Recognition", { placeholder: "title" });
	s.addText([
		{ text: "Leakage-free evaluation, data scaling and adapter initialisation", options: { breakLine: true, italic: true } },
		{ text: " ", options: { breakLine: true } },
		{ text: "Sem Chitra  ·  Advisor: Dr. Mao Makara", options: { breakLine: true, bold: true } },
		{ text: "Data Science in Computer Science, Royal University of Phnom Penh" },
	], { placeholder: "body" });
	s.addNotes("We are not building a new model; we measure, under controlled conditions, how much pretrained models improve on Khmer when fine-tuned. Since the last update: a comparison with a new community model, the paper in English and Khmer, and the demo app.");
}
{
	const s = content("Khmer ASR results are not comparable: we run a controlled study", "Why this study");
	bullets(s, [
		"Zero-shot Whisper-large-v3 is reported at 103% CER on FLEURS Khmer.",
		"Published Khmer numbers use different test sets, text normalization and training data.",
		"Gap: no controlled study of modern pretrained models fine-tuned on Khmer.",
	], { x: M, y: 1.55, w: 5.4, h: 3.2 });
	note(s, M, 6.1, 5.4, "CER = character error rate, the primary metric: Khmer has no spaces between words, so WER is unreliable.");
	const rq = [
		["RQ1", "How much does fine-tuning reduce CER vs. the same model zero-shot?"],
		["RQ2", "How does the amount of training data affect CER?"],
		["RQ3", "Does one Khmer-specific strategy help beyond plain fine-tuning?"],
		["RQ4", "How do CTC and encoder-decoder models compare?"],
	];
	rq.forEach(([k, q], i) => card(s, 6.6, 1.55 + i * 1.3, 6.1, 1.15, k, q, C.accent1, `rq${i + 1}`));
	s.addNotes("Four research questions; every one now has a result (see the plan slide).");
}

// ================================================================ 2 Data
pres.addSection({ title: "Data and protocol" });
{
	const s = content("The dataset card was wrong: we audited all 4,447 files", "Data and protocol");
	table(s, ["Item", "Card says", "Our audit"], [
		["Utterances", "450,396", "450,396"],
		["Total audio", "727.94 h", "1,073.9 h"],
		["Speakers", "12", "20 (9 F, 11 M)"],
		["Unique sentences", "not stated", "112,516"],
		["Sample rate", "16 kHz", "16 kHz, but 71 files at 48 kHz"],
	], { x: M, y: 1.55, w: 5.6 }, [1.7, 1.4, 2.5]);
	note(s, M, 4.5, 5.6, "Digital Divide Data Khmer ASR Cultural Dataset (CC BY-SA 4.0), revision e872b0c. The audit reads metadata only: no 128 GB download.");
	const sp = D.speakers;
	const roleHex = { train: HEX.accent1, test: HEX.accent2, excluded: HEX.accent5 };
	s.addChart(pres.charts.BAR, [{ name: "Hours", labels: sp.map((x) => x.id), values: sp.map((x) => x.hours) }], {
		x: 6.5, y: 1.45, w: 6.25, h: 4.95, barDir: "bar", barGapWidthPct: 40,
		chartColors: sp.map((x) => roleHex[x.role]), valAxisLogScaleBase: 10, valAxisMinVal: 0.01,
		catAxisOrientation: "maxMin", catAxisLabelPos: "low", valAxisCrossesAt: 0.01, showLegend: false,
		showTitle: true, title: "Hours of audio per speaker (log scale)", titleFontSize: 13, titleColor: HEX.dk1,
		...axis, catAxisLabelFontSize: 9, ...chartText, objectName: "speaker hours",
	});
	s.addText([
		{ text: "■ ", options: { color: C.accent1 } }, { text: "Train speaker     " },
		{ text: "■ ", options: { color: C.accent2 } }, { text: "Test speaker     " },
		{ text: "■ ", options: { color: C.accent5 } }, { text: "Not used" },
	], { x: 6.5, y: 6.4, w: 6.25, h: 0.35, fontSize: 12, color: C.text1, align: "center", margin: 0, isTextBox: true });
	s.addNotes("Speakers are very unbalanced: the top three hold 61% of the audio and three speakers have only 16 clips each. Orange: the four test speakers. Grey: the one speaker the split excludes.");
}
{
	const s = content("Every sentence is read by four different speakers", "Data and protocol");
	stat(s, M, 1.7, 3.2, "4×", "112,487 of 112,516 sentences are read by exactly four speakers (two female, two male)", C.accent2);
	card(s, 4.6, 1.7, 8.1, 1.4, "Why it matters", "A random train/test split puts the same sentences in both sets: the model is graded partly on text it has already memorized.", C.text2, "why");
	card(s, 4.6, 3.3, 8.1, 1.4, "Consequence", "The test set must hold out both speakers and every sentence they read. The dataset card does not mention this.", C.accent2, "consequence");
	s.addNotes("This is the most important design constraint of the thesis, and it is also why community models trained on this corpus cannot be ranked on a test set drawn from it.");
}
{
	const s = content("Split option D: unseen speakers and unseen sentences", "Data and protocol");
	bullets(s, [
		"4 test speakers: 2 female, 2 male, aged 23–60",
		"Every sentence they read is removed from training",
		"Leakage checks run on every build",
		"Side effect: speaker m-adt4-0002 (5.95 h) drops out of training",
		"673 bad clips dropped (missing duration, < 0.5 s or > 30 s)",
	], { x: M, y: 1.55, w: 5.3, h: 4.2 });
	table(s, ["Split", "Clips", "Hours", "Purpose"], [
		["Train", "376,255", "872.0", "Fine-tuning"],
		["Validation", "1,288", "3.0", "Pick checkpoints"],
		["Test", "3,712", "10.0", "Final results"],
		["Test, seen speakers", "1,891", "5.0", "Unseen sentences only"],
	], { x: 6.3, y: 1.6, w: 6.4 }, [2.0, 1.2, 0.9, 2.3]);
	note(s, 6.3, 4.1, 6.4, "Provisional: the test set is locked only after Dr. Mao approves option D.");
	s.addNotes("Compared with options A–C, D covers both genders and a wide age range while keeping 872 h for training.");
}
{
	const s = content("One Khmer text normalization for training and scoring", "Data and protocol");
	table(s, ["Found in the transcripts", "Sentences", "Rule"], [
		["Invisible zero-width characters", "6,233", "Remove"],
		["Punctuation ( ។ ៖ \" « » ( ) , - )", "—", "Remove (not spoken)"],
		["Spoken symbols % & # @ and repeat sign ៗ", "—", "Keep (read aloud)"],
		["Arabic digits / Khmer digits", "85 / 4,475", "Map to Khmer digits"],
		["Latin words (\"vitamin A\")", "1,642", "Keep, lowercased"],
		["Characters typed in a legacy order", "≈ 880", "Reorder to standard"],
	], { x: M, y: 1.55, w: 8.2 }, [4.0, 1.5, 2.7]);
	card(s, 9.2, 1.55, 3.5, 1.75, "Space-free CER", "Khmer word spacing is optional and inconsistent, so the primary CER ignores spaces.", C.accent1, "space-free");
	card(s, 9.2, 3.5, 3.5, 2.0, "Protocol v2 ready", `Merges subscript ដ = subscript ត, and ឲ្យ = ឱ្យ. Lowers test CER 2–8% (Whisper 872 h ${pct(D.v2.f_whisper_small_872h[0])} → ${pct(D.v2.f_whisper_small_872h[1])}); no ranking changes.`, C.accent3, "v2");
	s.addNotes("Rules come from the full inventory of 190 distinct characters. Version 2 is implemented as an option; adopting it is the advisor's decision before the test set is locked.");
}

// ================================================================ 3 Results
pres.addSection({ title: "Results" });
{
	const s = content("Zero-shot: MMS is already usable, Whisper fails", "Results");
	const mms = D.zero_shot[0];
	stat(s, M, 1.6, 3.6, pct(mms.cer, 1), `MMS-1B with its Khmer adapter, full test set (95% CI ${mms.ci[0]}–${mms.ci[1]}%)`, C.accent1);
	table(s, ["Model", "Clips", "CER", "95% CI"], D.zero_shot.map((z) => [z.model, z.clips.toLocaleString("en-US"), pct(z.cer, 1), `${z.ci[0]}–${z.ci[1]}`]),
		{ x: 4.8, y: 1.6, w: 7.9 }, [3.6, 1.1, 1.3, 1.9], [0]);
	note(s, 4.8, 4.1, 7.9, "CER above 100%: more wrong characters than the reference has. Whisper repeats one character until its token limit. Whisper is scored on a seeded 400-clip sample (looping makes the full set ≈ 16 GPU-hours).");
	s.addNotes("MMS is strong without any training. Its released Khmer vocabulary has no symbols for the digits ៤ ៦ ៨ ៩, so it can never write them.");
}
{
	const s = content("Why Whisper fails: it hears Khmer but cannot write it", "Results");
	table(s, ["Model", "Detected as Khmer", "Detected as other", "fp16 = fp32"], [
		["Whisper small", "38 / 40", "Vietnamese 2", "38 / 40"],
		["Whisper medium", "39 / 40", "Vietnamese 1", "40 / 40"],
		["Whisper large-v3-turbo", "0 / 40", "Vietnamese 29, Thai 10, Indonesian 1", "39 / 40"],
	], { x: M, y: 1.6, w: 12.1 }, [3.2, 2.4, 4.3, 2.2]);
	card(s, M, 3.4, 5.9, 1.3, "Not a precision bug", "fp16 and fp32 decoding give the same output on almost every clip.", C.text2, "precision");
	card(s, 6.8, 3.4, 5.9, 1.3, "A writing gap", "Small and medium identify Khmer, then still loop. That is what fine-tuning must fix.", C.accent2, "gap");
	note(s, M, 4.95, 12, "40 test clips (10 per speaker, seed 42); language detected with no language forced.");
	s.addNotes("An earlier one-clip check suggested every Whisper model mistakes Khmer for Vietnamese; the 40-clip check showed only turbo does.");
}
{
	const s = content("A data bug we caught: 71 files are 48 kHz, not 16 kHz", "Results");
	stat(s, M, 1.7, 3.0, "11.6%", "MMS CER before the fix", C.accent5);
	stat(s, 3.9, 1.7, 3.0, "9.7%", "MMS CER after resampling", C.accent3);
	bullets(s, [
		"Symptom: one test speaker scored 19% CER, the others 7–10%.",
		"Cause: one upload batch is recorded at 48 kHz although the dataset declares 16 kHz; reading raw bytes plays those clips at one third speed.",
		"Fix: all audio resampled to 16 kHz; evaluation refuses other rates; the audit checks every batch.",
	], { x: 7.2, y: 1.6, w: 5.5, h: 4.6 });
	note(s, M, 4.3, 6.2, "Affected: 129 test clips, 27 seen-speaker clips, 1,794 training clips (4.9 h). All models were rerun.");
	s.addNotes("A contribution in itself: anyone decoding this dataset's raw audio without resampling silently feeds these clips at the wrong speed.");
}
{
	const tr = D.training;
	const s = content("How we trained: same recipe, very different amounts of the model", "Results");
	stat(s, M, 1.6, 3.4, `${tr.whisper_total_m}M`, `Whisper small: all ${tr.whisper_total_m}M parameters trained (full fine-tuning)`, C.accent2);
	stat(s, M, 3.6, 3.4, `${tr.mms_trainable_m}M`, `MMS-1B: adapter + output layer trained, ${tr.mms_total_m}M base frozen (${(tr.mms_trainable_m / tr.mms_total_m * 100).toFixed(2)}%)`, C.accent1);
	table(s, ["Setting", "Whisper small", "MMS-1B (new adapter, M2)"], [
		["Epochs (10 / 50 / 100 h)", `${tr.subset_epochs}`, "same"],
		["Steps (10 / 50 / 100 h)", tr.subset_steps.map((x) => x.toLocaleString("en-US")).join(" / "), "same"],
		["Full data (872 h)", `${tr.full_steps.toLocaleString("en-US")} steps, ${tr.full_epochs} epochs`, "not trained"],
		["Learning rate", Number(tr.lr.whisper).toExponential(), Number(tr.lr.mms).toExponential()],
		["Optimizer", "AdamW (library defaults)", "same"],
		["Batch / warm-up", `${tr.batch} clips / ${tr.warmup} steps, then linear decay`, "same"],
		["Precision", "fp16 + gradient checkpointing", "same"],
		["Checkpoint", "lowest validation CER", "same"],
	], { x: 4.6, y: 1.55, w: 8.1 }, [2.4, 3.2, 2.5]);
	note(s, 4.6, 4.75, 8.1, "Epoch = one pass over the training subset. Same epochs at every size, so only the amount of data changes. Source: run_info.json of each run.");
	s.addNotes(`Whisper updates every weight; MMS updates a ${tr.mms_trainable_m}M adapter on a frozen 1B model. This difference explains a lot: Whisper is data-hungry but strongest in domain, and it learns the training voices (27–34% better on seen speakers); MMS changes less and stays robust out of domain. MMS is still slower per step because every step runs its 1B encoder.`);
}
{
	const s = content("Fine-tuning works: Whisper leads in domain, MMS out of domain", "Results");
	const rows = D.finetuned.filter((f) => f.family === "whisper" || f.family === "mms").map((f) =>
		[f.label, `${f.hours} h`, pct(f.test), pct(f.fleurs), `${f.train_min} min`]);
	table(s, ["Model", "Data", "Test CER", "FLEURS CER", "Training"], [
		["MMS-1B zero-shot", "—", pct(zsm.test), pct(zsm.fleurs), "—"], ...rows,
	], { x: M, y: 1.55, w: 8.0 }, [2.4, 1.0, 1.6, 1.6, 1.4]);
	card(s, 9.0, 1.55, 3.7, 1.75, "RQ1 answered", `Whisper small: >100% zero-shot → ${pct(run("s_whisper_small_100h").test)} at 100 h. MMS: ${pct(zsm.test)} → ${pct(run("s_mms_100h").test)}.`, C.accent3, "rq1");
	card(s, 9.0, 3.5, 3.7, 1.75, "RQ4: it depends", `Test set: Whisper wins at 100 h. FLEURS: MMS wins at every size (${pct(run("s_mms_100h").fleurs)} vs ${pct(run("s_whisper_small_100h").fleurs)}).`, C.accent2, "rq4");
	note(s, M, 5.3, 8, "Test: 3,712 clips, unseen speakers + sentences · FLEURS: 771 clips · 3.5 epochs per run on one A40.");
	s.addNotes("At 50 h MMS is slightly but significantly better (paired test); at 100 h Whisper is significantly better. A same-corpus test set alone would have picked the wrong model for other speech.");
}
{
	const s = content("More data keeps helping; the test set alone overstates quality", "Results");
	const fam = (f) => D.finetuned.filter((x) => x.family === f).sort((a, b) => a.hours - b.hours);
	const at = (rows, h, k) => { const r = rows.find((x) => x.hours === h); return r ? r[k] : null; };
	const H = [10, 50, 100];
	for (const [k, title, x] of [["test", "Test set (unseen speakers)", M], ["fleurs", "FLEURS (out of domain)", 6.75]]) {
		const series = [
			{ name: "Whisper small", labels: H.map((h) => `${h} h`), values: H.map((h) => at(fam("whisper"), h, k)) },
			{ name: "MMS, new adapter", labels: H.map((h) => `${h} h`), values: H.map((h) => at(fam("mms"), h, k)) },
			{ name: "MMS, Meta adapter (M2)", labels: H.map((h) => `${h} h`), values: H.map((h) => at(fam("mms_khm"), h, k)) },
		];
		s.addChart(pres.charts.LINE, series, {
			x, y: 1.45, w: 5.95, h: 4.3, chartColors: [HEX.accent2, HEX.accent1, HEX.accent3], lineSize: 2.5,
			lineDataSymbol: "circle", lineDataSymbolSize: 8, displayBlanksAs: "span", valAxisMinVal: 0,
						showTitle: true, title, titleFontSize: 13, titleColor: HEX.dk1, showLegend: k === "test", legendPos: "b", legendFontSize: 11,
			valAxisTitle: "CER (%)", showValAxisTitle: true, valAxisTitleFontSize: 11, valAxisTitleColor: HEX.dk1,
			...axis, ...chartText, objectName: `scaling ${k}`,
		});
	}
	note(s, M, 5.95, 12.1, `Whisper small on all 872 h (one pass): ${pct(w872.test)} test, ${pct(w872.fleurs)} FLEURS. Zero-shot MMS: ${pct(zsm.test)} test, ${pct(zsm.fleurs)} FLEURS. Nested subsets (10 ⊂ 50 ⊂ 100 h), 3.5 passes each.`);
	s.addNotes("RQ2: data quantity matters a lot for Whisper, which learns to write Khmer from scratch, and less for MMS, which already knew Khmer. Even with almost nine times more data, Whisper stays behind MMS on FLEURS.");
}
{
	const s = content("M2: starting from Meta's Khmer adapter helps at every size", "Results");
	const n10 = run("m1_mms"), n100 = run("s_mms_100h");
	table(s, ["Data", "Adapter start", "Test", "Seen speakers", "FLEURS"], [
		["—", "Zero-shot (Meta's adapter)", pct(zsm.test), pct(zsm.seen), pct(zsm.fleurs)],
		["10 h", "New adapter", pct(n10.test), "—", pct(n10.fleurs)],
		["10 h", "Meta's adapter (M2)", pct(m2_10.test), pct(m2_10.seen), pct(m2_10.fleurs)],
		["100 h", "New adapter", pct(n100.test), pct(n100.seen), pct(n100.fleurs)],
		["100 h", "Meta's adapter (M2)", pct(m2_100.test), pct(m2_100.seen), pct(m2_100.fleurs)],
	], { x: M, y: 1.55, w: 8.1 }, [1.0, 2.9, 1.4, 1.4, 1.4], [2, 4]);
	stat(s, 9.1, 1.55, 3.6, pct(m2_100.fleurs), `FLEURS at 100 h: the first fine-tuned model better than zero-shot out of domain (${D.m2_vs_new.m2_100_vs_zero_shot_fleurs[0]} points)`, C.accent3);
	const d = D.m2_vs_new;
	note(s, M, 4.6, 8.1, `Paired test, same clips: M2 is better by ${-d["10"].test[0]} / ${-d["10"].fleurs[0]} points (test / FLEURS) at 10 h and ${-d["100"].test[0]} / ${-d["100"].fleurs[0]} at 100 h; every interval excludes zero. A second seed moves 10 h results by ≤ 0.16 points.`);
	s.addNotes("RQ3: only the initialisation changes — same data, steps and learning rate, no extra training cost.");
}
{
	const s = content("Whisper learns the voices: testing on new speakers is essential", "Results");
	const rowsS = [["MMS-1B zero-shot", "—", zsm.test, zsm.seen], ["MMS-1B, new adapter", "100 h", run("s_mms_100h").test, run("s_mms_100h").seen],
		["MMS-1B, M2", "100 h", m2_100.test, m2_100.seen], ["Whisper small", "100 h", run("s_whisper_small_100h").test, run("s_whisper_small_100h").seen],
		["Whisper small", "872 h", w872.test, w872.seen]];
	table(s, ["Model", "Data", "New speakers", "Seen speakers", "Change"], rowsS.map(([m, h, t, se]) =>
		[m, h, pct(t), pct(se), `${se / t - 1 >= 0 ? "+" : "−"}${Math.abs(Math.round((se / t - 1) * 100))}%`]),
		{ x: M, y: 1.55, w: 7.9 }, [2.6, 1.0, 1.5, 1.5, 1.3], [4]);
	card(s, 8.9, 1.55, 3.8, 1.7, "Best in domain", `Whisper on all 872 h: ${pct(w872.test)} on new speakers. A random split would flatter it by about a third.`, C.accent2, "best");
	card(s, 8.9, 3.45, 3.8, 1.2, "Still behind out of domain", `${pct(w872.fleurs)} FLEURS vs ${pct(m2_100.fleurs)} for M2.`, C.accent1, "ood");
	note(s, M, 4.75, 7.9, "New speakers: test set, 3,712 clips · seen speakers: new sentences read by training speakers, 1,891 clips.");
	s.addNotes("Zero-shot MMS scores the same on both sets, as expected. Full fine-tuning learns the training voices; a small adapter learns them much less.");
}
{
	const s = content("Top errors: spelling variants, then digits and English words", "Results");
	const order = ["consonant", "dependent vowel", "coeng (subscript)", "diacritic / sign", "digit", "latin"];
	const label = { consonant: "Consonant", "dependent vowel": "Dependent vowel", "coeng (subscript)": "Subscript (coeng)", "diacritic / sign": "Diacritic / sign", digit: "Digit", latin: "Latin letter" };
	const ec = order.map((c) => D.error_classes.find((e) => e.class === c));
	table(s, ["Character class", "Chars", "MMS 0-shot", "M2 100 h", "Whisper 872 h"],
		ec.map((e) => [label[e.class], e.chars.toLocaleString("en-US"), `${e.zero_shot.toFixed(1)}%`, `${e.m2.toFixed(1)}%`, `${e.whisper872.toFixed(1)}%`]),
		{ x: M, y: 1.55, w: 7.6 }, [2.4, 1.3, 1.3, 1.3, 1.3]);
	card(s, 8.5, 1.55, 4.2, 1.55, "#1 and #2 for every model", "Subscript ដ vs ត, and ឲ្យ vs ឱ្យ: both spellings are used in the corpus.", C.text2, "variants");
	card(s, 8.5, 3.25, 4.2, 1.55, "English words", "Whisper writes 62% of Latin letters in Khmer script.", C.accent2, "english");
	card(s, 8.5, 4.95, 4.2, 1.55, "Long transcripts", "24 clips too long for Whisper: 15.3% vs 6.2% for M2.", C.accent1, "long");
	note(s, M, 5.3, 7.6, "Test set; error rate = (S + D + I) / N per class, from saved predictions at no GPU cost.");
	s.addNotes("The same English-word weakness shows up again on FLEURS, next slide.");
}
{
	const s = content("New: a community model with 16× more data wins on FLEURS", "Results");
	s.addChart(pres.charts.BAR, [
		{ name: `Khmer-only clips (${krama.n - krama.n_latin})`, labels: comm.fleurs.map((r) => r.model), values: comm.fleurs.map((r) => r.khmer_only) },
		{ name: `Clips with English in Latin letters (${krama.n_latin})`, labels: comm.fleurs.map((r) => r.model), values: comm.fleurs.map((r) => r.with_latin) },
	], {
		x: M, y: 1.45, w: 7.4, h: 5.2, barDir: "bar", barGrouping: "clustered", barGapWidthPct: 60,
		chartColors: [HEX.accent4, HEX.accent5], catAxisOrientation: "maxMin", valAxisMinVal: 0,
		showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelFormatCode: "0.0", dataLabelColor: HEX.dk1,
		showLegend: true, legendPos: "b", legendFontSize: 11, showTitle: true, title: "FLEURS CER (%), our protocol", titleFontSize: 13, titleColor: HEX.dk1,
		...axis, ...chartText, objectName: "community fleurs",
	});
	stat(s, 8.4, 1.5, 4.3, pct(krama.all), `Krama on all ${krama.n} FLEURS clips, ${-comm.krama_minus_m2[0]} points better than our best (M2, paired CI ${-comm.krama_minus_m2[2]}–${-comm.krama_minus_m2[1]})`, C.accent4);
	card(s, 8.4, 3.65, 4.3, 1.45, "Fair on FLEURS only", (comm.krama_test_cer === null ? "Krama trained on all of our corpus, incl. our test speakers and sentences." : `It trained on all of our corpus, so its ${comm.krama_test_cer.toFixed(2)}% on our test set is not comparable.`), C.text2, "fair");
	card(s, 8.4, 5.2, 4.3, 1.45, "English words cost everyone", `${krama.n_latin} of ${krama.n} references contain Latin text: every model scores 19–27% there.`, C.accent2, "latin");
	s.addNotes(`Krama (Nukthean, Nov 2026): 343M parameters, 1,569 h from 8 sources. We ran its INT8 ONNX encoder with our own loader (its Python code was not run), greedy decoding, ${comm.krama_minutes} min on the laptop CPU. On Khmer-only clips it scores ${pct(krama.khmer_only)}, matching its card's 6.50%, which confirms our loader. Consistent with RQ2: more and more varied data still pays.`);
}

// ================================================================ 4 Status
pres.addSection({ title: "Status and next steps" });
{
	const s = content("Every research question has a result", "Status and next steps");
	table(s, ["ID", "Experiment", "Result", "Status"], [
		["M0", "Zero-shot baselines, 4 models", `MMS ${pct(zsm.test)}, Whisper > 100%`, "Done"],
		["M1", "Fine-tune Whisper small and MMS-1B (RQ1)", "Both improve", "Done"],
		["S", "10 / 50 / 100 h, then all 872 h (RQ2)", `Whisper ${pct(w872.test)}`, "Done"],
		["M2", "Start from Meta's Khmer adapter (RQ3)", `FLEURS ${pct(m2_100.fleurs)}`, "Done"],
		["M3", "CTC vs encoder-decoder (RQ4)", "Depends on domain", "Done"],
		["+", "Error analysis; normalization v2", "Spelling variants #1", "Done"],
		["+", "Community model on FLEURS", `Krama ${pct(krama.all)}`, comm.krama_test_cer === null ? "Test set running" : "Done"],
		["opt.", "M2 on all 872 h", "Likely best out of domain", "Blocked: dataset gated"],
	], { x: M, y: 1.55, w: 12.1 }, [0.8, 4.9, 3.6, 2.8]);
	note(s, M, 5.95, 12.1, `${D.training_runs} training runs, ${D.training_cost_usd.toFixed(2)} USD of training GPU time; all logs in git, all weights in a private Hugging Face repo.`);
	s.addNotes("Since November the dataset has been gated on Hugging Face with manual approval: access has been requested. Everything already run is unaffected; only new downloads need approval.");
}
{
	const s = content("Writing and tools are ahead of plan", "Status and next steps");
	card(s, M, 1.55, 3.85, 1.7, "Paper draft", "English and Khmer versions, built from the result files (all numbers regenerate).", C.accent1, "paper");
	card(s, 4.74, 1.55, 3.85, 1.7, "Thesis draft", "Chapters 1–6, abstract (English + Khmer), compiled to Word.", C.accent3, "thesis");
	card(s, 8.88, 1.55, 3.85, 1.7, "Demo app", "Compare models on uploaded or live audio; timed Khmer subtitles (SRT/VTT) for video.", C.accent2, "demo");
	bullets(s, [
		"Reports 1–6 and every decision logged (docs/decisions.md).",
		"Literature review updated with the late-2026 Khmer models.",
		"Subtitle timing is a demo feature, not an evaluated result.",
	], { x: M, y: 3.6, w: 12.1, h: 2.2 });
	s.addNotes("The demo runs locally: FastAPI back end, React front end. The subtitles tab uses CTC forced alignment with the M2 model.");
}
{
	const s = content("Timeline to submission at the end of February 2027", "Status and next steps");
	table(s, ["Dates", "Work", "Status"], [
		["22 Oct – 4 Nov", "Literature, proposal, audit, baselines", "Done"],
		["28 Oct – 1 Nov", "M1, data scaling, M2, full-data model", "Done"],
		["Nov – Dec", "Error analysis, normalization v2, paper (EN + KM), thesis draft, demo", "Done"],
		["Dec", "Community-model benchmark (done); lock test set with Dr. Mao", "In progress"],
		["Dec – Jan", "Optional M2 on 872 h (needs dataset access)", "Waiting"],
		["Jan – 24 Feb", "Revise thesis, defense slides", "Planned"],
	], { x: M, y: 1.55, w: 8.2 }, [1.9, 4.6, 1.7]);
	stat(s, 9.3, 1.6, 3.4, `$${D.training_cost_usd.toFixed(2)}`, `training GPU cost for all ${D.training_runs} runs (A40 at $0.59/h); budget cap $200`, C.accent3);
	s.addNotes("The deadline is assumed from last year; the official date and template still need confirming.");
}
{
	const s = content("Decisions needed from Dr. Mao Makara", "Status and next steps");
	const qs = [
		["1", "Lock the test set: split option D, and normalization v1 or v2 (merging subscript ដ/ត and ឲ្យ/ឱ្យ)?"],
		["2", "Is Meta's Khmer adapter (M2) enough as the Khmer-specific strategy?"],
		["3", "Is the controlled comparison, plus the community benchmark, enough of a contribution?"],
		["4", "Official deadline, thesis template, and number style for the Khmer text?"],
	];
	qs.forEach(([n, q], i) => {
		const y = 1.6 + i * 1.25;
		s.addShape(pres.shapes.OVAL, { x: M, y: y + 0.1, w: 0.75, h: 0.75, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: `q${n} badge` });
		s.addText(n, { x: M, y: y + 0.1, w: 0.75, h: 0.75, fontSize: 22, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
		s.addText(q, { x: M + 1.0, y, w: 11.1, h: 0.95, fontSize: 18, color: C.text1, valign: "middle", isTextBox: true });
	});
	s.addNotes("Normalization v2 lowers every model's CER by 2–8% without changing any ranking, but every number must be recomputed, so decide it before locking.");
}

(async () => {
	await pres.writeFile({ fileName: OUT });
	await applyTheme(OUT, THEME);
	console.log(OUT);
})();
