// Build the research presentation in Dr. Chhim Bunchhun's RUPP slide format, from deck_data.json.
//
//   python paper/slides/export_deck_data.py
//   set NODE_PATH=C:\AI-Research\presentation\pptx_build\node_modules
//   set APPLY_THEME=<pptx skill>\scripts\apply_theme.js
//   node paper/slides/build_defense_deck.js   ->  paper/slides/khmer_asr_presentation.pptx
//
// Layout copied from the advisor's template (docs/sample/ChhimBunchhun/Format_pp.pptx, git-ignored):
// navy title bar with the RUPP emblem, light-yellow footer with the lecturer's name and a ring
// around the slide number. Section order follows the template: Introduction, Literature Review,
// Methodology, Result, Discussion, Conclusion. Every result number comes from deck_data.json;
// published numbers from other studies are taken from the literature review (Chapter 2).
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.APPLY_THEME);

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));
const OUT = path.join(__dirname, "khmer_asr_presentation.pptx");
const ASSETS = path.join(__dirname, "..", "assets"); // RUPP images from the template (git-ignored)
const img = (f) => path.join(ASSETS, f);

// Navy and yellow from the template; model colours match the paper (MMS blue, Whisper orange,
// M2 green, community purple).
const THEME = {
	name: "RUPP Research Presentation",
	headFontFace: "Calibri",
	bodyFontFace: "Calibri",
	colors: {
		dk1: "1B1F2A", lt1: "FFFFFF", dk2: "064064", lt2: "EEF3F7",
		accent1: "2A78D6", accent2: "EB6834", accent3: "1A9E77",
		accent4: "7B4FC9", accent5: "7F7F7F", accent6: "FFE699",
		hlink: "0070C0", folHlink: "7B4FC9",
	},
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in, as the template
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "An Experimental Study of Fine-Tuning Strategies for Pretrained Models in Khmer ASR";
pres.author = "Sem Chitra";
const C = pres.SchemeColor;

const W = 13.333;
const M = 0.5;
const TOP = 1.05; // first content row, below the title bar

// ---------------------------------------------------------------- layouts (from the template)
pres.defineSlideMaster({
	title: "TITLE",
	background: { color: C.background1 },
	objects: [
		{ image: { path: img("rupp_emblem.png"), x: 1.56, y: 0.65, w: 0.88, h: 0.89 } },
		{ text: { text: "ROYAL UNIVERSITY OF PHNOM PENH", options: { x: 2.54, y: 0.69, w: 9.26, h: 0.86, fontSize: 32, bold: true, color: C.text2, valign: "middle", margin: 0 } } },
		{ placeholder: { options: { name: "title", type: "title", x: 0.9, y: 2.2, w: 11.5, h: 1.9, fontSize: 32, bold: true, color: C.accent1, align: "center", valign: "middle" }, text: "" } },
		{ placeholder: { options: { name: "body", type: "body", x: 0.9, y: 4.3, w: 11.5, h: 2.6, fontSize: 18, color: C.text1, align: "center", valign: "top" }, text: "" } },
	],
});
pres.defineSlideMaster({
	title: "CONTENT",
	background: { color: C.background1 },
	margin: [0.9, 0.5, 0.7, 0.5],
	objects: [
		{ rect: { x: 0, y: 0, w: W, h: 0.77, fill: { color: C.text2 }, line: { color: C.text2 } } },
		{ image: { path: img("rupp_emblem_bar.png"), x: 12.26, y: 0, w: 1.07, h: 0.77 } },
		{ placeholder: { options: { name: "title", type: "title", x: 0.25, y: 0, w: 11.9, h: 0.77, fontSize: 24, color: C.background1, valign: "middle", align: "left" }, text: "" } },
		{ rect: { x: 0, y: 7.05, w: W, h: 0.45, fill: { color: C.accent6 }, line: { color: C.accent6 } } },
		{ text: { text: "Lecturer: Chhim Bunchhun", options: { x: 0.3, y: 7.05, w: 6, h: 0.45, fontSize: 12, color: C.text1, valign: "middle", margin: 0 } } },
		{ image: { path: img("rupp_ring.png"), x: 12.58, y: 7.05, w: 0.45, h: 0.45 } },
	],
	slideNumber: { x: 12.58, y: 7.05, w: 0.45, h: 0.45, fontSize: 12, color: C.text1, align: "center", valign: "middle" },
});

// ---------------------------------------------------------------- helpers
const pct = (x, d = 2) => `${x.toFixed(d)}%`;
const BODY = { fontSize: 18, color: C.text1, valign: "top", isTextBox: true };
let section = "";
function content(title) {
	const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
	s.addText(title, { placeholder: "title" });
	return s;
}
function newSection(title) {
	section = title;
	pres.addSection({ title });
}
// items: strings, or [text, level] for a sub-point
function bullets(slide, items, box, size = 18) {
	slide.addText(items.map((it, i) => {
		const [t, lvl] = Array.isArray(it) ? it : [it, 0];
		return {
			text: t,
			options: { bullet: lvl ? { code: "25E6" } : true, indentLevel: lvl, fontSize: lvl ? size - 2 : size, breakLine: i < items.length - 1, paraSpaceAfter: lvl ? 4 : 8 },
		};
	}), { ...BODY, ...box });
}
function card(slide, x, y, w, h, head, body, accent = C.text2, name = "card", size = 14) {
	slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
		x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: name,
	});
	slide.addText([
		{ text: head, options: { bold: true, fontSize: size + 3, color: accent, breakLine: true } },
		{ text: body, options: { fontSize: size, color: C.text1 } },
	], { x: x + 0.2, y: y + 0.12, w: w - 0.4, h: h - 0.24, valign: "top", isTextBox: true, paraSpaceAfter: 4 });
}
function stat(slide, x, y, w, value, label, color = C.text2) {
	slide.addText(value, { x, y, w, h: 0.95, fontSize: 50, bold: true, color, margin: 0, isTextBox: true });
	slide.addText(label, { x, y: y + 0.95, w, h: 0.9, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true });
}
function table(slide, header, rows, box, colW, highlightRows = [], fontSize = 14) {
	const head = header.map((h) => ({ text: h, options: { bold: true, color: C.background1, fill: { color: C.text2 } } }));
	const body = rows.map((r, i) => r.map((c) => ({
		text: String(c),
		options: highlightRows.includes(i) ? { bold: true, fill: { color: C.background2 } } : {},
	})));
	slide.addTable([head, ...body], {
		...box, colW, fontSize, color: C.text1, fontFace: THEME.bodyFontFace,
		border: { type: "solid", pt: 0.5, color: "C9D3DC" }, margin: [0.04, 0.08, 0.04, 0.08], valign: "middle",
	});
}
const note = (slide, x, y, w, text, h = 0.5) => slide.addText(text, { x, y, w, h, fontSize: 12, color: C.accent5, italic: true, margin: 0, valign: "top", isTextBox: true });
const run = (r) => D.finetuned.find((f) => f.run === r);
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt" };
const axis = { catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, valAxisLabelFontSize: 12, valGridLine: { color: "E4E3DD", size: 0.75 }, catGridLine: { style: "none" } };
// A numbered step box with an arrow to the next one (methodology pipeline).
function flow(slide, steps, y, h = 1.25) {
	const gap = 0.32, w = (W - 2 * M - gap * (steps.length - 1)) / steps.length;
	steps.forEach(([head, body], i) => {
		const x = M + i * (w + gap);
		slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: i === steps.length - 1 ? C.accent3 : C.text2 }, line: { color: C.text2 }, objectName: `step ${i + 1}` });
		slide.addText([
			{ text: head, options: { bold: true, fontSize: 14, breakLine: true } },
			{ text: body, options: { fontSize: 11 } },
		], { x: x + 0.08, y, w: w - 0.16, h, color: C.background1, align: "center", valign: "middle", isTextBox: true, margin: 0.04 });
		if (i < steps.length - 1) {
			slide.addShape(pres.shapes.RIGHT_TRIANGLE, { x: x + w + 0.07, y: y + h / 2 - 0.13, w: 0.18, h: 0.26, rotate: 0, fill: { color: C.accent5 }, line: { color: C.accent5 }, flipH: false, objectName: `arrow ${i + 1}` });
		}
	});
}

const w872 = run("f_whisper_small_872h");
const m2_100 = run("m2_mms_khm_init_100h");
const m2_10 = run("m2_mms_khm_init_10h");
const n10 = run("m1_mms");
const n100 = run("s_mms_100h");
const wh100 = run("s_whisper_small_100h");
const zsm = D.zero_shot_mms;
const comm = D.community;
const krama = comm.fleurs[0];
const tr = D.training;

// ================================================================ title + content
newSection("Opening");
{
	const s = pres.addSlide({ masterName: "TITLE", sectionTitle: section });
	s.addText("An Experimental Study of Fine-Tuning Strategies for Pretrained Models in Khmer ASR", { placeholder: "title" });
	s.addText([
		{ text: "A Research Report — Master of Data Science & Engineering", options: { breakLine: true, italic: true } },
		{ text: " ", options: { breakLine: true } },
		{ text: "Presented by: Sem Chitra", options: { breakLine: true, bold: true } },
		{ text: "Supervisor: Dr. Chhim Bunchhun", options: { breakLine: true } },
		{ text: " ", options: { breakLine: true } },
		{ text: "December 2026", options: { fontSize: 16 } },
	], { placeholder: "body" });
	s.addNotes("ASR = automatic speech recognition. The study measures, under controlled and leakage-free conditions, how much fine-tuning strategies improve pretrained speech models on Khmer.");
}
{
	const s = content("Content");
	bullets(s, ["Introduction", "Literature review", "Methodology", "Result", "Discussion", "Conclusion"], { x: M + 0.3, y: TOP + 0.2, w: 6, h: 4.8 }, 22);
	s.addNotes("The order follows the RUPP research report format.");
}

// ================================================================ introduction
newSection("Introduction");
{
	const s = content("INTRODUCTION: Background and motivation");
	bullets(s, [
		"Speech recognition turns spoken audio into text: captions, voice search, accessibility",
		"Large pretrained models now cover Khmer:",
		["Whisper (OpenAI): encoder-decoder, trained on about 680,000 hours of web audio", 1],
		["MMS (Meta): CTC model for 1,107 languages, with a small adapter per language", 1],
		"Out of the box they are weak or unusable on Khmer; fine-tuning on Khmer speech is needed",
		"A large open Khmer corpus now exists: 450,396 clips, 1,074 hours, 20 speakers (Digital Divide Data)",
	], { x: M, y: TOP + 0.1, w: 7.6, h: 5.6 });
	card(s, 8.6, TOP + 0.2, 4.2, 1.8, "Khmer is hard to score", "No spaces between words, subscript consonants and spelling variants: word error rate is unreliable, so CER (character error rate) is used.", C.accent2, "khmer");
	card(s, 8.6, TOP + 2.2, 4.2, 1.8, "Question for developers", "Which model to start from, how much data to collect, and whether a Khmer-specific step is worth it?", C.accent1, "question");
	s.addNotes("CER = character errors (substitutions + deletions + insertions) divided by reference characters. Lower is better.");
}
{
	const s = content("INTRODUCTION: Problem statements");
	const probs = [
		["1", "Results cannot be compared", "Published Khmer numbers use different test sets, text normalization and training data."],
		["2", "Several things change at once", "A reported score mixes the model, the data, its amount and the method: no single effect can be isolated."],
		["3", "Test sets may leak", "In the largest corpus every sentence is read by four speakers: a random split grades models on text they have already seen."],
	];
	probs.forEach(([n, head, body], i) => {
		const y = TOP + 0.15 + i * 1.6;
		s.addShape(pres.shapes.OVAL, { x: M, y: y + 0.2, w: 0.8, h: 0.8, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: `problem ${n}` });
		s.addText(n, { x: M, y: y + 0.2, w: 0.8, h: 0.8, fontSize: 24, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
		s.addText([
			{ text: head, options: { bold: true, fontSize: 20, color: C.text2, breakLine: true } },
			{ text: body, options: { fontSize: 16 } },
		], { x: M + 1.1, y, w: 11.2, h: 1.3, color: C.text1, valign: "middle", isTextBox: true });
	});
	note(s, M, 6.25, 12.3, "Example: zero-shot Whisper-large-v3 scores 103.19% CER on FLEURS Khmer, 25.99% after full fine-tuning (Singh et al., 2026). The DDD corpus has no official split (Digital Divide Data, n.d.).");
	s.addNotes("These three problems are why we run a controlled, leakage-free comparison rather than another single fine-tune.");
}
{
	const s = content("INTRODUCTION: Aim and objectives");
	s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: M, y: TOP + 0.05, w: W - 2 * M, h: 1.05, rectRadius: 0.08, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "aim" });
	s.addText([
		{ text: "Aim: ", options: { bold: true } },
		{ text: "measure, under controlled and leakage-free conditions, how much fine-tuning strategies for pretrained models reduce character errors in Khmer ASR, and which strategy suits which kind of speech." },
	], { x: M + 0.25, y: TOP + 0.05, w: W - 2 * M - 0.5, h: 1.05, fontSize: 17, color: C.background1, valign: "middle", isTextBox: true });
	const rq = [
		["RQ1 Fine-tuning", "How much does fine-tuning reduce CER vs. the same model zero-shot?"],
		["RQ2 Data quantity", "How does the amount of training data (10–872 h) affect CER?"],
		["RQ3 Khmer-specific", "Does starting from Meta's Khmer adapter beat plain fine-tuning?"],
		["RQ4 Model family", "CTC (MMS) vs encoder-decoder (Whisper): in and out of domain?"],
	];
	rq.forEach(([k, q], i) => card(s, M + (i % 2) * 6.25, TOP + 1.35 + Math.floor(i / 2) * 1.45, 6.0, 1.3, k, q, C.accent1, `rq${i + 1}`));
	bullets(s, [
		"Objectives: audit the corpus and build a leakage-free split · one documented normalization and CER · zero-shot baselines · controlled fine-tuning (one variable at a time) · uncertainty and error analysis · open, reproducible code and logs",
	], { x: M, y: TOP + 4.35, w: W - 2 * M, h: 1.5 }, 15);
	s.addNotes("Benefits of the approach: every number is comparable, so a developer can read off which model and how much data to use.");
}
{
	const s = content("INTRODUCTION: Limitation and scope");
	card(s, M, TOP + 0.15, 6.0, 4.9, "Scope", "", C.text2, "scope box");
	bullets(s, [
		"Read Khmer speech (one corpus) + FLEURS as an out-of-domain test",
		"Two model families: Whisper small (full fine-tuning) and MMS-1B (adapter training)",
		"10, 50, 100 h subsets and the full 872 h split",
		"Metric: CER with spaces removed; 95% confidence intervals",
		"Local demo app with Khmer subtitles",
	], { x: M + 0.2, y: TOP + 0.75, w: 5.6, h: 4.2 }, 16);
	card(s, 6.8, TOP + 0.15, 6.0, 4.9, "Limitation", "", C.accent2, "limit box");
	bullets(s, [
		"Spontaneous and conversational speech out of scope",
		"Four test speakers: no conclusions per speaker or gender",
		"Larger Whisper models evaluated zero-shot only (GPU budget)",
		"No word error rate: it would depend on a word segmenter",
		"Budget: about 23 USD of rented GPU time (one NVIDIA A40) for all fine-tuning",
	], { x: 7.0, y: TOP + 0.75, w: 5.6, h: 4.2 }, 16);
	s.addNotes("MMS is licensed for non-commercial use (CC BY-NC 4.0); Whisper is Apache-2.0; the dataset is CC BY-SA 4.0.");
}

// ================================================================ literature review
newSection("Literature review");
{
	const s = content("LITERATURE REVIEW: Previous research");
	table(s, ["Author (year), topic", "Method", "Description", "Result (published)"], [
		["Srun et al. (2022), Khmer ASR", "Convolutional TDNN (hybrid)", "Classic acoustic model for Khmer", "14% relative error reduction vs plain TDNN"],
		["Radford et al. (2022), Whisper", "Encoder-decoder, weak supervision", "≈ 680,000 h of web audio, many languages incl. Khmer", "Multilingual base model"],
		["Pratap et al. (2023), MMS", "wav2vec 2.0 + language adapters", "1,107 languages; released Khmer adapter", "Multilingual base model"],
		["Singh et al. (2026), BuzzASR", "Full fine-tuning, Whisper-large-v3", "One model per language; FLEURS + Common Voice", "Khmer FLEURS CER 103.19% → 25.99%"],
		["Das et al. (2026), Assamese", "Controlled Whisper fine-tuning", "One factor changed at a time, fixed test set", "93.10% relative CER reduction"],
		["Nukthean (2026), Krama (model card)", "343M model, Khmer-cluster decoder", "1,569 h incl. all of the DDD corpus", "6.32% CER FLEURS (beam 5)"],
	], { x: M, y: TOP + 0.1, w: W - 2 * M }, [3.0, 3.0, 3.6, 2.73], [], 16);
	note(s, M, 6.3, 12.3, "Numbers as reported by the authors or model cards, not measured by us. Full references in the report (APA).", 0.4);
	s.addNotes("Peer-reviewed Khmer work is mostly older hybrid systems; the strong recent Khmer models are community model cards that train on the same corpus we test on.");
}
{
	const s = content("LITERATURE REVIEW: Remaining issues");
	table(s, ["Aspect", "Prior Khmer work", "This study"], [
		["Test set", "FLEURS or unstated; no documented split", "Leakage-free split (unseen speakers and sentences) + FLEURS"],
		["Normalization", "Rarely documented", "One protocol from the corpus's full character inventory"],
		["Model families", "One per study", "CTC (MMS) and encoder-decoder (Whisper), same protocol"],
		["Data quantity", "Not varied", "Nested 10 / 50 / 100 h, plus full 872 h"],
		["Khmer-specific strategy", "Not isolated", "Adapter initialization from Meta's Khmer adapter"],
		["Uncertainty", "Single numbers", "Bootstrap intervals, paired tests, second seed"],
		["Speaker familiarity", "Not measured", "Seen- vs unseen-speaker test sets"],
	], { x: M, y: TOP + 0.1, w: 8.6 }, [2.3, 2.7, 3.6], [], 16);
	s.addShape(pres.shapes.RIGHT_ARROW, { x: 9.35, y: TOP + 2.2, w: 0.75, h: 0.55, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "gap arrow" });
	card(s, 10.2, TOP + 1.2, 2.65, 2.6, "Research gap", "No controlled, leakage-free study of modern pretrained models fine-tuned on Khmer.", C.accent2, "gap", 16);
	s.addNotes("This table is Table 2.2 of the report.");
}

// ================================================================ methodology
newSection("Methodology");
{
	const s = content("METHODOLOGY: Research design and timeline");
	flow(s, [
		["1 Audit", "4,447 files, 450,396 clips"],
		["2 Split", "unseen speakers + sentences"],
		["3 Normalize", "one protocol, CER"],
		["4 Baselines", "zero-shot (M0)"],
		["5 Fine-tune", "M1, data scaling, M2"],
		["6 Evaluate", "test, seen, FLEURS"],
	], TOP + 0.1, 1.2);
	note(s, M, TOP + 1.4, 12.3, "Quantitative, experimental design: one variable changed per experiment, all models scored by the same code.", 0.4);
	table(s, ["Period", "Work", "Status"], [
		["Oct 2026", "Literature, proposal, dataset audit, split, zero-shot baselines", "Done"],
		["Oct – Nov 2026", "Fine-tuning: M1, 10/50/100 h, M2, full-data Whisper", "Done"],
		["Nov – Dec 2026", "Error analysis, community-model benchmark, paper (EN + KM), report draft, demo", "Done"],
		["Dec 2026 – Jan 2027", "Lock test set; optional M2 on the full data; revise report", "Next"],
		["Feb 2027", "Final report and defense", "Planned"],
	], { x: M, y: TOP + 2.0, w: W - 2 * M }, [2.6, 8.0, 1.73], [3]);
	s.addNotes("The test set is locked only after supervisor approval; no tuning ever uses it.");
}
{
	const s = content("METHODOLOGY: Dataset and leakage-free split");
	bullets(s, [
		"Digital Divide Data Khmer ASR Cultural Dataset (CC BY-SA 4.0), revision e872b0c",
		"Our audit: 1,073.9 h and 20 speakers (the card says 727.94 h and 12)",
		"112,487 of 112,516 sentences are read by four speakers",
		["→ hold out 4 test speakers and every sentence they read", 1],
		"One upload batch is 48 kHz, not 16 kHz: all audio resampled",
	], { x: M, y: TOP + 0.1, w: 6.2, h: 5.5 }, 16);
	table(s, ["Split", "Clips", "Hours", "Purpose"], [
		["Train", "376,255", "872.0", "Fine-tuning"],
		["Validation", "1,288", "3.0", "Choose checkpoints"],
		["Test (unseen speakers)", "3,712", "10.0", "Final results"],
		["Test, seen speakers", "1,891", "5.0", "Speaker familiarity"],
		["FLEURS Khmer test", "771", "—", "Out of domain"],
	], { x: 6.9, y: TOP + 0.15, w: 5.93 }, [2.4, 1.1, 0.9, 1.53], [2], 14);
	note(s, 6.9, 4.0, 5.93, "Test speakers: 2 female, 2 male, aged 23–60. Leakage checks run on every build.");
	s.addNotes("A random split would put test sentences into training; the split design is the core methodological contribution.");
}
{
	const s = content("METHODOLOGY: Technology stack and system architecture");
	const stack = [
		["Models", "Whisper small (242M), MMS-1B (965M), Hugging Face Transformers"],
		["Back-end", "Python, PyTorch, FastAPI; evaluation package with tests"],
		["Front-end", "React web app: compare models, live captions, subtitles"],
		["Compute", "RunPod NVIDIA A40 48 GB (training); laptop RTX 4060 8 GB (inference)"],
		["Other", "Git (all logs), Hugging Face Hub (weights), ffmpeg, ONNX Runtime"],
	];
	stack.forEach(([k, v], i) => {
		const y = TOP + 0.1 + i * 0.95;
		s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: M, y, w: 1.7, h: 0.8, rectRadius: 0.08, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: `stack ${k}` });
		s.addText(k, { x: M, y, w: 1.7, h: 0.8, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
		s.addText(v, { x: M + 1.85, y, w: 4.6, h: 0.8, fontSize: 14, color: C.text1, valign: "middle", isTextBox: true });
	});
	// Architecture: audio -> model -> text -> scoring / app
	const boxes = [
		["Khmer audio", "16 kHz, ≤ 30 s"],
		["Pretrained model", "Whisper or MMS + adapter"],
		["Khmer text", "normalized (protocol v1)"],
		["Evaluation / app", "CER, CI · subtitles"],
	];
	boxes.forEach(([h, b], i) => {
		const y = TOP + 0.1 + i * 1.25;
		s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.0, y, w: 4.8, h: 0.95, rectRadius: 0.08, fill: { color: i === 1 ? C.accent1 : C.background2 }, line: { color: C.text2 }, objectName: `arch ${i + 1}` });
		s.addText([
			{ text: h, options: { bold: true, fontSize: 15, breakLine: true } },
			{ text: b, options: { fontSize: 12 } },
		], { x: 8.0, y, w: 4.8, h: 0.95, color: i === 1 ? C.background1 : C.text1, align: "center", valign: "middle", isTextBox: true });
		if (i < boxes.length - 1) s.addShape(pres.shapes.DOWN_ARROW, { x: 10.2, y: y + 0.97, w: 0.4, h: 0.26, fill: { color: C.accent5 }, line: { color: C.accent5 }, objectName: `arch arrow ${i + 1}` });
	});
	s.addNotes("Every number in the report is produced by the same evaluation package, so training targets and scores use identical normalization.");
}
{
	const s = content("METHODOLOGY: Proposed method (models and training)");
	stat(s, M, TOP + 0.1, 3.6, `${tr.whisper_total_m}M`, `Whisper small: all ${tr.whisper_total_m}M parameters trained (full fine-tuning)`, C.accent2);
	stat(s, M, TOP + 2.1, 3.6, `${tr.mms_trainable_m}M`, `MMS-1B: adapter + output layer only; ${tr.mms_total_m}M base frozen (${(tr.mms_trainable_m / tr.mms_total_m * 100).toFixed(2)}%)`, C.accent1);
	card(s, M, TOP + 4.15, 3.6, 1.6, "M2 (Khmer-specific)", "MMS adapter starts from Meta's released Khmer adapter instead of random.", C.accent3, "m2");
	table(s, ["Setting", "Whisper small", "MMS-1B (new, M2)"], [
		["Epochs (10 / 50 / 100 h)", `${tr.subset_epochs}`, "same"],
		["Steps", tr.subset_steps.map((x) => x.toLocaleString("en-US")).join(" / "), "same"],
		["Full data (872 h)", `${tr.full_steps.toLocaleString("en-US")} steps, ${tr.full_epochs} epochs`, "not trained"],
		["Learning rate", Number(tr.lr.whisper).toExponential(), Number(tr.lr.mms).toExponential()],
		["Optimizer", "AdamW (library defaults)", "same"],
		["Batch / warm-up", `${tr.batch} clips / ${tr.warmup} steps, linear decay`, "same"],
		["Precision", "fp16 + gradient checkpointing", "same"],
		["Checkpoint", "lowest validation CER", "same"],
		["Seed", "42", "42; 10 h also 43"],
	], { x: 4.6, y: TOP + 0.1, w: 8.23 }, [2.5, 3.4, 2.33], [], 14);
	s.addNotes("Same recipe for both families; only the amount of data, the family, or the adapter start changes between experiments.");
}
{
	const s = content("METHODOLOGY: Evaluation metrics");
	card(s, M, TOP + 0.15, 4.0, 2.2, "CER (primary)", "(substitutions + deletions + insertions) ÷ reference characters, spaces removed: Khmer word spacing is optional.", C.text2, "cer", 16);
	card(s, 4.67, TOP + 0.15, 4.0, 2.2, "95% confidence interval", "Bootstrap over clips (1,000 resamples) for every reported CER.", C.accent1, "ci", 16);
	card(s, 8.84, TOP + 0.15, 4.0, 2.2, "Paired test", "Two models on the same clips: difference and its interval; significant if it excludes zero.", C.accent3, "paired", 16);
	bullets(s, [
		"Three test sets: unseen speakers (3,712 clips), seen speakers (1,891), FLEURS (771)",
		"Same normalization for training targets and scoring; changes logged as decisions",
		"Speed: real-time factor (RTF) on the laptop GPU; cost: GPU hours × price",
	], { x: M, y: TOP + 2.7, w: W - 2 * M, h: 2.8 }, 18);
	s.addNotes("WER is not reported: it would depend on a Khmer word segmenter.");
}

// ================================================================ result
newSection("Result");
{
	const s = content("RESULT: Zero-shot baselines (M0)");
	const mms = D.zero_shot[0];
	stat(s, M, TOP + 0.2, 3.8, pct(mms.cer, 1), `MMS-1B with its Khmer adapter, no training (95% CI ${mms.ci[0]}–${mms.ci[1]}%)`, C.accent1);
	table(s, ["Model", "Clips", "CER", "95% CI"], D.zero_shot.map((z) => [z.model, z.clips.toLocaleString("en-US"), pct(z.cer, 1), `${z.ci[0]}–${z.ci[1]}`]),
		{ x: 4.8, y: TOP + 0.2, w: 8.03 }, [3.7, 1.1, 1.3, 1.93], [0]);
	note(s, 4.8, 3.0, 8.03, "CER above 100%: Whisper repeats characters until its token limit. Whisper scored on a seeded 400-clip sample.");
	s.addText("Why Whisper fails: it hears Khmer but cannot write it", { x: M, y: 3.75, w: 12.3, h: 0.45, fontSize: 18, bold: true, color: C.text2, margin: 0, isTextBox: true });
	table(s, ["Model", "Detected as Khmer", "Detected as another language", "fp16 = fp32 output"], [
		["Whisper small", "38 / 40", "Vietnamese 2", "38 / 40"],
		["Whisper medium", "39 / 40", "Vietnamese 1", "40 / 40"],
		["Whisper large-v3-turbo", "0 / 40", "Vietnamese 29, Thai 10, Indonesian 1", "39 / 40"],
	], { x: M, y: 4.3, w: 12.3 }, [3.3, 2.4, 4.4, 2.2]);
	note(s, M, 5.75, 12.3, "40 test clips (10 per speaker, seed 42), no language forced. Small and medium identify Khmer and still loop: a writing gap, not a precision bug.");
	s.addNotes("MMS is usable without training; Whisper hears Khmer but cannot write it.");
}
{
	const s = content("RESULT: Fine-tuning and data quantity (RQ1, RQ2)");
	const fam = (f) => D.finetuned.filter((x) => x.family === f).sort((a, b) => a.hours - b.hours);
	const at = (rows, h, k) => { const r = rows.find((x) => x.hours === h); return r ? r[k] : null; };
	const H = [10, 50, 100];
	for (const [k, title, x] of [["test", "Test set (unseen speakers)", M], ["fleurs", "FLEURS (out of domain)", 6.75]]) {
		s.addChart(pres.charts.LINE, [
			{ name: "Whisper small", labels: H.map((h) => `${h} h`), values: H.map((h) => at(fam("whisper"), h, k)) },
			{ name: "MMS, new adapter", labels: H.map((h) => `${h} h`), values: H.map((h) => at(fam("mms"), h, k)) },
			{ name: "MMS, Meta adapter (M2)", labels: H.map((h) => `${h} h`), values: H.map((h) => at(fam("mms_khm"), h, k)) },
		], {
			x, y: TOP, w: 6.08, h: 4.75, chartColors: [HEX.accent2, HEX.accent1, HEX.accent3], lineSize: 2.5,
			lineDataSymbol: "circle", lineDataSymbolSize: 8, displayBlanksAs: "span", valAxisMinVal: 0,
			showTitle: true, title, titleFontSize: 14, titleColor: HEX.dk1, showLegend: k === "test", legendPos: "b", legendFontSize: 12,
			valAxisTitle: "CER (%)", showValAxisTitle: true, valAxisTitleFontSize: 12, valAxisTitleColor: HEX.dk1,
			...axis, ...chartText, objectName: `scaling ${k}`,
		});
	}
	note(s, M, 5.95, 12.3, `RQ1: Whisper >100% zero-shot → ${pct(wh100.test)} at 100 h; MMS ${pct(zsm.test)} → ${pct(n100.test)}. RQ2: Whisper on all 872 h reaches ${pct(w872.test)} test, ${pct(w872.fleurs)} FLEURS.`, 0.6);
	s.addNotes("Data quantity matters most for Whisper, which learns to write Khmer from scratch.");
}
{
	const s = content("RESULT: Khmer-specific strategy M2 (RQ3)");
	table(s, ["Data", "Adapter start", "Test", "Seen speakers", "FLEURS"], [
		["—", "Zero-shot (Meta's adapter)", pct(zsm.test), pct(zsm.seen), pct(zsm.fleurs)],
		["10 h", "New adapter", pct(n10.test), "—", pct(n10.fleurs)],
		["10 h", "Meta's adapter (M2)", pct(m2_10.test), pct(m2_10.seen), pct(m2_10.fleurs)],
		["100 h", "New adapter", pct(n100.test), pct(n100.seen), pct(n100.fleurs)],
		["100 h", "Meta's adapter (M2)", pct(m2_100.test), pct(m2_100.seen), pct(m2_100.fleurs)],
	], { x: M, y: TOP + 0.1, w: 8.2 }, [1.0, 3.0, 1.4, 1.4, 1.4], [2, 4]);
	stat(s, 9.1, TOP + 0.1, 3.73, pct(m2_100.fleurs), `M2 at 100 h on FLEURS: the most robust model out of domain`, C.accent3);
	const d = D.m2_vs_new;
	note(s, M, 3.55, 8.2, `Paired test: M2 better by ${-d["10"].test[0]} / ${-d["10"].fleurs[0]} points (test / FLEURS) at 10 h and ${-d["100"].test[0]} / ${-d["100"].fleurs[0]} at 100 h; every interval excludes zero. Same data, steps and cost.`, 0.7);
	s.addChart(pres.charts.BAR, [{ name: "M2 better by (points)", labels: ["10 h test", "10 h FLEURS", "100 h test", "100 h FLEURS"],
		values: [-d["10"].test[0], -d["10"].fleurs[0], -d["100"].test[0], -d["100"].fleurs[0]] }], {
		x: M, y: 4.35, w: 8.2, h: 2.5, barDir: "bar", barGapWidthPct: 50, chartColors: [HEX.accent3], valAxisMinVal: 0,
		showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelFormatCode: "0.00", dataLabelColor: HEX.dk1,
		showLegend: false, showTitle: true, title: "CER reduction from starting at Meta's Khmer adapter (paired, same clips)", titleFontSize: 13, titleColor: HEX.dk1,
		catAxisOrientation: "maxMin", ...axis, ...chartText, objectName: "m2 gain",
	});
	s.addNotes("Only the initialization changes, so the gain is free.");
}
{
	const s = content("RESULT: Model families and speaker familiarity (RQ4)");
	const rowsS = [["MMS-1B zero-shot", "—", zsm.test, zsm.seen, zsm.fleurs], ["MMS-1B, new adapter", "100 h", n100.test, n100.seen, n100.fleurs],
		["MMS-1B, M2", "100 h", m2_100.test, m2_100.seen, m2_100.fleurs], ["Whisper small", "100 h", wh100.test, wh100.seen, wh100.fleurs],
		["Whisper small", "872 h", w872.test, w872.seen, w872.fleurs]];
	table(s, ["Model", "Data", "New speakers", "Seen speakers", "FLEURS"], rowsS.map(([m, h, t, se, f]) => [m, h, pct(t), pct(se), pct(f)]),
		{ x: M, y: TOP + 0.1, w: 8.2 }, [2.7, 1.0, 1.5, 1.5, 1.5], [2, 4]);
	card(s, 9.0, TOP + 0.1, 3.83, 1.75, "In domain: Whisper", `${pct(w872.test)} on new speakers with all 872 h.`, C.accent2, "in");
	card(s, 9.0, TOP + 2.05, 3.83, 1.75, "Out of domain: MMS", `${pct(m2_100.fleurs)} FLEURS for M2 vs ${pct(w872.fleurs)} for Whisper 872 h.`, C.accent1, "out");
	note(s, M, 3.9, 8.2, "Whisper scores about a third better on speakers it trained on: a split without unseen speakers would flatter it.", 0.6);
	s.addNotes("Full fine-tuning learns the training voices; a small adapter learns them much less.");
}
{
	const s = content("RESULT: Error analysis");
	const order = ["consonant", "dependent vowel", "coeng (subscript)", "diacritic / sign", "digit", "latin"];
	const label = { consonant: "Consonant", "dependent vowel": "Dependent vowel", "coeng (subscript)": "Subscript (coeng)", "diacritic / sign": "Diacritic / sign", digit: "Digit", latin: "Latin letter" };
	const ec = order.map((c) => D.error_classes.find((e) => e.class === c));
	table(s, ["Character class", "Chars", "MMS 0-shot", "M2 100 h", "Whisper 872 h"],
		ec.map((e) => [label[e.class], e.chars.toLocaleString("en-US"), `${e.zero_shot.toFixed(1)}%`, `${e.m2.toFixed(1)}%`, `${e.whisper872.toFixed(1)}%`]),
		{ x: M, y: TOP + 0.1, w: 7.8 }, [2.4, 1.35, 1.35, 1.35, 1.35]);
	card(s, 8.6, TOP + 0.1, 4.23, 1.6, "Top errors: spelling variants", "Subscript ដ vs ត, and ឲ្យ vs ឱ្យ: the corpus itself uses both.", C.text2, "variants");
	card(s, 8.6, TOP + 1.85, 4.23, 1.6, "English words", "Latin letters are the weakest class for every model.", C.accent2, "english");
	card(s, 8.6, TOP + 3.6, 4.23, 1.6, "Long transcripts", "24 clips too long for Whisper's decoder: 15.3% vs 6.2% for M2.", C.accent1, "long");
	note(s, M, 4.1, 7.8, "Test set; error rate per character class = (S + D + I) / N, from saved predictions.");
	s.addNotes("Merging the two spelling variants (normalization v2) lowers CER by 2–8% without changing any ranking.");
}
{
	const s = content("RESULT: Demo application (Khmer ASR Studio)");
	s.addShape(pres.shapes.RECTANGLE, { x: M, y: TOP + 0.1, w: 7.2, h: 4.9, fill: { color: C.background2 }, line: { color: C.accent5, dashType: "dash" }, objectName: "screenshot placeholder" });
	s.addText("Insert screenshot of the demo app here", { x: M, y: TOP + 0.1, w: 7.2, h: 4.9, fontSize: 18, color: C.accent5, align: "center", valign: "middle", isTextBox: true });
	bullets(s, [
		"Compare models on a test clip or an upload, errors highlighted",
		"Live microphone captions (fast CTC model, ≈ 0.2 s per update)",
		"Timed Khmer subtitles (SRT / WebVTT) for audio and video",
		"Results tables from the experiment files",
	], { x: 8.0, y: TOP + 0.2, w: 4.83, h: 4.8 }, 16);
	s.addNotes("A demonstration, not an evaluated result: subtitle timing was not measured because the corpus has no word timestamps.");
}

// ================================================================ discussion
newSection("Discussion");
{
	const s = content("DISCUSSION: Key findings compared with previous studies");
	table(s, ["Our finding (evidence)", "Previous research", "Same or different?"], [
		[`Fine-tuning turns Whisper from >100% into ${pct(wh100.test)} CER at 100 h`, "BuzzASR: 103.19% → 25.99% FLEURS (Singh et al., 2026); Assamese: 93.10% relative reduction (Das et al., 2026)", "Same direction; our controlled split also shows the gain on unseen speakers"],
		[`MMS / M2 best out of domain: ${pct(m2_100.fleurs)} FLEURS with 100 h`, "BuzzASR Whisper-large-v3: 25.99% FLEURS", "Lower CER while training only a 2.3M adapter (different protocols)"],
		["More data keeps helping (10 → 872 h)", `Krama, 1,569 h: ${pct(krama.all)} FLEURS on our protocol`, "Consistent: more and more varied data still pays"],
		["Testing on seen speakers overstates Whisper by about a third", "Prior Khmer work does not report speaker overlap", "New evidence"],
		["Top errors are spelling variants the corpus mixes", "Not reported for Khmer", "New evidence"],
	], { x: M, y: TOP + 0.1, w: W - 2 * M }, [4.1, 4.5, 3.73], [], 16);
	note(s, M, 5.95, 12.3, "Published numbers use other test sets and normalization: they show direction, not a ranking. Krama was rescored with our protocol.", 0.5);
	s.addNotes(`Krama (Nukthean, 2026) trained on all of our corpus, so only FLEURS is fair; there it is ${-comm.krama_minus_m2[0]} points better than M2.`);
}

// ================================================================ conclusion
newSection("Conclusion");
{
	const s = content("CONCLUSION");
	card(s, M, TOP + 0.1, 6.05, 2.5, "Strengths and significance", "First controlled, leakage-free comparison for Khmer; every result with intervals; code, splits and logs released; all training for about 23 USD of GPU time.", C.accent3, "strength", 17);
	card(s, 6.78, TOP + 0.1, 6.05, 2.5, "Limitations", "Read speech from one corpus; four test speakers; Whisper small only (budget); MMS licence is non-commercial.", C.accent2, "limit", 17);
	card(s, M, TOP + 2.8, 6.05, 2.5, "Unexpected findings", "A 48 kHz upload batch in a 16 kHz dataset; spelling variants are the top errors; Whisper learns the training voices.", C.accent1, "unexpected", 17);
	card(s, 6.78, TOP + 2.8, 6.05, 2.5, "Future research", "M2 on the full 872 h; a Khmer language model for MMS decoding; spontaneous speech; normalization v2.", C.text2, "future", 17);
	note(s, M, 6.45, 12.3, `Answer to the aim: use MMS + Meta's Khmer adapter (M2) for varied speech; fully fine-tuned Whisper when the speech matches the training data.`, 0.5);
	s.addNotes("Unanswered: does M2 keep improving on the full data, and how do the models handle spontaneous speech?");
}
{
	const s = content("Next steps and decisions needed");
	const qs = [
		["1", "Lock the test set: split option D, and normalization v1 or v2?"],
		["2", "Full-data M2: use the June 2026 copy of the corpus (793 of 872 training hours) or wait for dataset access?"],
		["3", "Is Meta's Khmer adapter (M2) enough as the Khmer-specific strategy?"],
		["4", "Report format, deadline and committee for February 2027?"],
	];
	qs.forEach(([n, q], i) => {
		const y = TOP + 0.2 + i * 1.3;
		s.addShape(pres.shapes.OVAL, { x: M, y: y + 0.1, w: 0.75, h: 0.75, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: `q${n} badge` });
		s.addText(n, { x: M, y: y + 0.1, w: 0.75, h: 0.75, fontSize: 22, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
		s.addText(q, { x: M + 1.0, y, w: 11.3, h: 0.95, fontSize: 19, color: C.text1, valign: "middle", isTextBox: true });
	});
	s.addNotes("The June copy is identical where it overlaps, but misses two older training speakers; a 793 h result would be reported as a subset.");
}

(async () => {
	await pres.writeFile({ fileName: OUT });
	await applyTheme(OUT, THEME);
	console.log(OUT);
})();
