"""Timed Khmer subtitles from audio or video.

Pipeline: decode the media to 16 kHz mono (ffmpeg) -> split it at pauses into pieces short enough
for any model (Whisper's decoder fits about 16 s of Khmer speech) -> transcribe each piece -> time
every character -> group the characters into subtitle cues -> write SRT or WebVTT.

Timing comes from a CTC model (MMS): it predicts one symbol per 20 ms frame, so the frames where a
character is emitted give its time. A CTC model's own transcript is timed directly from its greedy
path; text from another model (Whisper) is timed by forcing the CTC model to align that exact text
to the audio. Timestamps are not evaluated against ground truth (the corpus has none).
"""
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as taf

from khmer_asr.preprocessing.text import normalize_khmer_text

SAMPLING_RATE = 16000
DELIMITER = "|"  # word/phrase delimiter token of the CTC vocabulary


@dataclass
class TimedChar:
    char: str  # a space marks a phrase boundary
    start: float
    end: float


@dataclass
class Cue:
    start: float
    end: float
    text: str


# ----------------------------------------------------------------------------- media
def load_media(path: str | Path) -> np.ndarray:
    """Decode any audio or video file to 16 kHz mono float32 with ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is not installed or not on PATH")
    out = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
         "-ar", str(SAMPLING_RATE), "-f", "f32le", "-"],
        capture_output=True, check=False,
    )
    if out.returncode != 0:
        raise ValueError(f"Could not decode the file: {out.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


# ----------------------------------------------------------------------------- splitting
def speech_regions(
    wav: np.ndarray,
    sr: int = SAMPLING_RATE,
    frame_s: float = 0.03,
    min_silence_s: float = 0.35,
    max_region_s: float = 12.0,
    min_region_s: float = 0.25,
    pad_s: float = 0.1,
) -> list[tuple[float, float]]:
    """Speech regions (start, end) in seconds, split at pauses and kept under `max_region_s`.

    A frame is speech when its energy is 12 dB above the recording's noise floor (10th percentile),
    or at most 25 dB below its loud parts (95th percentile) when the recording has no quiet floor,
    and above -55 dBFS. Gaps shorter than `min_silence_s` are bridged. A region longer than
    `max_region_s` is cut at its quietest frame, repeatedly.
    """
    hop = max(1, int(frame_s * sr))
    n = len(wav) // hop
    if n == 0:
        return []
    frames = wav[: n * hop].reshape(n, hop)
    db = 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-10)
    floor, loud = np.percentile(db, 10), np.percentile(db, 95)
    speech = db > max(min(floor + 12, loud - 25), -55)

    regions, start, gap = [], None, 0
    max_gap = int(min_silence_s / frame_s)
    for i, s in enumerate(speech):
        if s:
            if start is None:
                start = i
            gap = 0
        elif start is not None:
            gap += 1
            if gap > max_gap:
                regions.append((start, i - gap + 1))
                start, gap = None, 0
    if start is not None:
        regions.append((start, n - gap))

    def split(a: int, b: int) -> list[tuple[int, int]]:
        if (b - a) * frame_s <= max_region_s:
            return [(a, b)]
        lo, hi = a + (b - a) // 4, b - (b - a) // 4  # cut in the middle half
        cut = lo + int(np.argmin(db[lo:hi]))
        return split(a, cut) + split(cut, b)

    total = len(wav) / sr
    out = []
    for a, b in regions:
        for x, y in split(a, b):
            if (y - x) * frame_s >= min_region_s:
                out.append((max(0.0, x * frame_s - pad_s), min(total, y * frame_s + pad_s)))
    return out


# ----------------------------------------------------------------------------- timing
def ctc_char_times(
    log_probs: np.ndarray, id_to_token: dict[int, str], blank_id: int, frame_s: float,
    offset: float = 0.0,
) -> list[TimedChar]:
    """Characters of the greedy CTC path with the frames that emit them."""
    path = log_probs.argmax(axis=-1)
    chars: list[TimedChar] = []
    prev = blank_id
    for t, tok in enumerate(path):
        tok = int(tok)
        if tok != blank_id and tok != prev:
            symbol = id_to_token.get(tok, "")
            if symbol and not symbol.startswith("[") and not symbol.startswith("<"):
                chars.append(TimedChar(" " if symbol == DELIMITER else symbol,
                                       offset + t * frame_s, offset + (t + 1) * frame_s))
        elif tok != blank_id and tok == prev and chars:
            chars[-1].end = offset + (t + 1) * frame_s
        prev = tok
    return chars


def align_text(
    log_probs: np.ndarray, text: str, token_to_id: dict[str, int], blank_id: int, frame_s: float,
    offset: float = 0.0,
) -> list[TimedChar]:
    """Time each character of `text` by CTC forced alignment against `log_probs` (frames x vocab).

    Characters the CTC vocabulary lacks keep their place in the text and borrow the time of the
    character before them. If the text cannot be aligned (too long for the audio), the characters
    are spread evenly over the audio instead.
    """
    text = normalize_khmer_text(text)
    duration = log_probs.shape[0] * frame_s
    if not text:
        return []
    known = [(i, token_to_id[DELIMITER] if c == " " else token_to_id[c]) for i, c in enumerate(text)
             if (c == " " and DELIMITER in token_to_id) or c in token_to_id]
    times: dict[int, tuple[float, float]] = {}
    if known:
        try:
            targets = torch.tensor([[tok for _, tok in known]], dtype=torch.int32)
            emission = torch.from_numpy(np.ascontiguousarray(log_probs, dtype=np.float32))[None]
            alignment, scores = taf.forced_align(emission, targets, blank=blank_id)
            spans = taf.merge_tokens(alignment[0], scores[0].exp(), blank=blank_id)
            if len(spans) != len(known):
                raise ValueError("alignment length mismatch")
            for (i, _), span in zip(known, spans, strict=True):
                times[i] = (offset + span.start * frame_s, offset + span.end * frame_s)
        except (RuntimeError, ValueError):
            times = {}
    if not times:  # fall back to an even spread
        step = duration / len(text)
        return [TimedChar(c, offset + i * step, offset + (i + 1) * step) for i, c in enumerate(text)]
    out, last = [], offset
    for i, c in enumerate(text):
        start, end = times.get(i, (last, last))
        out.append(TimedChar(c, start, end))
        last = end
    return out


# ----------------------------------------------------------------------------- cues
COENG = "្"


def _starts_cluster(seq: list[TimedChar], k: int) -> bool:
    """Can a line start at seq[k] without splitting a Khmer orthographic cluster?"""
    if k == 0:
        return True
    cp = ord(seq[k].char)
    if 0x17B6 <= cp <= 0x17D3 or cp == 0x17DD:  # dependent vowels, signs, coeng itself
        return False
    return seq[k - 1].char != COENG  # a consonant after coeng is a subscript


def make_cues(
    chars: list[TimedChar], max_chars: int = 40, max_duration: float = 6.0, pause_s: float = 0.5,
) -> list[Cue]:
    """Group timed characters into subtitle cues.

    A new cue starts after a pause longer than `pause_s`, or when the current cue would exceed
    `max_chars` characters or `max_duration` seconds. A cue that is too long is broken in its second
    half, only where a new Khmer cluster starts (never before a vowel sign, subscript or other mark):
    at a phrase boundary (space) if there is one, otherwise at the longest silence between
    characters, which usually falls between words.
    """
    cues: list[Cue] = []
    current: list[TimedChar] = []

    def flush(part: list[TimedChar]) -> None:
        text = " ".join("".join(c.char for c in part).split())
        if text:
            cues.append(Cue(part[0].start, max(part[-1].end, part[0].start + 0.2), text))

    def best_cut(seq: list[TimedChar]) -> int:
        """Index in `seq` (current + next char) where the next cue should start."""
        last = len(seq) - 1
        options = [k for k in range(max(1, last // 2), last + 1) if _starts_cluster(seq, k)]
        if not options:
            return last
        spaces = [k for k in options if seq[k].char == " "]
        if spaces:
            return spaces[-1]
        return max(options, key=lambda k: (seq[k].start - seq[k - 1].end, k))

    for ch in chars:
        if current:
            pause = ch.start - current[-1].end > pause_s
            too_long = len(current) >= max_chars or ch.end - current[0].start > max_duration
            if pause or too_long:
                cut = len(current) if pause else best_cut(current + [ch])
                flush(current[:cut])
                current = current[cut:]
                while current and current[0].char == " ":
                    current = current[1:]
        current.append(ch)
    if current:
        flush(current)
    return cues


def _clock(seconds: float, sep: str) -> str:
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_srt(cues: list[Cue]) -> str:
    return "\n".join(
        f"{i}\n{_clock(c.start, ',')} --> {_clock(c.end, ',')}\n{c.text}\n" for i, c in enumerate(cues, 1)
    )


def to_vtt(cues: list[Cue]) -> str:
    body = "\n".join(f"{_clock(c.start, '.')} --> {_clock(c.end, '.')}\n{c.text}\n" for c in cues)
    return "WEBVTT\n\n" + body


# ----------------------------------------------------------------------------- pipeline
def transcribe_regions(wav: np.ndarray, regions: list[tuple[float, float]], aligner, text_model=None):
    """Yield (index, total, timed characters) for each speech region.

    `aligner` is a CTC (MMS) Transcriber. With no `text_model` (or the aligner itself) its own
    greedy transcript is timed; otherwise `text_model` writes the text and the aligner times it.
    """
    vocab = aligner.processor.tokenizer.get_vocab()
    id_to_token = {i: t for t, i in vocab.items()}
    blank = aligner.processor.tokenizer.pad_token_id
    frame_s = aligner.frame_seconds
    for k, (a, b) in enumerate(regions):
        piece = wav[int(a * SAMPLING_RATE): int(b * SAMPLING_RATE)]
        log_probs = aligner.ctc_log_probs(piece)
        if text_model is None or text_model is aligner:
            chars = ctc_char_times(log_probs, id_to_token, blank, frame_s, offset=a)
        else:
            text = text_model.transcribe([piece])[0]
            chars = align_text(log_probs, text, vocab, blank, frame_s, offset=a)
        yield k, len(regions), chars
