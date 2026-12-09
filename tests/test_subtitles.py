import numpy as np

from khmer_asr.inference.subtitles import (
    Cue,
    TimedChar,
    align_text,
    ctc_char_times,
    make_cues,
    speech_regions,
    to_srt,
    to_vtt,
)

SR = 16000


def tone(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), dtype=np.float32) + 1e-4


def test_speech_regions_split_at_pauses():
    wav = np.concatenate([silence(0.5), tone(1.0), silence(1.0), tone(2.0), silence(0.5)])
    regions = speech_regions(wav)
    assert len(regions) == 2
    (a0, a1), (b0, b1) = regions
    assert 0.3 < a0 < 0.6 and 1.4 < a1 < 1.7
    assert 2.3 < b0 < 2.6 and 4.4 < b1 < 4.7


def test_speech_regions_cut_long_speech():
    wav = np.concatenate([tone(5.0), 0.05 * tone(0.3), tone(5.0)])  # one quiet dip, no pause
    regions = speech_regions(wav, max_region_s=6.0)
    assert len(regions) == 2
    assert all(b - a <= 6.0 + 0.2 for a, b in regions)


def log_probs_for(path: list[int], vocab: int = 4) -> np.ndarray:
    lp = np.full((len(path), vocab), -10.0, dtype=np.float32)
    for t, tok in enumerate(path):
        lp[t, tok] = 0.0
    return lp


def test_ctc_char_times_collapse_repeats_and_blanks():
    id_to_token = {0: "[PAD]", 1: "ក", 2: "ខ", 3: "|"}
    lp = log_probs_for([0, 1, 1, 0, 3, 2, 2, 2, 0])
    chars = ctc_char_times(lp, id_to_token, blank_id=0, frame_s=0.02, offset=1.0)
    assert [c.char for c in chars] == ["ក", " ", "ខ"]
    assert abs(chars[0].start - 1.02) < 1e-9 and abs(chars[0].end - 1.06) < 1e-9
    assert abs(chars[2].start - 1.10) < 1e-9 and abs(chars[2].end - 1.16) < 1e-9


def test_align_text_times_known_and_unknown_chars():
    # blank is not id 0 here, as in the MMS vocabulary (blank = [PAD] at the end)
    token_to_id = {"ក": 0, "ខ": 1, "|": 2, "[PAD]": 3}
    lp = log_probs_for([3, 0, 0, 3, 2, 1, 1, 3, 3, 3])
    chars = align_text(lp, "ក ខx", token_to_id, blank_id=3, frame_s=0.02)
    assert [c.char for c in chars] == ["ក", " ", "ខ", "x"]
    assert abs(chars[0].start - 0.02) < 1e-9 and abs(chars[2].start - 0.10) < 1e-9  # real frames
    assert chars[3].start == chars[2].end  # unknown char borrows the previous time


def test_make_cues_breaks_at_pauses_and_length():
    chars = [TimedChar(c, i * 0.1, i * 0.1 + 0.1) for i, c in enumerate("កខគ ឃង")]
    chars += [TimedChar(c, 2.0 + i * 0.1, 2.1 + i * 0.1) for i, c in enumerate("ចឆ")]
    cues = make_cues(chars, max_chars=40, pause_s=0.5)
    assert [c.text for c in cues] == ["កខគ ឃង", "ចឆ"]
    short = make_cues(chars[:6], max_chars=4)
    assert short[0].text == "កខគ" and short[1].text == "ឃង"  # broken at the space


def test_srt_and_vtt_format():
    cues = [Cue(1.2, 3.456, "សួស្តី"), Cue(3661.0, 3662.5, "ទេ")]
    srt = to_srt(cues)
    assert srt.startswith("1\n00:00:01,200 --> 00:00:03,456\nសួស្តី\n")
    assert "2\n01:01:01,000 --> 01:01:02,500\nទេ" in srt
    vtt = to_vtt(cues)
    assert vtt.startswith("WEBVTT\n\n00:00:01.200 --> 00:00:03.456\nសួស្តី")


def test_make_cues_never_split_inside_a_khmer_cluster():
    # "ក ណ ្ ដ ា ល" repeated without spaces: lines may only break before a cluster start
    text = "កណ្ដាល" * 12
    chars = [TimedChar(c, i * 0.05, i * 0.05 + 0.05) for i, c in enumerate(text)]
    cues = make_cues(chars, max_chars=10, max_duration=60)
    assert "".join(c.text for c in cues) == text
    for cue in cues:
        assert cue.text[0] not in "្ា" and cue.text[0] != "ដ"  # no subscript/vowel start
