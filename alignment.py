"""Word timestamps by wav2vec2 forced alignment — WhisperX's second stage.

Whisper's own timestamps are good to a second or so; WhisperX gets them to a
few hundredths by taking the text Whisper produced, running a phoneme-level
wav2vec2 CTC model over the same audio, and finding the path through that
model's output that spells the text. This module is that step, adapted from
`whisperx/alignment.py` (WhisperX, BSD-2-Clause, Copyright (c) 2024 Max Bain —
see `LICENSE-WhisperX`): the same default models per language, the same
character clean-up with a wildcard column for characters the model has no
symbol for, and the same trellis and backtracking (which WhisperX in turn takes
from the PyTorch forced-alignment tutorial).

It is a re-implementation rather than an import of the `whisperx` package
because that package pins `torch~=2.8.0` and hard-imports torchaudio and
pyannote — installing it into a ComfyUI environment replaces the PyTorch that
ComfyUI runs on. What is left out is everything this node has no use for:
pandas, the nltk sentence splitter (subtitle lines are cut by width and pauses
instead), torchaudio's model bundles (the same checkpoints are loaded from
Hugging Face through transformers) and character-level output.
"""

import json
import logging
import math
import unicodedata

import numpy as np
import torch

SAMPLE_RATE = 16000

# Languages written without spaces between words: every character is aligned
# as its own unit.
LANGUAGES_WITHOUT_SPACES = ("ja", "zh")

# WhisperX's defaults. Its five torchaudio bundles are listed by the Hugging
# Face repositories that hold the same checkpoints.
ALIGN_MODELS = {
    "en": "facebook/wav2vec2-base-960h",
    "fr": "facebook/wav2vec2-base-10k-voxpopuli-ft-fr",
    "de": "facebook/wav2vec2-base-10k-voxpopuli-ft-de",
    "es": "facebook/wav2vec2-base-10k-voxpopuli-ft-es",
    "it": "facebook/wav2vec2-base-10k-voxpopuli-ft-it",
    "ja": "jonatasgrosman/wav2vec2-large-xlsr-53-japanese",
    "zh": "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn",
    "nl": "jonatasgrosman/wav2vec2-large-xlsr-53-dutch",
    "uk": "Yehor/wav2vec2-xls-r-300m-uk-with-small-lm",
    "pt": "jonatasgrosman/wav2vec2-large-xlsr-53-portuguese",
    "ar": "jonatasgrosman/wav2vec2-large-xlsr-53-arabic",
    "cs": "comodoro/wav2vec2-xls-r-300m-cs-250",
    "ru": "jonatasgrosman/wav2vec2-large-xlsr-53-russian",
    "pl": "jonatasgrosman/wav2vec2-large-xlsr-53-polish",
    "hu": "jonatasgrosman/wav2vec2-large-xlsr-53-hungarian",
    "fi": "jonatasgrosman/wav2vec2-large-xlsr-53-finnish",
    "fa": "jonatasgrosman/wav2vec2-large-xlsr-53-persian",
    "el": "jonatasgrosman/wav2vec2-large-xlsr-53-greek",
    "tr": "mpoyraz/wav2vec2-xls-r-300m-cv7-turkish",
    "da": "saattrupdan/wav2vec2-xls-r-300m-ftspeech",
    "he": "imvladikon/wav2vec2-xls-r-300m-hebrew",
    "vi": "nguyenvulebinh/wav2vec2-base-vi-vlsp2020",
    "ko": "kresnik/wav2vec2-large-xlsr-korean",
    "ur": "kingabzpro/wav2vec2-large-xls-r-300m-Urdu",
    "te": "anuragshas/wav2vec2-large-xlsr-53-telugu",
    "hi": "theainerd/Wav2Vec2-large-xlsr-hindi",
    "ca": "softcatala/wav2vec2-large-xlsr-catala",
    "ml": "gvs/wav2vec2-large-xlsr-malayalam",
    "no": "NbAiLab/nb-wav2vec2-1b-bokmaal-v2",
    "nn": "NbAiLab/nb-wav2vec2-1b-nynorsk",
    "sk": "comodoro/wav2vec2-xls-r-300m-sk-cv8",
    "sl": "anton-l/wav2vec2-large-xlsr-53-slovenian",
    "hr": "classla/wav2vec2-xls-r-parlaspeech-hr",
    "ro": "gigant/romanian-wav2vec2",
    "eu": "stefan-it/wav2vec2-large-xlsr-53-basque",
    "gl": "ifrz/wav2vec2-large-xlsr-galician",
    "ka": "xsway/wav2vec2-large-xlsr-georgian",
    "lv": "jimregan/wav2vec2-large-xlsr-latvian-cv",
    "tl": "Khalsuu/filipino-wav2vec2-l-xls-r-300m-official",
    "sv": "KBLab/wav2vec2-large-voxrex-swedish",
    "id": "cahya/wav2vec2-large-xlsr-indonesian",
}

# wav2vec2 refuses anything shorter than its receptive field.
_MIN_SAMPLES = 400

# Trimming the silence a word's span ran into (see `trim_silence`): what counts
# as sound, how much of the decay after the last loud moment is kept, and the
# shortest a word may become.
_VOICED_OF_LOUD = 0.05
_TRIM_TAIL = 0.03
_MIN_WORD = 0.04
_TRIM_PAUSE = 0.12  # a quiet stretch this long inside a word's span is a pause, not part of the word
_TRIM_UNVOICED = 0.15  # what a word keeps when no sound in its span clears the threshold


def _is_mark(char):
    """Punctuation and symbols: written, never spoken, so never aligned."""
    return unicodedata.category(char)[0] in "PS"


def load_align_model(language, device, model_dir=None):
    """(model, dictionary, blank id) of the alignment model for `language`, downloading it on first use."""
    repo = ALIGN_MODELS.get(language)
    if repo is None:
        raise ValueError(
            f"There is no alignment model for language '{language}'. Supported: "
            + ", ".join(sorted(ALIGN_MODELS))
        )
    from huggingface_hub import hf_hub_download
    from transformers import Wav2Vec2ForCTC

    # The vocabulary is read straight from vocab.json: several of these
    # repositories have no tokenizer config, and the dictionary is all that is
    # needed from one.
    with open(
        hf_hub_download(repo, "vocab.json", cache_dir=model_dir), encoding="utf-8"
    ) as handle:
        vocab = json.load(handle)
    dictionary = {str(char).lower(): int(code) for char, code in vocab.items()}
    blank = 0
    for char, code in dictionary.items():
        if char in ("[pad]", "<pad>"):
            blank = code
    model = Wav2Vec2ForCTC.from_pretrained(repo, cache_dir=model_dir)
    model = model.to(device).eval()
    return model, dictionary, blank


def _trellis(emission, tokens, blank):
    frames = emission.size(0)
    count = len(tokens)
    trellis = torch.empty((frames + 1, count + 1))
    trellis[0, 0] = 0
    trellis[1:, 0] = torch.cumsum(emission[:, blank], 0)
    trellis[0, -count:] = -float("inf")
    trellis[-count:, 0] = float("inf")
    for t in range(frames):
        trellis[t + 1, 1:] = torch.maximum(
            trellis[t, 1:] + emission[t, blank],  # stay on the same token
            trellis[t, :-1] + emission[t, tokens],  # move to the next one
        )
    return trellis


def _backtrack(trellis, emission, tokens, blank):
    """The best path as (token index, frame index) pairs in time order, or None."""
    j = trellis.size(1) - 1
    t_start = int(torch.argmax(trellis[:, j]).item())
    path = []
    for t in range(t_start, 0, -1):
        stayed = trellis[t - 1, j] + emission[t - 1, blank]
        changed = trellis[t - 1, j - 1] + emission[t - 1, tokens[j - 1]]
        path.append((j - 1, t - 1))
        if changed > stayed:
            j -= 1
            if j == 0:
                break
    else:
        return None
    return path[::-1]


def _token_spans(path, count):
    """Per token, the (first frame, one past the last frame) the path spends on it."""
    spans = [None] * count
    for token, frame in path:
        if spans[token] is None:
            spans[token] = [frame, frame + 1]
        else:
            spans[token][1] = frame + 1
    return spans


def _units(text, spaced):
    """Split `text` into the units that get a timestamp: (text, [character indices])."""
    units = []
    if spaced:
        start = None
        for i, char in enumerate(text + " "):
            if char.isspace():
                if start is not None:
                    units.append((text[start:i], list(range(start, i))))
                    start = None
            elif start is None:
                start = i
    else:
        for i, char in enumerate(text):
            if not char.isspace():
                units.append((char, [i]))
    return units


def _spread(units, start, end):
    """Units laid evenly over `start..end`: the answer when a segment cannot be aligned."""
    if not units:
        return []
    step = max(0.0, end - start) / len(units)
    return [
        {"start": start + i * step, "end": start + (i + 1) * step, "text": text}
        for i, (text, _) in enumerate(units)
    ]


def align_segment(segment, model, dictionary, blank, audio, device, language):
    """The words of one `{"start", "end", "text"}` segment, each with its own start and end."""
    spaced = language not in LANGUAGES_WITHOUT_SPACES
    text = segment["text"]
    t1 = float(segment["start"])
    t2 = float(segment["end"])
    units = _units(text, spaced)
    if not units:
        return []

    # Characters the model has a symbol for are aligned as themselves, and the
    # rest (digits, another script) through a wildcard column, so they still
    # get a place in time. Spaces become the word delimiter. Punctuation is
    # left out altogether — WhisperX aligns it through the wildcard too, which
    # puts a full stop wherever in the following pause the path happens to
    # run; here it is attached to the word before it afterwards.
    clean = []  # (character index in `text`, symbol)
    stripped_from = len(text) - len(text.lstrip())
    stripped_to = len(text.rstrip())
    for i, char in enumerate(text):
        if i < stripped_from or i >= stripped_to:
            continue
        symbol = char.lower()
        if spaced and symbol == " ":
            symbol = "|"
        if symbol in dictionary or not (symbol in (" ", "|") or _is_mark(char)):
            clean.append((i, symbol))
    total = audio.shape[0] / SAMPLE_RATE
    if not clean or t1 >= total or t2 <= t1:
        return _spread(units, t1, max(t1, min(t2, total)))

    wave = torch.from_numpy(audio[int(t1 * SAMPLE_RATE) : int(t2 * SAMPLE_RATE)])
    if wave.shape[0] < _MIN_SAMPLES:
        wave = torch.nn.functional.pad(wave, (0, _MIN_SAMPLES - wave.shape[0]))
    with torch.inference_mode():
        logits = model(wave.unsqueeze(0).to(device)).logits
        emission = torch.log_softmax(logits.float(), dim=-1)[0].cpu()

    if any(symbol not in dictionary for _, symbol in clean):
        # The wildcard scores as the best non-blank symbol of each frame.
        mask = torch.ones(emission.size(1), dtype=torch.bool)
        mask[blank] = False
        wildcard = emission[:, mask].max(dim=1).values
        emission = torch.cat([emission, wildcard.unsqueeze(1)], dim=1)
    wildcard_id = emission.size(1) - 1
    tokens = [dictionary.get(symbol, wildcard_id) for _, symbol in clean]
    if len(tokens) >= emission.size(0):
        return _spread(units, t1, t2)  # more characters than audio frames

    trellis = _trellis(emission, tokens, blank)
    path = _backtrack(trellis, emission, tokens, blank)
    if path is None:
        logging.warning("WhispCut: could not align %r; spreading it evenly", text)
        return _spread(units, t1, t2)

    ratio = (t2 - t1) / (trellis.size(0) - 1)
    spans = _token_spans(path, len(tokens))
    char_time = {}
    for (index, _), span in zip(clean, spans):
        if span is not None:
            char_time[index] = (t1 + span[0] * ratio, t1 + span[1] * ratio)

    words = []
    for unit_text, indices in units:
        times = [char_time[i] for i in indices if i in char_time]
        if times:
            words.append(
                {
                    "start": min(t[0] for t in times),
                    "end": max(t[1] for t in times),
                    "text": unit_text,
                }
            )
        else:
            words.append({"start": math.nan, "end": math.nan, "text": unit_text})
    return _fill_gaps(words, t1, t2)


def _fill_gaps(words, t1, t2):
    """Place the words the aligner had nothing to go on for.

    A unit of punctuation alone (every "。" in Japanese, a lone dash in English)
    takes no time: it sits at the end of the word before it, or at the start of
    the one after when it opens the segment. Anything else shares the room
    between its neighbours.
    """
    count = len(words)
    for i, word in enumerate(words):
        if math.isnan(word["start"]) and all(_is_mark(c) for c in word["text"]):
            before = next(
                (w for w in reversed(words[:i]) if not math.isnan(w["start"])), None
            )
            after = next((w for w in words[i:] if not math.isnan(w["start"])), None)
            at = before["end"] if before else after["start"] if after else t1
            word["start"] = word["end"] = at
    i = 0
    while i < count:
        if not math.isnan(words[i]["start"]):
            i += 1
            continue
        j = i
        while j < count and math.isnan(words[j]["start"]):
            j += 1
        left = words[i - 1]["end"] if i > 0 else t1
        right = words[j]["start"] if j < count else t2
        right = max(left, right)
        step = (right - left) / (j - i)
        for k in range(i, j):
            words[k]["start"] = left + (k - i) * step
            words[k]["end"] = left + (k - i + 1) * step
        i = j
    return words


def trim_silence(words, envelope, hop):
    """Pull every word's end back to where its sound stops.

    The path through the CTC output gives each character one frame and hands
    the blank frames after it to the same character, so the last word before a
    pause "lasts" until the next one starts — seconds, sometimes. That is
    harmless for subtitles and wrong for cutting, where a word's end is where
    the cut goes. `envelope` is the loudness of the audio every `hop` seconds;
    a word ends shortly after its sound first falls quiet for `_TRIM_PAUSE`,
    "quiet" being under a twentieth of the file's loud passages. The *first*
    such pause, not the last loud moment: the next word's sound often begins a
    little before its timestamp, inside this word's span. Material that never
    goes quiet (speech over music) is left as it is.
    """
    if envelope is None or len(envelope) == 0:
        return words
    envelope = np.asarray(envelope, dtype=np.float64)
    quiet = float(np.percentile(envelope, 10))
    loud = float(np.percentile(envelope, 95))
    threshold = max(quiet * 2.5, loud * _VOICED_OF_LOUD, 1e-4)
    if threshold >= loud * 0.5:
        return words
    voiced = envelope > threshold
    pause = max(1, int(round(_TRIM_PAUSE / hop)))
    for word in words:
        start, end = word["start"], word["end"]
        if end - start <= _MIN_WORD:
            continue
        first = max(0, int(start / hop))
        last = min(len(voiced), int(math.ceil(end / hop)))
        span = voiced[first:last]
        hits = np.flatnonzero(span)
        if len(hits) == 0 or hits[0] * hop > _TRIM_UNVOICED:
            # Nothing audible where the word was placed (a devoiced syllable,
            # a whisper): it keeps a short stretch from its timestamp.
            word["end"] = min(end, start + _TRIM_UNVOICED)
            continue
        # The last voiced hop before the first gap of `pause` hops (or the last one at all).
        gaps = np.flatnonzero(np.diff(hits) > pause)
        final = hits[gaps[0]] if len(gaps) else hits[-1]
        if len(span) - 1 - final < pause and not len(gaps):
            continue  # the sound runs to the end of the span: nothing to trim
        sound_end = (first + int(final) + 1) * hop + _TRIM_TAIL
        word["end"] = min(end, max(sound_end, start + _MIN_WORD))
    return words


def align(
    segments,
    model,
    dictionary,
    blank,
    audio,
    device,
    language,
    report=None,
    envelope=None,
    hop=0.01,
):
    """All the words of `segments`, in time order, with `start` / `end` in seconds.

    `audio` is 16 kHz mono float32. `report(done, total)` is called per segment.
    With `envelope` (the audio's loudness every `hop` seconds) word ends are
    trimmed to the sound; see `trim_silence`.
    """
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    words = []
    for done, segment in enumerate(segments, 1):
        words.extend(
            align_segment(segment, model, dictionary, blank, audio, device, language)
        )
        if report is not None:
            report(done, len(segments))

    # One clock for the whole file: starts never go backwards and no word ends
    # before it starts, whatever the per-segment alignments said at the seams.
    previous = 0.0
    for word in words:
        word["start"] = max(previous, float(word["start"]))
        word["end"] = max(word["start"], float(word["end"]))
        previous = word["start"]
    words = trim_silence(words, envelope, hop)
    # Punctuation rides on the end of the word before it, wherever that now is.
    for i, word in enumerate(words):
        if i > 0 and word["text"] and all(_is_mark(c) for c in word["text"]):
            at = min(word["start"], words[i - 1]["end"])
            if word["end"] - word["start"] <= _MIN_WORD:
                word["start"] = word["end"] = max(at, words[i - 1]["start"])
    return words
