"""The cut list and everything derived from it.

The edit is a list of kept frame ranges, `start-end` with the end excluded,
written in the node's `ranges` widget (`"0-120, 300-452"`; empty keeps the
whole file). Words only ever *propose* ranges — the panel turns a selection of
words into frame numbers through `snap`, and from then on the numbers are the
truth, which is what lets a cut point be nudged a frame at a time.

Also here: the mapping from source time to time in the cut result, the
subtitle lines built from the kept words, and SRT.
"""

import json
import logging
import math
import re
import unicodedata

import numpy as np

from . import alignment, video_source

# How far past a word's timestamp the quietest point is looked for even when
# the neighbouring word starts right there: alignments are off by about this.
_SNAP_SLACK = 0.04

# A subtitle line ends at a pause this long (seconds in the cut result), and is
# held on screen at least `_MIN_CUE` when nothing follows it sooner.
_CUE_PAUSE = 0.7
_MIN_CUE = 0.5

_SENTENCE_END = "。！？!?"
# Never the first thing on a subtitle line.
_CLOSERS = set("、。，．,.！？!?：；:;）)」』】〉》”’…‥ー～")


def parse_ranges(text, total):
    """The kept ranges as sorted, merged `(start, end)` tuples within `0..total`.

    Accepts `a-b` (or `a:b`) separated by commas, semicolons or whitespace; an
    empty string is the whole file. Raises ValueError on anything else, and when
    nothing is left inside the file.
    """
    text = re.sub(r"\s*([-:])\s*", r"\1", (text or "").strip())
    if not text:
        return [(0, int(total))]
    ranges = []
    for part in re.split(r"[,;\s]+", text):
        if not part:
            continue
        match = re.fullmatch(r"(\d+)[-:](\d+)", part)
        if match is None:
            raise ValueError(
                f"'{part}' is not a frame range; write ranges as start-end, "
                "for example 0-120, 300-452"
            )
        start, end = int(match.group(1)), min(int(match.group(2)), int(total))
        if end > start:
            ranges.append((start, end))
    ranges.sort()
    merged = []
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    if not merged:
        raise ValueError(
            f"The ranges '{text}' leave no frames of the file's {total}"
        )
    return merged


def format_ranges(ranges, total):
    """The widget text for `ranges`; the whole file is the empty string."""
    ranges = [(int(s), int(e)) for s, e in ranges]
    if ranges == [(0, int(total))]:
        return ""
    return ", ".join(f"{s}-{e}" for s, e in ranges)


def snap_time(envelope, side, kept, cut, mode, margin):
    """Where to cut between a kept word and its cut neighbour, in seconds.

    `kept` is the edge of the last word that stays and `cut` the facing edge of
    the first word that goes (None when there is no such word); `side` is
    "end" when the kept part ends here and "start" when it begins here.

    `fixed` keeps `margin` seconds beyond the kept word, but never more than
    the gap to the neighbour, so the margin is taken from the pause and not
    from the next word. A negative margin trims into the kept word instead.

    `auto` starts from the same place and looks at the audio: within the
    reach (and `_SNAP_SLACK` either side of it, since a timestamp is only so
    accurate) it finds the quietest stretch and cuts at the point of it nearest
    to where `fixed` would have cut. In a pause that is the full margin; where
    the margin would have landed on sound, it is the nearest quiet moment; and
    between two words that run together it is the dip between them.
    """
    sign = 1.0 if side == "end" else -1.0
    gap = math.inf if cut is None else max(0.0, (float(cut) - float(kept)) * sign)
    margin = float(margin)
    if mode != "auto" or envelope is None or len(envelope) == 0:
        reach = margin if margin <= 0 else min(margin, gap)
        return kept + sign * reach

    reach = min(max(margin, 0.0), gap)
    low = -_SNAP_SLACK
    high = reach + (_SNAP_SLACK if reach >= gap else 0.0)
    hop = video_source.ENVELOPE_HOP
    a = kept + sign * low
    b = kept + sign * high
    first = max(0, int(math.floor(min(a, b) / hop)))
    last = min(len(envelope) - 1, int(math.ceil(max(a, b) / hop)))
    if last < first:
        return kept + sign * reach
    window = envelope[first : last + 1].astype(np.float64)
    floor = float(window.min())
    quiet = np.flatnonzero(window <= max(floor * 1.5, floor + 1e-4))
    centres = (first + quiet + 0.5) * hop
    target = kept + sign * reach
    return float(centres[int(np.argmin(np.abs(centres - target)))])


def snap(index, envelope, items, mode, margin):
    """Frame boundaries (0..N) for a list of `{"side", "kept", "cut"}` cut points."""
    frames = []
    for item in items:
        side = "end" if item.get("side") == "end" else "start"
        cut = item.get("cut")
        seconds = snap_time(
            envelope,
            side,
            float(item["kept"]),
            None if cut is None else float(cut),
            mode,
            margin,
        )
        frames.append(index.boundary_at(seconds))
    return frames


class Timeline:
    """Source time to time in the cut result, for one index and one cut list."""

    def __init__(self, index, ranges):
        self.index = index
        self.starts = np.asarray([r[0] for r in ranges], dtype=np.float64)
        self.ends = np.asarray([r[1] for r in ranges], dtype=np.float64)
        self.fps = float(index.frame_rate)

    def kept_frame(self, frame):
        """True when source frame `frame` is inside a kept range."""
        return bool(((self.starts <= frame) & (frame < self.ends)).any())

    def out_time(self, seconds):
        """When `seconds` of the source plays in the result; a cut time maps to the cut."""
        position = self.index.position_at(seconds)
        kept = (np.clip(position, self.starts, self.ends) - self.starts).sum()
        return float(kept / self.fps)


def middle_frame(index, start, end):
    """The frame a word is judged by: the one showing at the middle of its sound."""
    frame = int(math.floor(index.position_at((start + end) / 2.0)))
    return max(0, min(frame, index.frame_count - 1))


def parse_edits(text):
    """(`transcript id`, `{word index: text}`) from the `text_edits` widget."""
    text = (text or "").strip()
    if not text:
        return None, {}
    try:
        data = json.loads(text)
        edits = {int(k): str(v) for k, v in dict(data.get("edits") or {}).items()}
        return data.get("id"), edits
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError(
            'text_edits must be JSON like {"id": "…", "edits": {"12": "text"}} '
            f"(or empty): {exc}"
        ) from exc


def apply_edits(transcript, text):
    """The transcript's words as `[start, end, text]` with the text corrections applied.

    Corrections are tied to the transcript they were typed against; after a
    re-transcription that came out differently they would land on the wrong
    words, so they are dropped (and the log says so).
    """
    words = [list(word) for word in transcript.get("words", [])]
    ident, edits = parse_edits(text)
    if not edits:
        return words
    if ident != transcript.get("id"):
        logging.warning(
            "WhispCut: text_edits belong to another transcript (%s, this one is "
            "%s) and are ignored.",
            ident,
            transcript.get("id"),
        )
        return words
    for position, replacement in edits.items():
        if 0 <= position < len(words):
            words[position][2] = replacement
    return words


def _width(text):
    """Display width in half-width columns."""
    return sum(2 if unicodedata.east_asian_width(c) in "WFA" else 1 for c in text)


def build_cues(words, timeline, language, max_width):
    """Subtitle lines for the kept words, as dicts with `start`, `end`, `text`, `first`, `last`.

    Times are in the cut result; `first` / `last` are indices into `words`. A
    line ends at a pause, at the end of a sentence once it is reasonably long,
    and when the next word would make it wider than `max_width` half-width
    columns (0: no width limit) — in which case it is broken after its last
    comma, if it has one far enough in, rather than wherever the limit fell.
    Words whose middle falls in a cut are left out, as are words whose text
    was corrected to nothing.
    """
    spaced = language not in alignment.LANGUAGES_WITHOUT_SPACES
    joiner = " " if spaced else ""
    max_width = max(0, int(max_width))
    index = timeline.index

    def mark(text):  # punctuation that closes what came before it
        return set(text) <= _CLOSERS

    def join(parts):
        text = ""
        for part in parts:
            text += ("" if not text or mark(part[2]) else joiner) + part[2]
        return text

    lines = []  # each a list of (start, end, text, word index)
    line = []
    for i, (start, end, text) in enumerate(words):
        text = str(text).strip()
        if not text or not timeline.kept_frame(middle_frame(index, start, end)):
            continue
        t0 = timeline.out_time(start)
        part = (t0, max(t0, timeline.out_time(end)), text, i)
        if line and not mark(text):
            body = join(line)
            ended = body[-1] in _SENTENCE_END or (spaced and body[-1] == ".")
            long_enough = max_width == 0 or _width(body) >= max_width * 0.4
            if t0 - line[-1][1] > _CUE_PAUSE or (ended and long_enough):
                lines.append(line)
                line = []
            elif max_width and _width(join([*line, part])) > max_width:
                # Too wide: break after the last comma that leaves a decent
                # first half, and carry the rest over to the new line.
                at = len(line)
                for k in range(len(line) - 1, 0, -1):
                    if mark(line[k - 1][2][-1]):
                        if _width(join(line[:k])) >= max_width * 0.3:
                            at = k
                        break
                lines.append(line[:at])
                line = line[at:]
        line.append(part)
    if line:
        lines.append(line)

    cues = [
        {
            "start": parts[0][0],
            "end": max(part[1] for part in parts),
            "text": join(parts),
            "first": parts[0][3],
            "last": parts[-1][3],
        }
        for parts in lines
    ]
    for position, cue in enumerate(cues):
        limit = cues[position + 1]["start"] if position + 1 < len(cues) else math.inf
        cue["end"] = min(max(cue["end"], cue["start"] + _MIN_CUE), max(limit, cue["start"]))
    return [cue for cue in cues if cue["end"] > cue["start"]]


def _stamp(seconds):
    millis = max(0, int(round(seconds * 1000)))
    hours, millis = divmod(millis, 3600000)
    minutes, millis = divmod(millis, 60000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def to_srt(cues):
    """The cues as SubRip text."""
    blocks = [
        f"{number}\n{_stamp(cue['start'])} --> {_stamp(cue['end'])}\n{cue['text']}\n"
        for number, cue in enumerate(cues, 1)
    ]
    return "\n".join(blocks)
