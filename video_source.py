"""Frame-exact access to a video file, shared by the WhispCut node and its UI routes.

Everything here is keyed on *frame indices in decode order*, never on timestamps.
The browser, the thumbnail route, the cut list and the node itself all have to
agree on what "frame 340" is, and the only way to guarantee that across seeks is
to know every frame's pts and seek to the remembered pts afterwards.

There are two ways to learn the pts. `scan_index` reads the packets without
decoding them — a fraction of a second where a decode takes minutes — and is
used whenever the container and codec are ones where a packet is a frame and a
spot check agrees. `build_index` decodes the whole file, which is the fallback
for everything else. Both are cached per file.

The audio side serves three customers: the node's AUDIO output (`decode_audio`,
the file's own sample rate and channels), the panel's waveform (`audio_peaks`)
and the transcriber (`decode_speech`, 16 kHz mono on the container's clock, and
`speech_envelope`, the loudness curve the cut points are snapped to).
"""

import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from fractions import Fraction

import av
import numpy as np
import torch
from av.error import FFmpegError, InvalidDataError

# Seconds to seek short of an audio range's start; see `decode_audio`.
_AUDIO_SEEK_MARGIN = 1.0

# What Whisper and the wav2vec2 aligners are trained on.
SPEECH_RATE = 16000

# One loudness value per this many seconds of speech audio.
ENVELOPE_HOP = 0.01

_INDEX_CACHE_LIMIT = 32

_VIDEO_EXTENSIONS = (
    ".mp4",
    ".webm",
    ".mkv",
    ".mov",
    ".m4v",
    ".avi",
    ".wmv",
    ".flv",
    ".mpg",
    ".mpeg",
    ".ts",
    ".m2ts",
)


@dataclass
class VideoIndex:
    """Everything about a file that the frame-exact paths need."""

    path: str
    width: int  # after display rotation
    height: int
    frame_rate: Fraction
    time_base: Fraction
    rotation: int  # quadrants, as `np.rot90` wants them
    pts: np.ndarray  # int64 [N]; -1 where the decoder gave no timestamp
    decoded: bool  # True when the pts came from decoded frames, not a packet scan
    _edges: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def frame_count(self):
        return int(self.pts.shape[0])

    @property
    def seekable(self):
        """Seeking by remembered pts is only safe when every frame has one and they increase."""
        if self.frame_count == 0 or bool((self.pts < 0).any()):
            return False
        return bool((np.diff(self.pts) > 0).all())

    @property
    def duration(self):
        return float(self.frame_count / self.frame_rate) if self.frame_rate else 0.0

    def frame_time(self, frame):
        """Presentation time of `frame` in seconds, on the container's own clock."""
        if self.seekable:
            return float(self.pts[frame] * self.time_base)
        return float(frame / self.frame_rate)

    @property
    def edges(self):
        """Times of the N + 1 frame boundaries: frame `k` is shown over `edges[k]..edges[k + 1]`."""
        if self._edges is None:
            count = self.frame_count
            step = float(1 / self.frame_rate) if self.frame_rate else 0.0
            if self.seekable:
                times = self.pts.astype(np.float64) * float(self.time_base)
            else:
                times = np.arange(count, dtype=np.float64) * step
            last = times[-1] + step if count else 0.0
            self._edges = np.append(times, last)
        return self._edges

    def boundary_at(self, seconds):
        """The frame boundary (0..N) nearest to `seconds`."""
        edges = self.edges
        k = int(np.searchsorted(edges, seconds))
        if k <= 0:
            return 0
        if k >= len(edges):
            return len(edges) - 1
        return k if edges[k] - seconds <= seconds - edges[k - 1] else k - 1

    def position_at(self, seconds):
        """`seconds` as a fractional frame position (0..N), for mapping times through a cut list."""
        edges = self.edges
        return float(np.interp(seconds, edges, np.arange(len(edges), dtype=np.float64)))


def is_video_file(name):
    return name.lower().endswith(_VIDEO_EXTENSIONS)


def _rotation_quadrant(frame):
    rotation = getattr(frame, "rotation", 0) or 0
    return int(round(rotation // 90)) % 4


def _first_video_stream(container):
    if not container.streams.video:
        raise ValueError("The file has no video stream")
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    return stream


def _decoded_frames(container, stream):
    """Yield frames packet by packet, skipping packets the decoder rejects.

    `container.decode()` would abort on the first corrupt packet; demuxing and
    decoding per packet lets a damaged file still yield the frames it has.
    """
    for packet in container.demux(stream):
        try:
            frames = packet.decode()
        except InvalidDataError:
            logging.info("pyav decode error, skipping packet")
            continue
        yield from frames


def _to_rgb(frame, rotation):
    rgb = frame.to_ndarray(format="rgb24")
    if rotation:
        rgb = np.rot90(rgb, k=rotation, axes=(0, 1))
    return np.ascontiguousarray(rgb)


# --- index ---------------------------------------------------------------------

_cache = OrderedDict()
_cache_guard = threading.Lock()
_build_locks = {}


def file_key(path):
    st = os.stat(path)
    return (os.path.abspath(path), st.st_mtime_ns, st.st_size)


def build_index(path, progress=None):
    """Decode the whole file once, recording each frame's pts.

    `progress(done, total)` is called per frame; `total` is the container's own
    frame count claim, which may be 0 when the format does not record one.
    """
    pts = []
    rotation = None
    with av.open(path) as container:
        stream = _first_video_stream(container)
        total = int(stream.frames or 0)
        time_base = (
            Fraction(stream.time_base) if stream.time_base else Fraction(1, 1000)
        )
        frame_rate = Fraction(stream.average_rate) if stream.average_rate else None
        width, height = int(stream.width), int(stream.height)

        for frame in _decoded_frames(container, stream):
            if rotation is None:
                rotation = _rotation_quadrant(frame)
            pts.append(-1 if frame.pts is None else int(frame.pts))
            if progress is not None:
                progress(len(pts), total)

    if not pts:
        raise ValueError(f"No frames could be decoded from '{path}'")

    pts = np.asarray(pts, dtype=np.int64)
    if frame_rate is None or frame_rate <= 0:
        # No average rate in the header: derive one from the timestamps, or give up
        # and call it 1 fps the way ComfyUI's own loader does.
        span = (
            (pts[-1] - pts[0]) * time_base if len(pts) > 1 and (pts >= 0).all() else 0
        )
        frame_rate = (
            Fraction(len(pts) - 1) / span if span > 0 else Fraction(1)
        ).limit_denominator(10000)

    rotation = rotation or 0
    if rotation % 2:
        width, height = height, width

    return VideoIndex(
        path=os.path.abspath(path),
        width=width,
        height=height,
        frame_rate=frame_rate,
        time_base=time_base,
        rotation=rotation,
        pts=pts,
        decoded=True,
    )


class IndexMismatch(ValueError):
    """A packet-scan index disagreed with what the decoder produced.

    Raised by `decode_range`; the answer is `get_index(path, decoded=True)`,
    which replaces the scan with a full decode.
    """


# Where a packet scan is trusted to list the frames: containers that store a
# pts per packet, and codecs whose packets each decode to exactly one shown
# frame. Anything else (AVI has no pts, MPEG-TS may start mid-GOP or carry one
# field per packet, VP8 has invisible alt-ref packets) is indexed by decoding.
_SCAN_FORMATS = ("mp4", "mov", "matroska", "webm")
_SCAN_CODECS = ("h264", "hevc", "vp9", "av1", "prores", "mjpeg")


def _codec_name(stream):
    context = stream.codec_context
    codec = getattr(context, "codec", None)
    # The codec's own name, not the decoder's ("av1", not "libdav1d").
    return getattr(codec, "canonical_name", None) or context.name


def _scan_packets(container, stream, progress=None):
    """(sorted pts, pts of the last keyframe) from the packets alone, or None if unusable."""
    total = int(stream.frames or 0)
    pts = []
    last_key = None
    for packet in container.demux(stream):
        if packet.dts is None and packet.size == 0:
            continue  # the flush packet demux() ends with
        if packet.is_corrupt or packet.pts is None:
            return None
        if getattr(packet, "is_discard", False):
            continue  # cut off by an edit list; the decoder drops its frame too
        pts.append(int(packet.pts))
        if packet.is_keyframe and (last_key is None or packet.pts > last_key):
            last_key = int(packet.pts)
        if progress is not None:
            progress(len(pts), total)
    if not pts or last_key is None:
        return None
    pts = np.sort(np.asarray(pts, dtype=np.int64))
    if len(pts) > 1 and not bool((np.diff(pts) > 0).all()):
        return None
    return pts, last_key


def scan_index(path, progress=None):
    """A `VideoIndex` from the packets alone; None when that is not safe.

    Reading packets costs I/O and nothing else, so this takes a fraction of a
    second on a file whose full decode takes minutes. It is only an index if
    the sorted packet pts are exactly the frames the decoder will produce, in
    order, so beyond the container/codec allowlist two spot checks have to
    pass: the first decoded frame is the first pts (a stream that starts
    mid-GOP fails here), and decoding from the last keyframe yields exactly the
    pts listed from there to the end (a packet that is not one frame fails
    here). `decode_range` checks every frame it reads against the scan again.
    """
    with av.open(path) as container:
        if not any(name in container.format.name.split(",") for name in _SCAN_FORMATS):
            return None
        stream = _first_video_stream(container)
        if _codec_name(stream) not in _SCAN_CODECS:
            return None
        time_base = Fraction(stream.time_base) if stream.time_base else None
        frame_rate = Fraction(stream.average_rate) if stream.average_rate else None
        if time_base is None or frame_rate is None or frame_rate <= 0:
            return None
        width, height = int(stream.width), int(stream.height)
        scanned = _scan_packets(container, stream, progress)
    if scanned is None:
        return None
    pts, last_key = scanned

    with av.open(path) as container:
        stream = _first_video_stream(container)
        first = next(_decoded_frames(container, stream), None)
        if first is None or first.pts != pts[0]:
            return None
        rotation = _rotation_quadrant(first)
        container.seek(last_key, stream=stream, backward=True, any_frame=False)
        tail = sorted(
            int(f.pts)
            for f in _decoded_frames(container, stream)
            if f.pts is not None and f.pts >= last_key
        )
    if tail != pts[pts >= last_key].tolist():
        return None

    if rotation % 2:
        width, height = height, width
    return VideoIndex(
        path=os.path.abspath(path),
        width=width,
        height=height,
        frame_rate=frame_rate,
        time_base=time_base,
        rotation=rotation,
        pts=pts,
        decoded=False,
    )


def get_index(path, progress=None, decoded=False):
    """The cached index for `path`, building it on first use.

    A packet scan is tried first and a full decode only where a scan cannot be
    trusted; `decoded=True` insists on the decode (the answer to an
    `IndexMismatch`) and replaces a cached scan. Concurrent requests for the
    same file (the UI asks for info and a thumbnail at once) share one build.
    """
    key = file_key(path)

    def cached():
        index = _cache.get(key)
        if index is not None and (index.decoded or not decoded):
            _cache.move_to_end(key)
            return index
        return None

    with _cache_guard:
        index = cached()
        if index is not None:
            return index
        lock = _build_locks.setdefault(key, threading.Lock())
    with lock:
        with _cache_guard:
            index = cached()
        if index is None:
            index = None if decoded else scan_index(path, progress)
            if index is None:
                index = build_index(path, progress)
            with _cache_guard:
                _cache[key] = index
                _cache.move_to_end(key)
                while len(_cache) > _INDEX_CACHE_LIMIT:
                    _cache.popitem(last=False)
                _build_locks.pop(key, None)
    return index


# --- frames --------------------------------------------------------------------


def _frames_from(container, stream, index, start):
    """Yield (frame_index, av.VideoFrame) from `start` onward, seeking when the index allows.

    One generator is used throughout: a packet can decode to several frames, and
    starting a second generator after the seek loop would drop the rest of the
    packet the loop stopped in.
    """
    frames = _decoded_frames(container, stream)
    i = 0
    if index.seekable and start > 0:
        target = int(index.pts[start])
        container.seek(target, stream=stream, backward=True, any_frame=False)
        for frame in frames:
            if frame.pts is not None and frame.pts >= target:
                if frame.pts != target:
                    logging.warning(
                        "Seek landed on pts %s instead of %s in '%s'",
                        frame.pts,
                        target,
                        index.path,
                    )
                yield start, frame
                i = start + 1
                break
        else:
            return
    for frame in frames:
        if i >= start:
            yield i, frame
        i += 1


def read_frame(path, frame, index=None):
    """One frame as uint8 RGB [H, W, 3], display-rotated."""
    index = index or get_index(path)
    if frame < 0 or frame >= index.frame_count:
        raise ValueError(f"frame {frame} is outside 0..{index.frame_count - 1}")
    with av.open(path) as container:
        stream = _first_video_stream(container)
        for i, decoded in _frames_from(container, stream, index, frame):
            if i == frame:
                return _to_rgb(decoded, index.rotation)
    raise ValueError(f"Frame {frame} could not be decoded from '{path}'")


def decode_range(path, start, end, out, offset=0, index=None, progress=None):
    """Write frames `start <= i < end` into `out[offset:]` as float32 RGB in 0..1.

    `out` is the caller's `[N, H, W, 3]` tensor: a cut list is several ranges
    that end up back to back, and filling one preallocated tensor means the
    batch never exists twice (once per range and once concatenated).
    `progress(done)` is called per frame with the count written by this call.
    """
    index = index or get_index(path)
    if not 0 <= start < end <= index.frame_count:
        raise ValueError(
            f"Frame range {start}..{end} is not within 0..{index.frame_count}"
        )
    count = end - start
    filled = 0
    with av.open(path) as container:
        stream = _first_video_stream(container)
        for i, decoded in _frames_from(container, stream, index, start):
            if i >= end:
                break
            if not index.decoded and decoded.pts != index.pts[i]:
                raise IndexMismatch(
                    f"Frame {i} of '{path}' decoded with pts {decoded.pts}, not "
                    f"the {int(index.pts[i])} its packets listed"
                )
            rgb = _to_rgb(decoded, index.rotation)
            out[offset + filled] = torch.from_numpy(rgb).float().div_(255.0)
            filled += 1
            if progress is not None:
                progress(filled)

    if filled != count:
        raise (ValueError if index.decoded else IndexMismatch)(
            f"Decoded {filled} of the {count} requested frames from '{path}'"
        )


# --- audio ---------------------------------------------------------------------


def _decodable_audio_stream(container):
    # Streams FFmpeg has no decoder for carry no codec context, and decoding
    # their packets crashes the process (iPhone APAC spatial audio, for one).
    for stream in reversed(container.streams.audio):
        if stream.codec_context is not None:
            return stream
    return None


def audio_format(path):
    """(sample rate, channel count) of the audio `decode_audio` would return, or None without a track."""
    try:
        with av.open(path) as container:
            stream = _decodable_audio_stream(container)
            if stream is None:
                return None
            rate = int(stream.sample_rate or 0)
            channels = int(stream.codec_context.channels or 0)
            return (rate, channels) if rate > 0 and channels > 0 else None
    except FFmpegError:
        return None


def decode_audio(path, start_time, duration):
    """The audio between `start_time` and `start_time + duration` as (float32 [C, S], sample_rate).

    Times are on the container's clock, the same one `VideoIndex.frame_time`
    reports, so the waveform lines up with the frames of the same range. Returns
    None when there is no usable audio; a missing track is never an error.
    """
    try:
        with av.open(path) as container:
            stream = _decodable_audio_stream(container)
            if stream is None:
                return None
            stream.thread_type = "AUTO"
            sample_rate = int(stream.sample_rate or 0)
            if sample_rate <= 0:
                return None
            resampler = av.audio.resampler.AudioResampler(format="fltp")
            end_time = start_time + duration
            wanted = int(round(duration * sample_rate))

            # Seek a little short of the start: an AAC decoder needs a packet or
            # two of priming after a seek, and some demuxers land on the packet
            # *after* the target. Frames before `start_time` are skipped below.
            if start_time > 0 and stream.time_base:
                container.seek(
                    int(max(0.0, start_time - _AUDIO_SEEK_MARGIN) / stream.time_base),
                    stream=stream,
                    backward=True,
                )

            chunks = []
            have = 0
            for packet in container.demux(stream):
                try:
                    frames = packet.decode()
                except InvalidDataError:
                    continue
                for frame in frames:
                    for resampled in resampler.resample(frame):
                        t0 = resampled.time
                        if t0 is None:
                            continue
                        samples = resampled.to_ndarray()
                        if t0 >= end_time:
                            break
                        skip = int(round((start_time - t0) * sample_rate))
                        if skip >= samples.shape[-1]:
                            continue
                        if skip > 0:
                            samples = samples[..., skip:]
                        chunks.append(samples)
                        have += samples.shape[-1]
                    if have >= wanted:
                        break
                if have >= wanted:
                    break
    except FFmpegError as exc:
        logging.warning("Audio could not be read from '%s': %s", path, exc)
        return None

    if not chunks:
        return None
    waveform = np.concatenate(chunks, axis=1)[..., :wanted]
    if waveform.shape[-1] == 0:
        return None
    return np.ascontiguousarray(waveform, dtype=np.float32), sample_rate


# Columns of the waveform the panel draws. The route's default is wider than
# any node is likely to be on screen; the panel folds it down to its own pixels.
WAVEFORM_BINS = 2048
MAX_WAVEFORM_BINS = 8192


def audio_peaks(path, start_time, duration, bins=WAVEFORM_BINS):
    """Min/max of the audio in `bins` equal slices of `[start_time, start_time + duration)`.

    This is what the panel draws under the timeline, so the window is the one
    the track spans (first frame to last, on the container's clock) and bin `i`
    sits under the frames of the same time. The track is decoded once and
    folded into the bins as it streams, so a long file never holds its
    waveform in memory. Peaks are taken across channels and returned as int8
    (-127..127), which is all a few dozen pixels of height can show. None when
    there is no usable audio.
    """
    bins = max(1, min(int(bins), MAX_WAVEFORM_BINS))
    if not duration > 0:
        return None
    low = np.zeros(bins, dtype=np.float32)
    high = np.zeros(bins, dtype=np.float32)
    try:
        with av.open(path) as container:
            stream = _decodable_audio_stream(container)
            if stream is None:
                return None
            stream.thread_type = "AUTO"
            sample_rate = int(stream.sample_rate or 0)
            if sample_rate <= 0:
                return None
            channels = 0
            resampler = av.audio.resampler.AudioResampler(format="fltp")
            scale = bins / (duration * sample_rate)  # bins per sample
            following = 0  # where a frame without a timestamp is taken to start
            done = False
            for packet in container.demux(stream):
                try:
                    frames = packet.decode()
                except InvalidDataError:
                    continue
                for frame in frames:
                    for resampled in resampler.resample(frame):
                        samples = resampled.to_ndarray()
                        count = samples.shape[-1]
                        if count == 0:
                            continue
                        channels = int(samples.shape[0])
                        t0 = resampled.time
                        first = (
                            following
                            if t0 is None
                            else int(round((t0 - start_time) * sample_rate))
                        )
                        following = first + count
                        if first * scale >= bins:
                            done = True
                            break
                        cells = np.floor(
                            (first + np.arange(count, dtype=np.int64)) * scale
                        ).astype(np.int64)
                        keep = (cells >= 0) & (cells < bins)
                        if not keep.any():
                            continue
                        cells = cells[keep]
                        # `cells` never decreases, so each bin is one run and
                        # `reduceat` over the run starts folds it in one call.
                        starts = np.flatnonzero(np.diff(cells, prepend=cells[0] - 1))
                        which = cells[starts]
                        low[which] = np.minimum(
                            low[which],
                            np.minimum.reduceat(samples.min(axis=0)[keep], starts),
                        )
                        high[which] = np.maximum(
                            high[which],
                            np.maximum.reduceat(samples.max(axis=0)[keep], starts),
                        )
                    if done:
                        break
                if done:
                    break
    except FFmpegError as exc:
        logging.warning("Audio could not be read from '%s': %s", path, exc)
        return None

    def quantized(values):
        return np.round(np.clip(values, -1.0, 1.0) * 127).astype(np.int8).tolist()

    return {
        "bins": bins,
        "low": quantized(low),
        "high": quantized(high),
        "sample_rate": sample_rate,
        "channels": channels,
    }


# --- speech --------------------------------------------------------------------

_ENVELOPE_CACHE_LIMIT = 8
_envelope_cache = OrderedDict()
_envelope_guard = threading.Lock()


def decode_speech(path, progress=None):
    """The whole audio track as 16 kHz mono float32, or None when there is none.

    Sample `i` is the sound at `i / 16000` seconds *on the container's clock*:
    a track that starts late is padded with silence and one that starts before
    zero is cut, so a time the transcriber reports can be looked up in the
    video's frame times without an offset. `progress(done, total)` counts
    seconds.
    """
    try:
        with av.open(path) as container:
            stream = _decodable_audio_stream(container)
            if stream is None:
                return None
            stream.thread_type = "AUTO"
            total = (
                float(stream.duration * stream.time_base)
                if stream.duration and stream.time_base
                else 0.0
            )
            resampler = av.audio.resampler.AudioResampler(
                format="flt", layout="mono", rate=SPEECH_RATE
            )
            chunks = []
            have = 0
            first = True
            drop = 0  # samples before time zero still to be thrown away

            def take(resampled):
                nonlocal have, first, drop
                samples = resampled.to_ndarray().reshape(-1)
                if first:
                    first = False
                    lead = int(round((resampled.time or 0.0) * SPEECH_RATE))
                    if lead > 0:
                        chunks.append(np.zeros(lead, dtype=np.float32))
                        have += lead
                    else:
                        drop = -lead
                if drop:
                    cut = min(drop, samples.shape[0])
                    samples = samples[cut:]
                    drop -= cut
                if samples.shape[0]:
                    chunks.append(samples.astype(np.float32, copy=False))
                    have += samples.shape[0]

            for packet in container.demux(stream):
                try:
                    frames = packet.decode()
                except InvalidDataError:
                    continue
                for frame in frames:
                    for resampled in resampler.resample(frame):
                        take(resampled)
                if progress is not None:
                    progress(have / SPEECH_RATE, total)
            for resampled in resampler.resample(None):
                take(resampled)
    except FFmpegError as exc:
        logging.warning("Audio could not be read from '%s': %s", path, exc)
        return None
    if not chunks:
        return None
    audio = np.concatenate(chunks)
    return audio if audio.shape[0] else None


def envelope_of(audio):
    """RMS loudness of 16 kHz mono audio, one value per `ENVELOPE_HOP` seconds."""
    hop = int(SPEECH_RATE * ENVELOPE_HOP)
    count = audio.shape[0] // hop
    if count == 0:
        return np.zeros(0, dtype=np.float32)
    frames = audio[: count * hop].reshape(count, hop).astype(np.float64)
    power = (frames * frames).mean(axis=1)
    # Two hops per value: a 20 ms window, which is wide enough to ride over a
    # pitch period and narrow enough to find the gap between two words.
    power = (power + np.append(power[1:], power[-1])) / 2.0
    return np.sqrt(power).astype(np.float32)


def store_envelope(path, audio):
    """Remember the loudness curve of `path`, given its already decoded speech audio."""
    key = file_key(path)
    envelope = envelope_of(audio) if audio is not None else np.zeros(0, np.float32)
    with _envelope_guard:
        _envelope_cache[key] = envelope
        _envelope_cache.move_to_end(key)
        while len(_envelope_cache) > _ENVELOPE_CACHE_LIMIT:
            _envelope_cache.popitem(last=False)
    return envelope


def speech_envelope(path):
    """The loudness curve of `path`'s audio (empty when it has none), decoding it on first use."""
    key = file_key(path)
    with _envelope_guard:
        envelope = _envelope_cache.get(key)
        if envelope is not None:
            _envelope_cache.move_to_end(key)
            return envelope
    return store_envelope(path, decode_speech(path))
