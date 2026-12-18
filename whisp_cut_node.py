"""WhispCut — cut a video by its transcript.

The node loads the kept frame ranges of a video file back to back, with the
audio of the same ranges, and writes the transcript of what is left as SRT
(optionally burned into the frames). Which ranges to keep is decided in the
panel (`web/whisp_cut.js`): it transcribes the file, shows the words, and turns
a selection of words into frame ranges that can then be adjusted a frame at a
time. Everything the panel needs without queueing the graph goes through the
HTTP routes registered at the bottom of this file.
"""

import asyncio
import io
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from fractions import Fraction

import numpy as np
import torch
from PIL import Image

import folder_paths

from . import cuts, subtitles, transcribe, video_source
from .progress import Progress, check_interrupt

try:
    from comfy_api.input_impl import VideoFromComponents
    from comfy_api.util import VideoComponents

    _VIDEO_IMPORT_ERROR = None
except ImportError as exc:  # ComfyUI too old to have the VIDEO type
    VideoFromComponents = None
    VideoComponents = None
    _VIDEO_IMPORT_ERROR = exc

ROUTE = "/whispcut"

# Seconds of fade on either side of a cut in the audio. Two waveforms butted
# together at arbitrary samples click; a few milliseconds of fade do not sound
# like a fade and remove the click.
_JOINT_FADE = 0.004

_MAX_SUBTITLE_WIDTH = 200


def _list_video_files():
    input_dir = folder_paths.get_input_directory()
    try:
        names = [
            f
            for f in os.listdir(input_dir)
            if os.path.isfile(os.path.join(input_dir, f))
        ]
    except OSError:
        return []
    try:
        files = set(folder_paths.filter_files_content_types(names, ["video"]))
    except Exception:
        files = set()
    # The MIME table does not know every container; the extension list catches
    # the rest (.mkv on a bare Windows install, for one).
    files.update(f for f in names if video_source.is_video_file(f))
    return sorted(files)


def cut_audio(path, index, ranges):
    """The audio of the kept ranges, joined, as a ComfyUI AUDIO dict; None without a track.

    Each range's audio is fitted to the exact number of samples its frames
    last, counted cumulatively so rounding never drifts against the picture,
    and the joints get a few milliseconds of fade.
    """
    layout = video_source.audio_format(path)
    if layout is None:
        return None
    rate, channels = layout
    fps = Fraction(index.frame_rate)
    chunks = []
    frames_done = 0
    for position, (start, end) in enumerate(ranges):
        count = end - start
        wanted = int(round((frames_done + count) * rate / fps)) - int(
            round(frames_done * rate / fps)
        )
        frames_done += count
        chunk = np.zeros((channels, wanted), dtype=np.float32)
        decoded = video_source.decode_audio(
            path, index.frame_time(start), float(count / fps)
        )
        if decoded is not None and decoded[1] == rate:
            samples = decoded[0][:channels, :wanted]
            chunk[: samples.shape[0], : samples.shape[1]] = samples
        fade = min(int(rate * _JOINT_FADE), wanted // 2)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            if position > 0:
                chunk[:, :fade] *= ramp
            if position < len(ranges) - 1:
                chunk[:, -fade:] *= ramp[::-1]
        chunks.append(chunk)
    waveform = np.concatenate(chunks, axis=1)
    if waveform.shape[1] == 0:
        return None
    return {
        "waveform": torch.from_numpy(waveform).unsqueeze(0),
        "sample_rate": rate,
    }


def _check_memory(count, height, width):
    needed = count * height * width * 3 * 4
    try:
        import psutil

        available = psutil.virtual_memory().available
    except Exception:
        return
    if needed > available * 0.9:
        raise ValueError(
            f"The kept ranges are {count} frames of {width}x{height}, which is "
            f"{needed / 2**30:.1f} GB as an IMAGE batch, and {available / 2**30:.1f} GB "
            "of memory is free. Keep less of the file, or scale the video down "
            "before loading it."
        )


class WhispCut:
    """Cut a video by its transcript; emit the result as VIDEO, IMAGE, AUDIO and SRT."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file": (
                    # The leading blank is the default, so a freshly added node
                    # never silently points at whatever file happens to sort first.
                    ["", *_list_video_files()],
                    {
                        "default": "",
                        "tooltip": "Video file in the ComfyUI input directory. Upload or drop one onto the node.",
                    },
                ),
                "model": (
                    transcribe.MODELS,
                    {
                        "default": transcribe.DEFAULT_MODEL,
                        "tooltip": "Whisper model used to transcribe. Downloaded into models/whisperx on first use (tiny 75 MB … large-v3 3 GB). Larger is more accurate and slower; large-v3-turbo is nearly as accurate as large-v3 at several times the speed.",
                    },
                ),
                "language": (
                    transcribe.LANGUAGES,
                    {
                        "default": "auto",
                        "tooltip": "Language spoken in the video. 'auto' lets Whisper detect it. The word-alignment model for the language is downloaded into models/whisperx on first use.",
                    },
                ),
                "ranges": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Frame ranges to keep, as start-end with the end excluded, e.g. 0-120, 300-452. Empty keeps the whole file. The panel writes this; it can be typed or linked as well.",
                    },
                ),
                "text_edits": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Corrections to the transcribed text, written by the panel when a word is edited (JSON, tied to the transcript they were made on). Empty means none.",
                    },
                ),
                "burn_subtitles": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "burn in",
                        "label_off": "off",
                        "tooltip": "Draw the subtitles into the frames of the video and images outputs. The srt output is written either way.",
                    },
                ),
                "font": (
                    subtitles.font_names(),
                    {
                        "default": subtitles.AUTO_FONT,
                        "tooltip": "Font of the burned-in subtitles, from the fonts installed on the machine running ComfyUI (plus any in this node's fonts folder or models/fonts). 'auto' picks one that has Japanese glyphs when there is one.",
                    },
                ),
                "subtitle_size": (
                    "FLOAT",
                    {
                        "default": 5.0,
                        "min": 1.0,
                        "max": 30.0,
                        "step": 0.1,
                        "round": 0.1,
                        "tooltip": "Font size of the burned-in subtitles, in percent of the frame height.",
                    },
                ),
                "subtitle_x": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "round": 0.001,
                        "tooltip": "Horizontal position of the centre of the subtitles, 0 (left) to 1 (right). Drag the subtitle on the preview to set it.",
                    },
                ),
                "subtitle_y": (
                    "FLOAT",
                    {
                        "default": 0.9,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "round": 0.001,
                        "tooltip": "Vertical position of the centre of the subtitles, 0 (top) to 1 (bottom). Text that would leave the frame is pushed back inside.",
                    },
                ),
                "subtitle_width": (
                    "INT",
                    {
                        "default": 40,
                        "min": 0,
                        "max": _MAX_SUBTITLE_WIDTH,
                        "step": 1,
                        "tooltip": "Longest subtitle line, in half-width characters (a Japanese character counts as 2, so 40 is 20 of them). A new subtitle also starts at a pause and after a sentence. 0: no length limit. Applies to the srt output too.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("VIDEO", "IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("video", "images", "audio", "srt")
    FUNCTION = "cut"
    CATEGORY = "whispcut"
    DESCRIPTION = (
        "Cuts a video by its transcript. The panel transcribes the file with "
        "Whisper and word-level alignment (the WhisperX method), shows the "
        "words, and turns a selection of them into frame ranges to keep or "
        "remove; cut points get a margin (or snap to the quietest point nearby) "
        "and can be adjusted frame by frame. Outputs the kept ranges as a VIDEO "
        "with audio, an IMAGE batch, the AUDIO, and the subtitles of what is "
        "left as SRT text — optionally burned into the frames."
    )

    def cut(
        self,
        file,
        model,
        language,
        ranges,
        text_edits,
        burn_subtitles,
        font,
        subtitle_size,
        subtitle_x,
        subtitle_y,
        subtitle_width,
    ):
        path = folder_paths.get_annotated_filepath(file)
        options = (
            model,
            language,
            ranges,
            text_edits,
            burn_subtitles,
            font,
            subtitle_size,
            subtitle_x,
            subtitle_y,
            subtitle_width,
        )
        index = video_source.get_index(path, Progress(_claimed_frames(path)))
        try:
            return self._cut(path, index, *options)
        except video_source.IndexMismatch:
            # The packet scan did not describe what the decoder produced; a
            # full decode is the truth, and the ranges are read again by it.
            index = video_source.get_index(
                path, Progress(_claimed_frames(path)), decoded=True
            )
            return self._cut(path, index, *options)

    def _cut(
        self,
        path,
        index,
        model,
        language,
        ranges,
        text_edits,
        burn_subtitles,
        font,
        subtitle_size,
        subtitle_x,
        subtitle_y,
        subtitle_width,
    ):
        if VideoFromComponents is None or VideoComponents is None:
            raise RuntimeError(
                "This ComfyUI build has no VIDEO support (comfy_api.input_impl is "
                f"unavailable): {_VIDEO_IMPORT_ERROR}"
            )
        kept = cuts.parse_ranges(ranges, index.frame_count)
        count = sum(end - start for start, end in kept)
        _check_memory(count, index.height, index.width)

        images = torch.empty(
            (count, index.height, index.width, 3), dtype=torch.float32
        )
        bar = Progress(count)
        offset = 0
        for start, end in kept:
            video_source.decode_range(
                path,
                start,
                end,
                images,
                offset,
                index=index,
                progress=lambda done, base=offset: bar(base + done, count),
            )
            offset += end - start

        audio = cut_audio(path, index, kept)

        # The transcript comes from the cache the panel filled; a node run
        # without the panel (the API, a fresh machine) transcribes here.
        speech = Progress(0)
        transcript = transcribe.transcribe(
            path,
            model,
            language,
            lambda text, done, total: speech(done, total) if total else check_interrupt(),
        )
        words = cuts.apply_edits(transcript, text_edits)
        timeline = cuts.Timeline(index, kept)
        cue_list = cuts.build_cues(
            words, timeline, transcript.get("language"), subtitle_width
        )
        srt = cuts.to_srt(cue_list)

        fps = Fraction(index.frame_rate)
        if burn_subtitles and cue_list:
            burning = Progress(len(cue_list))
            subtitles.burn(
                images,
                cue_list,
                float(fps),
                font,
                subtitle_size,
                subtitle_x,
                subtitle_y,
                burning.set,
            )

        video = VideoFromComponents(
            VideoComponents(images=images, frame_rate=fps, audio=audio)
        )
        return (video, images, audio, srt)

    @classmethod
    def IS_CHANGED(cls, file, model=None, language=None, **kwargs):
        if not file:
            return float("nan")
        path = folder_paths.get_annotated_filepath(file)
        # The transcript is an input the graph cannot see: transcribing again
        # in the panel has to re-run the node.
        return f"{os.path.getmtime(path)}:{transcribe.cache_stamp(path, model, language)}"

    @classmethod
    def VALIDATE_INPUTS(cls, file, ranges="", text_edits="", **kwargs):
        if not file:
            return "No video file selected"
        if not folder_paths.exists_annotated_filepath(file):
            return f"Invalid video file: {file}"
        try:
            # Syntax only; the frame count is not known without opening the file.
            cuts.parse_ranges(ranges, 1 << 62)
            cuts.parse_edits(text_edits)
        except ValueError as exc:
            return str(exc)
        return True


def _claimed_frames(path):
    """The container's own frame count, for sizing the index progress bar."""
    try:
        import av

        with av.open(path) as container:
            for stream in container.streams:
                if stream.type == "video":
                    return int(stream.frames or 0)
    except Exception:
        pass
    return 0


# --- UI routes ------------------------------------------------------------------
#
# What the panel cannot get from the graph without queueing it: the file's
# frame count and rate, an exact frame to look at, the waveform, the transcript
# (cached, or made on request as a job the panel polls), the cut points for a selection of words, the
# subtitle lines for the current cut, and a rendered subtitle to lay over the
# preview.

_THUMB_CACHE_LIMIT = 128
_thumb_cache = OrderedDict()

_WAVEFORM_CACHE_LIMIT = 16
_waveform_cache = OrderedDict()

_SUBTITLE_CACHE_LIMIT = 64
_subtitle_cache = OrderedDict()


def _resolve_file(name):
    """The on-disk path for an input-directory file name, or None if it is not one."""
    if not name or not folder_paths.exists_annotated_filepath(name):
        return None
    return folder_paths.get_annotated_filepath(name)


def _info(path):
    index = video_source.get_index(path)
    return {
        "frames": index.frame_count,
        "fps": float(index.frame_rate),
        "width": index.width,
        "height": index.height,
        "duration": index.duration,
        "audio": video_source.audio_format(path) is not None,
        "key": f"{os.path.getmtime(path):.0f}-{os.path.getsize(path)}",
    }


def _thumbnail(path, frame, size):
    """JPEG bytes of one frame, bounded to `size`."""
    key = (video_source.file_key(path), int(frame), int(size))
    cached = _thumb_cache.get(key)
    if cached is not None:
        _thumb_cache.move_to_end(key)
        return cached
    image = Image.fromarray(video_source.read_frame(path, int(frame)))
    if size > 0 and max(image.size) > size:
        image.thumbnail((size, size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    data = buffer.getvalue()
    _thumb_cache[key] = data
    while len(_thumb_cache) > _THUMB_CACHE_LIMIT:
        _thumb_cache.popitem(last=False)
    return data


def _waveform(path, bins):
    """Audio peaks across the span the panel's track covers, or `{"audio": False}`.

    The track maps its width onto frames 0..N-1, so the window is the first
    frame's time to the last one's and a peak sits under the frame it sounds
    with.
    """
    bins = max(1, min(int(bins), video_source.MAX_WAVEFORM_BINS))
    key = (video_source.file_key(path), bins)
    cached = _waveform_cache.get(key)
    if cached is not None:
        _waveform_cache.move_to_end(key)
        return cached
    index = video_source.get_index(path)
    count = index.frame_count
    start = index.frame_time(0) if count else 0.0
    span = index.frame_time(count - 1) - start if count > 1 else 0.0
    if span <= 0:
        span = index.duration
    peaks = video_source.audio_peaks(path, start, span, bins)
    result = {"audio": False} if peaks is None else {"audio": True, **peaks}
    _waveform_cache[key] = result
    while len(_waveform_cache) > _WAVEFORM_CACHE_LIMIT:
        _waveform_cache.popitem(last=False)
    return result


def _panel_transcript(path, transcript):
    """The transcript as the panel wants it: every word with the frames it covers.

    Each word is `[start, end, text, first frame, end frame (excluded), middle
    frame]`; the middle frame is the one the word is judged kept or cut by,
    here and in the node alike.
    """
    index = video_source.get_index(path)
    last = max(0, index.frame_count - 1)
    words = []
    for start, end, text in transcript.get("words", []):
        first = max(0, min(int(np.floor(index.position_at(start))), last))
        stop = max(first + 1, min(int(np.ceil(index.position_at(end))), last + 1))
        words.append(
            [start, end, text, first, stop, cuts.middle_frame(index, start, end)]
        )
    return {
        "id": transcript.get("id"),
        "model": transcript.get("model"),
        "language": transcript.get("language"),
        "device": transcript.get("device"),
        "words": words,
    }


def _cues(path, model, language, ranges, text_edits, width):
    transcript = transcribe.load_cached(path, model, language)
    if transcript is None:
        return None
    index = video_source.get_index(path)
    kept = cuts.parse_ranges(ranges, index.frame_count)
    words = cuts.apply_edits(transcript, text_edits)
    cue_list = cuts.build_cues(
        words, cuts.Timeline(index, kept), transcript.get("language"), width
    )
    return {"cues": cue_list, "srt": cuts.to_srt(cue_list)}


def _snap(path, items, mode, margin):
    index = video_source.get_index(path)
    envelope = video_source.speech_envelope(path) if mode == "auto" else None
    return {"frames": cuts.snap(index, envelope, items, mode, margin)}


def _subtitle_png(text, font, size, width, height):
    key = (text, font, round(float(size), 2), int(width), int(height))
    cached = _subtitle_cache.get(key)
    if cached is not None:
        _subtitle_cache.move_to_end(key)
        return cached
    overlay = subtitles.render(text, font, size, width, height)
    if overlay is None:
        overlay = np.zeros((1, 1, 4), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(overlay, "RGBA").save(buffer, format="PNG")
    data = buffer.getvalue()
    _subtitle_cache[key] = data
    while len(_subtitle_cache) > _SUBTITLE_CACHE_LIMIT:
        _subtitle_cache.popitem(last=False)
    return data


# Transcriptions started from the panel. A job outlives the request that
# started it, so a reloaded page (or a second look after a dropped connection)
# finds the work still running, or already done, instead of starting it again.
_JOB_LIMIT = 32
_jobs = OrderedDict()
_jobs_guard = threading.Lock()


def _job_key(path, model, language):
    return (*video_source.file_key(path), model, language)


def _new_job():
    now = time.monotonic()
    return {
        "state": "running",
        "text": "Starting…",
        "done": 0,
        "total": 0,
        "error": "",
        "started": now,
        "stage": now,
    }


def _job_view(job):
    now = time.monotonic()
    return {
        "state": job["state"],
        "text": job["text"],
        "done": job["done"],
        "total": job["total"],
        "error": job["error"],
        "elapsed": round(now - job["started"], 1),
        "stage_elapsed": round(now - job["stage"], 1),
    }


def _run_job(job, path, model, language, force):
    def report(text, done, total):
        if text != job["text"]:
            job["stage"] = time.monotonic()
        job.update(text=text, done=done, total=total)

    try:
        transcribe.transcribe(path, model, language, report, force=force)
        job["state"] = "done"
    except Exception as exc:
        logging.exception("WhispCut: transcription failed")
        job.update(state="error", error=str(exc) or type(exc).__name__)


def _register_routes():
    try:
        from aiohttp import web
        from server import PromptServer
    except ImportError:
        return
    instance = getattr(PromptServer, "instance", None)
    if instance is None:  # imported outside a running server (tests)
        return
    routes = instance.routes

    async def run(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    def bad_request(message):
        return web.json_response({"error": message}, status=400)

    def not_found():
        return web.json_response({"error": "No such input file"}, status=404)

    async def body_of(request):
        try:
            data = await request.json()
        except (ValueError, json.JSONDecodeError):
            data = None
        return data if isinstance(data, dict) else {}

    @routes.get(f"{ROUTE}/info")
    async def whispcut_info(request):
        path = _resolve_file(request.query.get("file", ""))
        if path is None:
            return not_found()
        try:
            return web.json_response(await run(_info, path))
        except Exception as exc:
            return bad_request(str(exc))

    @routes.get(f"{ROUTE}/frame")
    async def whispcut_frame(request):
        path = _resolve_file(request.query.get("file", ""))
        if path is None:
            return not_found()
        try:
            frame = int(request.query.get("frame", "0"))
            size = max(0, min(int(request.query.get("size", "512")), 2048))
            data = await run(_thumbnail, path, frame, size)
        except (ValueError, OSError) as exc:
            return bad_request(str(exc))
        return web.Response(
            body=data,
            content_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @routes.get(f"{ROUTE}/waveform")
    async def whispcut_waveform(request):
        path = _resolve_file(request.query.get("file", ""))
        if path is None:
            return not_found()
        try:
            bins = int(request.query.get("bins", video_source.WAVEFORM_BINS))
            return web.json_response(await run(_waveform, path, bins))
        except (ValueError, OSError) as exc:
            return bad_request(str(exc))

    @routes.get(f"{ROUTE}/transcript")
    async def whispcut_transcript(request):
        path = _resolve_file(request.query.get("file", ""))
        if path is None:
            return not_found()
        model = request.query.get("model", transcribe.DEFAULT_MODEL)
        language = request.query.get("language", "auto")
        try:
            transcript = await run(transcribe.load_cached, path, model, language)
            if transcript is None:
                return web.json_response({"transcribed": False})
            data = await run(_panel_transcript, path, transcript)
            return web.json_response({"transcribed": True, **data})
        except Exception as exc:
            return bad_request(str(exc))

    @routes.post(f"{ROUTE}/transcribe")
    async def whispcut_transcribe(request):
        # Starts the work and answers at once; the panel then polls `job`.
        # One request held open for the whole transcription would have to
        # outlast a model download of several minutes, and the browser's fetch
        # (or anything between it and the server) gives up long before that.
        body = await body_of(request)
        path = _resolve_file(str(body.get("file", "")))
        if path is None:
            return not_found()
        model = str(body.get("model", transcribe.DEFAULT_MODEL))
        language = str(body.get("language", "auto"))
        if model not in transcribe.MODELS or language not in transcribe.LANGUAGES:
            return bad_request(f"Unknown model or language: {model} / {language}")
        key = _job_key(path, model, language)
        with _jobs_guard:
            job = _jobs.get(key)
            if job is None or job["state"] != "running":
                job = _jobs[key] = _new_job()
                asyncio.get_running_loop().run_in_executor(
                    None, _run_job, job, path, model, language, bool(body.get("force"))
                )
                while len(_jobs) > _JOB_LIMIT:
                    stale = next((k for k, j in _jobs.items() if j["state"] != "running"), None)
                    if stale is None:
                        break
                    del _jobs[stale]
        return web.json_response(_job_view(job))

    @routes.get(f"{ROUTE}/job")
    async def whispcut_job(request):
        path = _resolve_file(request.query.get("file", ""))
        if path is None:
            return not_found()
        key = _job_key(
            path,
            request.query.get("model", transcribe.DEFAULT_MODEL),
            request.query.get("language", "auto"),
        )
        with _jobs_guard:
            job = _jobs.get(key)
        return web.json_response(_job_view(job) if job else {"state": "none"})

    @routes.post(f"{ROUTE}/snap")
    async def whispcut_snap(request):
        body = await body_of(request)
        path = _resolve_file(str(body.get("file", "")))
        if path is None:
            return not_found()
        try:
            items = list(body.get("items") or [])
            mode = "auto" if body.get("mode") == "auto" else "fixed"
            margin = max(-2.0, min(float(body.get("margin", 0.1)), 2.0))
            return web.json_response(await run(_snap, path, items, mode, margin))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            return bad_request(str(exc))

    @routes.post(f"{ROUTE}/cues")
    async def whispcut_cues(request):
        body = await body_of(request)
        path = _resolve_file(str(body.get("file", "")))
        if path is None:
            return not_found()
        try:
            width = max(0, min(int(body.get("width", 40)), _MAX_SUBTITLE_WIDTH))
            result = await run(
                _cues,
                path,
                str(body.get("model", transcribe.DEFAULT_MODEL)),
                str(body.get("language", "auto")),
                str(body.get("ranges", "")),
                str(body.get("text_edits", "")),
                width,
            )
        except (ValueError, TypeError, OSError) as exc:
            return bad_request(str(exc))
        if result is None:
            return web.json_response({"transcribed": False, "cues": [], "srt": ""})
        return web.json_response({"transcribed": True, **result})

    @routes.get(f"{ROUTE}/subtitle")
    async def whispcut_subtitle(request):
        try:
            query = request.query
            data = await run(
                _subtitle_png,
                query.get("text", "")[:2000],
                query.get("font", subtitles.AUTO_FONT),
                max(1.0, min(float(query.get("size", "5")), 30.0)),
                max(16, min(int(query.get("width", "1280")), 16384)),
                max(16, min(int(query.get("height", "720")), 16384)),
            )
        except (ValueError, OSError) as exc:
            return bad_request(str(exc))
        return web.Response(
            body=data,
            content_type="image/png",
            headers={"Cache-Control": "private, max-age=3600"},
        )


_register_routes()
