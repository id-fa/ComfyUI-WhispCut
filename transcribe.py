"""Speech to words with timestamps: the WhisperX pipeline, and its on-disk cache.

Three stages, the ones WhisperX runs: voice activity detection cuts the audio
into spans of at most 30 seconds, faster-whisper transcribes the spans in
batches without timestamps, and a wav2vec2 model aligns each span's text to its
audio (`alignment.py`) to give every word — every character, in Japanese and
Chinese — a start and an end.

The `whisperx` package itself is deliberately not a dependency: it pins the
PyTorch version and would replace ComfyUI's. faster-whisper is the engine it
uses for the first two stages anyway, and the alignment is a port of its own.

Both models are downloaded on first use into `models/whisperx/` — the Whisper
model picked on the node, and the alignment model of the language (chosen on
the node or detected from the audio).

A transcript is expensive, so it is cached as JSON under the ComfyUI user
directory, keyed on the file (path, modification time, size), the model and the
requested language. The panel and the node read the same cache: what the panel
showed while cutting is what the node writes as subtitles.
"""

import ctypes
import gc
import glob
import hashlib
import json
import logging
import os
import sys
import threading

import folder_paths

from . import alignment, video_source

VERSION = 1

MODELS = [
    "tiny",
    "base",
    "small",
    "medium",
    "large-v2",
    "large-v3",
    "large-v3-turbo",
]
DEFAULT_MODEL = "large-v3-turbo"

# "auto" lets Whisper detect the language; the rest are the languages an
# alignment model exists for, the two most likely first.
LANGUAGES = [
    "auto",
    "ja",
    "en",
    *sorted(code for code in alignment.ALIGN_MODELS if code not in ("ja", "en")),
]

# The longest span handed to Whisper at once, which is its context window.
_SPAN_SECONDS = 30.0

_lock = threading.Lock()

# Set once the GPU has refused to run Whisper, so later runs go straight to the CPU.
_gpu_failed = False
_cuda_paths_added = False


def _models_dir(kind):
    path = os.path.join(folder_paths.models_dir, "whisperx", kind)
    os.makedirs(path, exist_ok=True)
    return path


def _cache_dir():
    return os.path.join(folder_paths.get_user_directory(), "whispcut")


def cache_path(path, model, language):
    """Where the transcript of `path` by `model` in `language` is (or would be) cached."""
    key = video_source.file_key(path)
    digest = hashlib.sha1(
        json.dumps([*key, model, language, VERSION]).encode("utf-8")
    ).hexdigest()[:12]
    stem = os.path.splitext(os.path.basename(path))[0]
    return os.path.join(_cache_dir(), f"{stem}.{model}.{language}.{digest}.json")


def load_cached(path, model, language):
    """The cached transcript, or None when this file has not been transcribed this way."""
    try:
        with open(cache_path(path, model, language), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != VERSION:
        return None
    return data


def cache_stamp(path, model, language):
    """Changes whenever the cached transcript does; 0 when there is none."""
    try:
        return os.stat(cache_path(path, model, language)).st_mtime_ns
    except OSError:
        return 0


def _store(path, model, language, transcript):
    target = cache_path(path, model, language)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    partial = target + ".part"
    with open(partial, "w", encoding="utf-8") as handle:
        json.dump(transcript, handle, ensure_ascii=False)
    os.replace(partial, target)


def _free_memory(before_loading):
    """Hand VRAM back and forth with ComfyUI around a transcription."""
    gc.collect()
    try:
        import comfy.model_management as mm

        if before_loading:
            mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception:  # outside ComfyUI, or a build without these
        pass


def _add_cuda_library_paths():
    """Help CTranslate2 find the CUDA libraries it was built against.

    faster-whisper runs on CTranslate2, which loads cuBLAS and cuDNN by name
    when it first touches the GPU. A ComfyUI environment has PyTorch's copies,
    but not necessarily of the same major version (CTranslate2 4.x wants CUDA
    12's `cublas64_12` whatever PyTorch was built for). The matching libraries
    can be installed as pip packages (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`),
    which put them in `site-packages/nvidia/*/bin` (`lib` on Linux), where
    nothing looks by itself. Loading them here by full path is enough: a later
    load by name finds the copy already in the process.
    """
    global _cuda_paths_added
    if _cuda_paths_added:
        return
    _cuda_paths_added = True
    windows = sys.platform == "win32"
    folders = []
    for root in sys.path:
        for package in ("cublas", "cudnn"):
            folder = os.path.join(root, "nvidia", package, "bin" if windows else "lib")
            if os.path.isdir(folder):
                folders.append(folder)
    if not folders:
        return
    if windows:
        os.environ["PATH"] = os.pathsep.join(
            [*folders, os.environ.get("PATH", "")]
        )
    patterns = (
        ("cublasLt64_*.dll", "cublas64_*.dll", "cudnn*64_*.dll")
        if windows
        else ("libcublasLt.so.*", "libcublas.so.*", "libcudnn*.so.*")
    )
    for pattern in patterns:
        for folder in folders:
            for library in sorted(glob.glob(os.path.join(folder, pattern))):
                try:
                    ctypes.CDLL(library)
                except OSError:
                    pass


def _cuda_available():
    if _gpu_failed:
        return False
    try:
        import ctranslate2
        import torch

        if not (torch.cuda.is_available() and ctranslate2.get_cuda_device_count() > 0):
            return False
    except Exception:
        return False
    _add_cuda_library_paths()
    return True


def _spans(audio):
    """Speech spans of at most 30 seconds, as `{"start", "end"}` in seconds.

    Silero VAD finds the speech; neighbouring pieces are then merged for as
    long as the span from the first one's start stays inside Whisper's window,
    silence included. Each span is later aligned against its own audio, so the
    pauses inside it cost nothing.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    pieces = get_speech_timestamps(
        audio,
        VadOptions(max_speech_duration_s=_SPAN_SECONDS, min_silence_duration_ms=160),
    )
    spans = []
    for piece in pieces:
        start = piece["start"] / video_source.SPEECH_RATE
        end = piece["end"] / video_source.SPEECH_RATE
        if spans and end - spans[-1]["start"] <= _SPAN_SECONDS:
            spans[-1]["end"] = end
        else:
            spans.append({"start": start, "end": end})
    return spans


def _whisper(audio, spans, model_name, language, device, report):
    """(language, segments, device) from faster-whisper on `device`."""
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    report(f"Loading Whisper {model_name} (downloaded on first use)…", 0, 0)
    model = WhisperModel(
        model_name,
        device=device,
        compute_type="float16" if device == "cuda" else "int8",
        download_root=_models_dir("faster-whisper"),
    )
    try:
        pipeline = BatchedInferencePipeline(model)
        found, info = pipeline.transcribe(
            audio,
            language=None if language == "auto" else language,
            clip_timestamps=spans,
            without_timestamps=True,
            vad_filter=False,
            batch_size=8 if device == "cuda" else 2,
        )
        segments = []
        for segment in found:
            text = segment.text.strip()
            if text:
                segments.append(
                    {"start": segment.start, "end": segment.end, "text": text}
                )
            report("Transcribing…", len(segments), len(spans))
        return info.language, segments, device
    finally:
        del model
        _free_memory(False)


def _recognize(audio, spans, model_name, language, report):
    device = "cuda" if _cuda_available() else "cpu"
    try:
        return _whisper(audio, spans, model_name, language, device, report)
    except RuntimeError as exc:
        if device == "cpu":
            raise
        # CTranslate2 needs its own CUDA libraries (cuBLAS, cuDNN), which are
        # not always the ones PyTorch brought; the CPU is slow but works.
        global _gpu_failed
        _gpu_failed = True
        logging.warning(
            "WhispCut: Whisper could not run on the GPU (%s); using the CPU from "
            "now on. For GPU speed, install the CUDA 12 libraries CTranslate2 "
            "needs: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12",
            exc,
        )
        return _whisper(audio, spans, model_name, language, "cpu", report)


def _align(audio, segments, language, report, envelope):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    report(f"Loading the {language} alignment model (downloaded on first use)…", 0, 0)
    model, dictionary, blank = alignment.load_align_model(
        language, device, _models_dir("align")
    )
    try:
        return alignment.align(
            segments,
            model,
            dictionary,
            blank,
            audio,
            device,
            language,
            lambda done, total: report("Aligning words…", done, total),
            envelope,
            video_source.ENVELOPE_HOP,
        )
    finally:
        del model
        _free_memory(False)


def transcript_id(words):
    """A short hash of a transcript's words: text corrections are tied to it."""
    return hashlib.sha1(
        json.dumps(words, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]


def transcribe(path, model, language, report=None, force=False):
    """The transcript of `path`: from the cache, or by running the models.

    `report(text, done, total)` is called as the work moves on (`total` 0 while
    there is nothing to count) and may raise to abandon it. One transcription
    runs at a time; a second caller waits and then usually finds the cache.

    The result is `{"id", "model", "language", "device", "duration", "words"}`
    with `words` a list of `[start, end, text]` in seconds on the container's
    clock and `device` where Whisper ran ("cuda" or "cpu").
    """
    if model not in MODELS:
        raise ValueError(f"Unknown Whisper model '{model}'")
    if language not in LANGUAGES:
        raise ValueError(f"Unsupported language '{language}'")
    report = report or (lambda text, done, total: None)

    with _lock:
        if not force:
            cached = load_cached(path, model, language)
            if cached is not None:
                return cached
        try:
            import faster_whisper  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "WhispCut needs the faster-whisper package to transcribe: run "
                "`pip install faster-whisper` in ComfyUI's Python environment "
                f"(or install this node's requirements.txt). ({exc})"
            ) from exc

        report("Reading the audio…", 0, 0)
        audio = video_source.decode_speech(
            path, lambda done, total: report("Reading the audio…", done, total)
        )
        envelope = video_source.store_envelope(path, audio)

        detected = None if language == "auto" else language
        device = None
        words = []
        if audio is not None:
            report("Finding speech…", 0, 0)
            spans = _spans(audio)
            if spans:
                _free_memory(True)
                detected, segments, device = _recognize(
                    audio, spans, model, language, report
                )
                if detected not in alignment.ALIGN_MODELS:
                    raise ValueError(
                        f"Whisper detected the language '{detected}', which has no "
                        "alignment model. Pick the language on the node instead "
                        "of 'auto'."
                    )
                if segments:
                    words = _align(audio, segments, detected, report, envelope)

        words = [
            [round(w["start"], 3), round(w["end"], 3), w["text"]]
            for w in words
            if w["text"]
        ]
        transcript = {
            "version": VERSION,
            "id": transcript_id(words),
            "model": model,
            "language": detected,
            "device": device,
            "duration": round(audio.shape[0] / video_source.SPEECH_RATE, 3)
            if audio is not None
            else 0.0,
            "words": words,
        }
        _store(path, model, language, transcript)
        return transcript
