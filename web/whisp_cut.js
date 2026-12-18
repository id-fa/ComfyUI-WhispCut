import { app } from "../../scripts/app.js"
import { api } from "../../scripts/api.js"

// The panel for `WhispCut`: a scrubbable preview of the chosen file, the kept
// frame ranges as bands with draggable ends on a timeline, and the transcript,
// whose words are selected to keep or remove parts of the video.
//
// Everything the Python node reads is a plain widget (`file`, `model`,
// `language`, `ranges`, `text_edits`, the subtitle settings); the panel only
// drives them and reads them back, so typing into the `ranges` widget and
// dragging a handle are the same operation, and the node works from the API
// with no panel at all. Panel-only state (playhead, margin settings, toggles)
// lives in `node.properties.whispcut`, which the workflow saves but the prompt
// never sends.
//
// The edit itself is the list of kept frame ranges. Words never hold state of
// their own: "keep only", "delete" and "restore" ask the server where to cut
// around the selected words (`/whispcut/snap`, which applies the margin or
// finds the quietest point) and rewrite the ranges; a word then shows as cut
// when the frame at the middle of its sound is outside every range. That is
// what makes a cut adjustable frame by frame afterwards.
//
// The file is previewed with a <video> element pointed at `/view`; a
// container the browser cannot decode falls back to server-rendered frames
// (stepping, no playback). Frame numbers come from the server's index, never
// from `video.duration`.

const NODE_CLASS = "WhispCut"
const PROP = "whispcut"
const ROUTE = "/whispcut"
const ACCENT = "#38bdf8"
const CUT = "#f87171"
const MIN_WIDTH = 620
const PANEL_MIN_HEIGHT = 700
const THUMB_SIZE = 256
const PREVIEW_SIZE = 768
const HANDLE_GRAB = 8 // px either side of a range handle that grabs it
const TRACK_HEIGHT = 28
const WAVE_TRACK_HEIGHT = 64 // the track's height while it carries the waveform
const WAVE_BINS = 8192
const ZOOM_STEP = 1.5
const MIN_VIEW_FRAMES = 16
const WAVE_COLOR = "#9aa4b1"
const UNDO_LIMIT = 50
const PAUSE_MARK = 0.7 // seconds of silence between two words that gets a mark in the transcript
const NO_SPACE_LANGUAGES = ["ja", "zh"]
// How long before a kept range ends the preview jumps to the next one, so the
// first sound of the cut part is not heard.
const SKIP_LOOKAHEAD = 0.015
const JOB_POLL_MS = 800
const JOB_MAX_MISSES = 40 // about half a minute of unanswered polls before giving up

const MB = 1024 * 1024
const DEFAULT_UPLOAD_LIMIT_MB = 100 // ComfyUI's --max-upload-size default

function uploadLimitAdvice(file, limit, sure) {
  const mb = (n) => (n >= 10 * MB ? Math.round(n / MB) : (n / MB).toFixed(1))
  const cap = limit ? `${mb(limit)} MB` : `${DEFAULT_UPLOAD_LIMIT_MB} MB unless changed`
  return (
    `Upload failed: "${file.name}" (${mb(file.size)} MB) is ${sure ? "" : "probably "}over ComfyUI's upload limit (${cap}). ` +
    `Copy the file into ComfyUI's input folder and press R to refresh the file list, ` +
    `or restart ComfyUI with a higher --max-upload-size (in MB).`
  )
}

const STYLE = `
.wc-root { display:flex; flex-direction:column; gap:5px; height:100%; box-sizing:border-box;
  padding:6px; font:12px/1.3 sans-serif; color:#ddd; background:#1b1b1b; border-radius:6px;
  overflow:hidden; outline:none; user-select:none; }
.wc-root:focus-within { box-shadow: inset 0 0 0 1px ${ACCENT}55; }
.wc-row { display:flex; align-items:center; gap:5px; flex-wrap:wrap; min-height:22px; flex-shrink:0; }
.wc-row .wc-grow { flex:1 1 auto; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.wc-root button { background:#2e2e2e; color:#ddd; border:1px solid #444; border-radius:4px;
  padding:2px 7px; font:inherit; cursor:pointer; line-height:16px; white-space:nowrap; }
.wc-root button:hover { background:#3a3a3a; }
.wc-root button:disabled { opacity:.45; cursor:default; }
.wc-root button.wc-on { background:${ACCENT}; color:#000; border-color:${ACCENT}; }
.wc-root button.wc-danger:not(:disabled) { border-color:${CUT}88; }
.wc-root input, .wc-root select { background:#111; color:#ddd; border:1px solid #444; border-radius:3px;
  font:inherit; padding:1px 4px; height:20px; box-sizing:border-box; }
.wc-root input[type=number] { width:62px; text-align:right; }
.wc-root input.wc-small { width:52px; }
.wc-root input[type=range] { width:60px; padding:0; border:none; background:none; accent-color:${ACCENT}; cursor:pointer; }
.wc-root input[type=range]:disabled { opacity:.45; cursor:default; }
.wc-row .wc-status.wc-wrap { white-space:normal; overflow:visible; user-select:text; }
.wc-muted { color:#888; }
.wc-accent { color:${ACCENT}; }
.wc-error { color:#ff6b6b; }
@keyframes wc-spin { to { transform:rotate(360deg); } }
@keyframes wc-slide { to { background-position:40px 0; } }
.wc-spinner::before { content:""; display:inline-block; width:10px; height:10px; margin-right:6px;
  vertical-align:-1px; border-radius:50%; border:2px solid #555; border-top-color:${ACCENT};
  animation:wc-spin .8s linear infinite; }
.wc-progress { display:none; height:3px; border-radius:2px; flex-shrink:0; background:#333; overflow:hidden; }
.wc-progress > div { height:100%; width:100%;
  background:repeating-linear-gradient(90deg, ${ACCENT} 0 20px, ${ACCENT}33 20px 40px); background-size:40px 3px;
  animation:wc-slide .7s linear infinite; }
.wc-progress.wc-known > div { background:${ACCENT}; animation:none; transition:width .2s; }
.wc-busy .wc-progress { display:block; }
.wc-busy .wc-status { color:${ACCENT}; }
@keyframes wc-pulse { 50% { box-shadow:0 0 0 4px ${ACCENT}55; } }
.wc-root button.wc-primary:not(:disabled) { background:${ACCENT}; color:#000; border-color:${ACCENT}; font-weight:600;
  padding:3px 14px; animation:wc-pulse 1.6s ease-in-out infinite; }
.wc-root button.wc-primary:not(:disabled):hover { background:#7dd3fc; }
.wc-cta { display:flex; flex-direction:column; align-items:center; justify-content:center; gap:8px; height:100%;
  min-height:80px; cursor:default; text-align:center; }
.wc-root .wc-cta button { font-size:15px; padding:7px 26px; }
.wc-check { display:inline-flex; align-items:center; gap:4px; cursor:pointer; color:#ccc; }
.wc-check input { width:auto; height:auto; margin:0; accent-color:${ACCENT}; cursor:pointer; }
.wc-preview { position:relative; flex:1 1 0; min-height:120px; background:#000; border-radius:4px;
  overflow:hidden; display:flex; align-items:center; justify-content:center; }
.wc-preview video, .wc-preview img.wc-still { max-width:100%; max-height:100%; width:100%; height:100%;
  object-fit:contain; display:block; }
.wc-drop { position:absolute; inset:0; display:none; align-items:center; justify-content:center;
  background:${ACCENT}22; border:2px dashed ${ACCENT}; color:#fff; font-size:14px; pointer-events:none; }
.wc-empty { position:absolute; inset:0; display:flex; align-items:center; justify-content:center;
  color:#777; text-align:center; padding:12px; pointer-events:none; }
.wc-sub { position:absolute; display:none; cursor:move; touch-action:none; max-width:none; max-height:none; }
.wc-sub:hover { outline:1px dashed ${ACCENT}; }
.wc-cutnote { position:absolute; top:6px; right:6px; display:none; padding:1px 7px; border-radius:4px;
  font-size:12px; color:#fff; background:${CUT}cc; pointer-events:none; }
.wc-loading { position:absolute; left:50%; top:50%; transform:translate(-50%,-50%); display:none; z-index:2;
  max-width:90%; box-sizing:border-box; padding:10px 18px; font-size:16px; color:#fff; background:rgba(0,0,0,.78);
  border-radius:8px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; pointer-events:none; }
.wc-loading.wc-spinner::before, .wc-wavenote.wc-spinner::before { width:13px; height:13px; margin-right:8px; vertical-align:-2px; }
.wc-timeline { display:flex; flex-direction:column; gap:2px; flex-shrink:0; }
.wc-ruler { position:relative; height:12px; font-size:10px; color:#999; }
.wc-ruler span { position:absolute; top:0; transform:translateX(-50%); white-space:nowrap; }
.wc-ruler span:first-child { transform:none; }
.wc-ruler span:last-child { transform:translateX(-100%); }
.wc-track { position:relative; height:${TRACK_HEIGHT}px; background:#0f0f0f; border-radius:4px; cursor:pointer;
  box-shadow:inset 0 1px 3px rgba(0,0,0,.6); overflow:hidden; touch-action:none; }
.wc-track.wc-waveon { height:${WAVE_TRACK_HEIGHT}px; }
.wc-wave { position:absolute; inset:0; width:100%; height:100%; display:none; pointer-events:none; }
.wc-waveon .wc-wave { display:block; }
.wc-wavenote { position:absolute; left:50%; top:50%; transform:translate(-50%,-50%); padding:3px 10px;
  font-size:14px; color:#fff; background:rgba(0,0,0,.7); border-radius:5px; white-space:nowrap; pointer-events:none; }
.wc-wavenote:empty { display:none; }
.wc-lane { position:absolute; top:0; bottom:0; left:0; width:100%; pointer-events:none; }
.wc-scroll { position:relative; height:8px; background:#0f0f0f; border-radius:4px; touch-action:none; }
.wc-thumb-bar { position:absolute; top:1px; bottom:1px; min-width:8px; background:#333; border-radius:3px; pointer-events:none; }
.wc-scroll.wc-zoomed { cursor:grab; }
.wc-scroll.wc-zoomed .wc-thumb-bar { background:${ACCENT}; }
.wc-fill { position:absolute; top:0; bottom:0; background:${ACCENT}33; pointer-events:none; }
.wc-fill.wc-selrange { background:${ACCENT}66; }
.wc-wsel { position:absolute; top:0; height:4px; background:#facc15; pointer-events:none; }
.wc-rhandle { position:absolute; top:0; bottom:0; width:4px; margin-left:-2px; background:${ACCENT}; pointer-events:none;
  box-shadow:0 0 3px #000; }
.wc-playhead { position:absolute; top:0; bottom:0; width:2px; margin-left:-1px; background:#ff4d4d; pointer-events:none; }
.wc-playhead::before { content:""; position:absolute; top:0; left:-4px; border:5px solid transparent; border-top-color:#ff4d4d; }
.wc-thumbs { display:flex; gap:6px; flex-shrink:0; }
.wc-thumb { flex:1 1 0; min-width:0; display:flex; flex-direction:column; gap:2px; align-items:stretch; }
.wc-thumb .wc-img { height:72px; background:#000; border-radius:3px; display:flex; align-items:center; justify-content:center; overflow:hidden; }
.wc-thumb img { max-width:100%; max-height:100%; object-fit:contain; }
.wc-thumb .wc-caprow { display:flex; align-items:center; gap:4px; }
.wc-thumb .wc-cap { flex:1 1 0; min-width:0; font-size:13px; text-align:center; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.wc-thumb button { padding:0 6px; }
.wc-words { flex:0.7 1 0; min-height:92px; overflow-y:auto; background:#111; border:1px solid #333; border-radius:4px;
  padding:4px 6px; font-size:15px; line-height:1.75; cursor:text; word-break:break-all; }
.wc-words.wc-spaced .wc-w { margin-right:.3em; }
.wc-w { border-radius:3px; padding:1px 0; cursor:pointer; }
.wc-w:hover { background:#2a2a2a; }
.wc-w.wc-cut { color:#666; text-decoration:line-through; text-decoration-color:${CUT}; }
.wc-w.wc-edited { border-bottom:1px dotted #facc15; }
.wc-w.wc-sel { background:${ACCENT}55; }
.wc-w.wc-sel.wc-cut { background:${ACCENT}2a; }
.wc-w.wc-now { box-shadow:0 2px 0 #ff4d4d; }
.wc-pause { color:#555; margin:0 .35em; font-size:11px; pointer-events:none; }
.wc-words input.wc-edit { height:22px; font-size:14px; min-width:3em; }
.wc-note { color:#777; font-size:12px; white-space:normal; word-break:normal; cursor:default; }
`

function el(tag, props = {}, children = []) {
  const node = document.createElement(tag)
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v
    else if (k === "style") Object.assign(node.style, v)
    else if (k === "text") node.textContent = v
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v)
    else if (v !== undefined) node.setAttribute(k, v)
  }
  for (const c of children) if (c) node.appendChild(c)
  return node
}

function ensureStyle() {
  if (document.getElementById("whispcut-style")) return
  document.head.appendChild(el("style", { id: "whispcut-style", text: STYLE }))
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v))
}

function fmtTime(seconds) {
  if (!isFinite(seconds)) return "0:00.00"
  const m = Math.floor(seconds / 60)
  const s = seconds - m * 60
  return `${m}:${s.toFixed(2).padStart(5, "0")}`
}

function splitName(name) {
  const i = name.lastIndexOf("/")
  return i < 0 ? ["", name] : [name.slice(0, i), name.slice(i + 1)]
}

// Sorted, merged [start, end) pairs inside 0..total; touching ranges become one.
function normalizeRanges(ranges, total) {
  const list = ranges
    .map(([s, e]) => [clamp(Math.round(s), 0, total), clamp(Math.round(e), 0, total)])
    .filter(([s, e]) => e > s)
    .sort((a, b) => a[0] - b[0] || a[1] - b[1])
  const out = []
  for (const [s, e] of list) {
    const last = out[out.length - 1]
    if (last && s <= last[1]) last[1] = Math.max(last[1], e)
    else out.push([s, e])
  }
  return out
}

// Mirrors cuts.parse_ranges: "a-b, c-d" with the end excluded; "" is the whole
// file; null when the text is not a list of ranges or leaves nothing.
function parseRanges(text, total) {
  text = String(text ?? "").trim().replace(/\s*([-:])\s*/g, "$1")
  if (!text) return [[0, total]]
  const out = []
  for (const part of text.split(/[,;\s]+/)) {
    if (!part) continue
    const m = /^(\d+)[-:](\d+)$/.exec(part)
    if (!m) return null
    out.push([Number(m[1]), Number(m[2])])
  }
  const list = normalizeRanges(out, total)
  return list.length ? list : null
}

function formatRanges(ranges, total) {
  if (ranges.length === 1 && ranges[0][0] === 0 && ranges[0][1] === total) return ""
  return ranges.map(([s, e]) => `${s}-${e}`).join(", ")
}

class CutPanel {
  constructor(node) {
    this.node = node
    this.widgets = {}
    for (const name of [
      "file", "model", "language", "ranges", "text_edits", "burn_subtitles",
      "font", "subtitle_size", "subtitle_x", "subtitle_y", "subtitle_width",
    ]) {
      this.widgets[name] = node.widgets?.find((w) => w.name === name)
    }
    this.info = null
    this.frame = 0
    this.playing = false
    this.imageMode = false
    this.waveOn = false
    this.zoom = 1
    this.viewStart = 0
    this.soundOn = true
    this.volume = 1
    this.skipCuts = true // the preview plays the result: cut parts are jumped over
    this.wave = null
    this.ranges = [[0, 0]]
    this.rangesValid = true
    this.sel = 0 // index of the range the Start/End thumbnails and the nudge buttons act on
    this.undoStack = []
    this.transcript = null // { id, model, language, words }
    this.words = [] // [start, end, text, first frame, end frame, middle frame]
    this.wordEls = []
    this.edits = {} // word index -> corrected text
    this.selA = null // selection anchor (word index)
    this.selB = null
    this.nowWord = -1
    this.editing = null
    this.cues = []
    this.subKey = ""
    this.marginMode = "auto"
    this.margin = 0.1
    this.busy = false
    this.configuring = false
    this.loadedFile = null
    this.transcriptKey = ""
    this.raf = null
    this.saveTimer = null
    this.thumbTimer = null
    this.cueTimer = null
    this.stateRaf = null
    this.abort = null

    this.build()
    this.hookWidgets()
    this.refreshAll()
  }

  // ---- widgets --------------------------------------------------------------

  wv(name) {
    const w = this.widgets[name]
    const v = w ? Number(w.value) : 0
    return isFinite(v) ? v : 0
  }

  ws(name) {
    const w = this.widgets[name]
    return w && w.value != null ? String(w.value) : ""
  }

  setW(name, value) {
    const w = this.widgets[name]
    if (!w) return
    if (w.value === value) return
    w.value = value
    this.node.graph?.setDirtyCanvas(true, true)
  }

  get file() {
    return this.ws("file")
  }

  get frames() {
    return this.info?.frames ?? 0
  }

  get fps() {
    return this.info?.fps > 0 ? this.info.fps : 1
  }

  get burn() {
    return !!this.widgets.burn_subtitles?.value
  }

  hookWidgets() {
    const hook = (name, fn) => {
      const w = this.widgets[name]
      if (!w) return
      const orig = w.callback
      w.callback = (...args) => {
        const r = orig?.apply(w, args)
        fn()
        return r
      }
    }
    hook("file", () => this.onFileChanged(!this.configuring))
    for (const name of ["model", "language"]) hook(name, () => this.fetchTranscript())
    hook("ranges", () => {
      this.syncRanges()
      this.refreshCuesSoon()
    })
    hook("text_edits", () => {
      this.readEdits()
      this.renderWords()
      this.refreshCuesSoon()
    })
    hook("subtitle_width", () => this.refreshCuesSoon())
    for (const name of ["burn_subtitles", "font", "subtitle_size", "subtitle_x", "subtitle_y"]) {
      hook(name, () => this.refreshSubtitle())
    }
  }

  // ---- persistence ---------------------------------------------------------

  save() {
    clearTimeout(this.saveTimer)
    this.saveTimer = setTimeout(() => this.saveNow(), 150)
  }

  saveNow() {
    clearTimeout(this.saveTimer)
    this.node.properties ??= {}
    this.node.properties[PROP] = {
      frame: this.frame,
      waveOn: this.waveOn,
      soundOn: this.soundOn,
      volume: this.volume,
      skipCuts: this.skipCuts,
      marginMode: this.marginMode,
      margin: this.margin,
    }
  }

  restore() {
    const p = this.node.properties?.[PROP]
    if (!p || typeof p !== "object") return
    this.frame = Number(p.frame) || 0
    this.waveOn = !!p.waveOn
    this.soundOn = p.soundOn == null ? true : !!p.soundOn
    this.volume = p.volume == null ? 1 : clamp(Number(p.volume) || 0, 0, 1)
    this.skipCuts = p.skipCuts == null ? true : !!p.skipCuts
    this.marginMode = p.marginMode === "fixed" ? "fixed" : "auto"
    this.margin = clamp(Number(p.margin ?? 0.1) || 0, -1, 1)
    const ui = this.ui
    ui.video.muted = !this.soundOn
    ui.video.volume = this.volume
    ui.volume.value = String(Math.round(this.volume * 100))
    ui.marginMode.value = this.marginMode
    ui.margin.value = this.margin
  }

  // ---- DOM -----------------------------------------------------------------

  build() {
    ensureStyle()
    const ui = (this.ui = {})
    const root = (this.root = el("div", { class: "wc-root", tabindex: "0" }))
    root.addEventListener("keydown", (e) => this.onKey(e))
    root.addEventListener("pointerdown", (e) => {
      if (!(e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement)) root.focus({ preventScroll: true })
    })
    // Wheel events are claimed in the capture phase on the document: both node
    // UIs wrap a DOM widget in a container that captures `wheel` and forwards it
    // to the canvas as a zoom before the widget's own listeners ever run. The
    // document's capture listener fires first, so the track can scrub and the
    // transcript can scroll; everywhere else the graph still zooms.
    this.onWheelCapture = (e) => {
      if (ui.track.contains(e.target)) {
        if (!this.info || !e.deltaY) return
        e.preventDefault()
        e.stopPropagation()
        if (e.ctrlKey || e.metaKey) {
          const r = ui.track.getBoundingClientRect()
          const frac = clamp((e.clientX - r.left) / r.width, 0, 1)
          this.zoomAt(e.deltaY < 0 ? ZOOM_STEP : 1 / ZOOM_STEP, this.viewStart + frac * this.viewSpan, frac)
          return
        }
        if (this.playing) this.pause()
        this.seek(this.frame + Math.sign(e.deltaY) * (e.shiftKey ? 10 : 1))
      } else if (ui.scroll.contains(e.target)) {
        if (!this.info || this.zoom <= 1 || !e.deltaY) return
        e.preventDefault()
        e.stopPropagation()
        this.setView(this.zoom, this.viewStart + Math.sign(e.deltaY) * this.viewSpan * 0.1)
      } else if (ui.words.contains(e.target) && ui.words.scrollHeight > ui.words.clientHeight) {
        e.stopPropagation()
      }
    }
    document.addEventListener("wheel", this.onWheelCapture, { capture: true, passive: false })

    // Toolbar
    ui.fileInput = el("input", {
      type: "file",
      accept: "video/*,.mkv,.avi,.mov,.m4v,.webm,.mp4,.wmv,.flv,.mpg,.mpeg,.ts,.m2ts",
      style: { display: "none" },
      onchange: (e) => {
        const f = e.target.files?.[0]
        if (f) this.upload(f)
        e.target.value = ""
      },
    })
    ui.upload = el("button", { text: "Upload", title: "Upload a video to the input directory", onclick: () => ui.fileInput.click() })
    ui.info = el("span", { class: "wc-grow wc-muted", style: { flex: "1 1 0" }, text: "No file" })
    ui.sound = el("button", { text: "🔊", onclick: () => this.toggleSound() })
    ui.volume = el("input", { type: "range", min: "0", max: "100", step: "1", value: "100" })
    ui.volume.addEventListener("input", () => {
      this.volume = clamp(Number(ui.volume.value) / 100, 0, 1)
      this.ui.video.volume = this.volume
      if (!this.soundOn && this.volume > 0) this.toggleSound()
      else this.refreshTransport()
      this.save()
    })
    ui.volume.addEventListener("keydown", (e) => e.stopPropagation())
    ui.volume.addEventListener("pointerdown", (e) => e.stopPropagation())
    ui.waveBtn = el("button", {
      text: "Wave",
      title: "Show the audio waveform on the timeline (scaled to the file's loudest peak)",
      onclick: () => this.toggleWave(),
    })
    root.appendChild(el("div", { class: "wc-row" }, [ui.upload, ui.fileInput, ui.info, ui.sound, ui.volume, ui.waveBtn]))

    // Preview
    ui.video = el("video", { preload: "metadata", playsinline: "" })
    ui.video.muted = !this.soundOn
    ui.video.loop = false
    ui.video.addEventListener("error", () => this.onVideoError())
    ui.video.addEventListener("loadedmetadata", () => this.placeSubtitle())
    ui.still = el("img", { class: "wc-still", style: { display: "none" }, draggable: "false" })
    ui.empty = el("div", { class: "wc-empty", text: "Choose or drop a video file" })
    ui.drop = el("div", { class: "wc-drop", text: "Drop to upload" })
    // The burned-in subtitle as the server renders it, laid over the picture
    // at the same place; dragging it writes subtitle_x / subtitle_y.
    ui.sub = el("img", { class: "wc-sub", draggable: "false", title: "Drag to place the subtitles" })
    ui.sub.addEventListener("load", () => this.placeSubtitle())
    this.bindSubtitle(ui.sub)
    ui.cutNote = el("div", { class: "wc-cutnote", text: "cut" })
    ui.loading = el("div", { class: "wc-loading wc-spinner" })
    ui.preview = el("div", { class: "wc-preview" }, [ui.video, ui.still, ui.empty, ui.sub, ui.cutNote, ui.drop, ui.loading])
    this.bindDrop(ui.preview)
    root.appendChild(ui.preview)
    this.resizeObserver = new ResizeObserver(() => {
      this.placeSubtitle()
      this.drawWave()
    })
    this.resizeObserver.observe(ui.preview)

    // Transport
    ui.play = el("button", { text: "▶", title: "Play / pause (Space)", onclick: () => this.togglePlay() })
    ui.frameInput = el("input", { type: "number", min: "0", step: "1", title: "Playhead frame" })
    ui.frameInput.addEventListener("change", () => this.seek(Number(ui.frameInput.value) || 0))
    ui.frameInput.addEventListener("keydown", (e) => e.stopPropagation())
    ui.time = el("span", { class: "wc-muted", text: "" })
    const step = (d, title) => el("button", { text: `${d > 0 ? "+" : ""}${d}f`, title, onclick: () => this.seek(this.frame + d) })
    const stepSec = (s) =>
      el("button", {
        text: `${s > 0 ? "+" : ""}${s}s`,
        title: `${s > 0 ? "Forward" : "Back"} ${Math.abs(s)} second${Math.abs(s) === 1 ? "" : "s"}`,
        onclick: () => this.seek(this.frame + Math.sign(s) * Math.max(1, Math.round(Math.abs(s) * this.fps))),
      })
    // A setting, not an action, so a checkbox: on, playback is the result.
    ui.skip = el("input", { type: "checkbox", id: `wc-skip-${this.node.id}` })
    ui.skip.checked = this.skipCuts
    ui.skip.addEventListener("change", () => {
      this.skipCuts = ui.skip.checked
      this.saveNow()
      this.refreshTransport()
    })
    ui.skipLabel = el("label", { class: "wc-check", for: ui.skip.id }, [ui.skip, el("span", { text: "skip cuts when playing" })])
    ui.zoomOut = el("button", { text: "−", title: "Zoom the timeline out (Ctrl+wheel over the bar)", onclick: () => this.zoomStep(1 / ZOOM_STEP) })
    ui.zoomIn = el("button", { text: "+", title: "Zoom the timeline in around the playhead (Ctrl+wheel over the bar zooms around the pointer)", onclick: () => this.zoomStep(ZOOM_STEP) })
    ui.zoomAll = el("button", { text: "All", title: "Show the whole file", onclick: () => this.setView(1, 0) })
    ui.zoomRange = el("button", { text: "Range", title: "Zoom the timeline to the selected range", onclick: () => this.zoomToRange() })
    ui.zoomLabel = el("span", { class: "wc-muted", text: "×1", style: { minWidth: "26px", textAlign: "center" } })
    root.appendChild(
      el("div", { class: "wc-row" }, [
        el("button", { text: "|◀", title: "Go to the start of the selected range (Home)", onclick: () => this.seek(this.selRange[0]) }),
        stepSec(-5),
        stepSec(-1),
        step(-10, "Back 10 frames (Shift+←)"),
        step(-1, "Back one frame (←)"),
        ui.play,
        step(1, "Forward one frame (→)"),
        step(10, "Forward 10 frames (Shift+→)"),
        stepSec(1),
        stepSec(5),
        el("button", { text: "▶|", title: "Go to the last frame of the selected range (End)", onclick: () => this.seek(this.selRange[1] - 1) }),
      ])
    )
    root.appendChild(
      el("div", { class: "wc-row" }, [
        ui.frameInput,
        ui.time,
        ui.skipLabel,
        el("span", { class: "wc-grow" }),
        el("span", { class: "wc-muted", text: "Zoom" }),
        ui.zoomOut,
        ui.zoomLabel,
        ui.zoomIn,
        ui.zoomAll,
        ui.zoomRange,
      ])
    )

    // Timeline
    ui.ruler = el("div", { class: "wc-ruler" })
    ui.fills = el("div")
    ui.wsel = el("div", { class: "wc-wsel", style: { display: "none" } })
    ui.playhead = el("div", { class: "wc-playhead" })
    ui.wave = el("canvas", { class: "wc-wave" })
    ui.waveNote = el("span", { class: "wc-wavenote" })
    // Zooming widens the lane, not the track: everything on it is placed in
    // percent of the whole file, so only the lane's width and offset change.
    ui.lane = el("div", { class: "wc-lane" }, [ui.fills, ui.wsel, ui.playhead])
    ui.track = el("div", {
      class: "wc-track",
      title: "Blue bands are kept. Click or drag to scrub, drag a band's edge to move a cut; mouse wheel steps one frame (Shift: ten), Ctrl+wheel zooms",
    }, [ui.wave, ui.lane, ui.waveNote])
    this.bindTrack(ui.track)
    ui.thumbBar = el("div", { class: "wc-thumb-bar" })
    ui.scroll = el("div", { class: "wc-scroll", title: "The part of the file the zoomed bar shows; drag or use the wheel to move it" }, [ui.thumbBar])
    this.bindScroll(ui.scroll)
    this.resizeObserver.observe(ui.track)
    ui.rangeLabel = el("div", { class: "wc-row wc-muted", style: { minHeight: "16px" } })
    root.appendChild(el("div", { class: "wc-timeline" }, [ui.ruler, ui.track, ui.scroll, ui.rangeLabel]))

    // Range tools
    ui.prevRange = el("button", { text: "◀", title: "Previous kept range", onclick: () => this.stepRange(-1) })
    ui.nextRange = el("button", { text: "▶", title: "Next kept range", onclick: () => this.stepRange(1) })
    ui.rangeName = el("span", { class: "wc-accent", text: "", style: { minWidth: "74px", textAlign: "center" } })
    ui.setStart = el("button", { text: "Set start", title: "Start the selected range at the playhead ([)", onclick: () => this.setEdge("start", this.frame) })
    ui.setEnd = el("button", { text: "Set end", title: "End the selected range at the playhead (]); the range stops before this frame", onclick: () => this.setEdge("end", this.frame) })
    ui.removeRange = el("button", { class: "wc-danger", text: "Remove range", title: "Cut the selected range out", onclick: () => this.removeRange() })
    ui.undo = el("button", { text: "Undo", title: "Undo the last change to the ranges (Ctrl+Z)", onclick: () => this.undo() })
    ui.reset = el("button", { text: "Keep all", title: "Drop every cut and keep the whole file", onclick: () => this.resetRanges() })
    root.appendChild(
      el("div", { class: "wc-row" }, [
        ui.prevRange, ui.rangeName, ui.nextRange, ui.setStart, ui.setEnd, ui.removeRange,
        el("span", { class: "wc-grow" }), ui.undo, ui.reset,
      ])
    )

    // Thumbnails of the selected range's two cut points, with frame nudges
    ui.thumbStart = this.buildThumb("start")
    ui.thumbEnd = this.buildThumb("end")
    root.appendChild(el("div", { class: "wc-thumbs" }, [ui.thumbStart.box, ui.thumbEnd.box]))

    // Transcript
    ui.transcribe = el("button", { text: "Transcribe", onclick: () => this.transcribe() })
    ui.status = el("span", { class: "wc-grow wc-muted wc-status", text: "" })
    ui.marginMode = el("select", {
      title:
        "How a cut is placed around the selected words.\nauto: at the quietest point between the kept word and its neighbour, at most the margin away — cuts land in pauses and dips instead of inside a sound.\nfixed: exactly the margin beyond the kept word (never further than the neighbouring word).",
    }, [el("option", { value: "auto", text: "auto (quietest point)" }), el("option", { value: "fixed", text: "fixed" })])
    ui.marginMode.addEventListener("change", () => {
      this.marginMode = ui.marginMode.value
      this.saveNow()
    })
    ui.margin = el("input", {
      type: "number", min: "-1", max: "1", step: "0.05", value: "0.1", class: "wc-small",
      title: "Margin in seconds kept around the words that stay (auto: the furthest a cut may move from the word). 0.1–0.2 keeps word endings from being clipped; a negative value trims into the kept word (fixed mode).",
    })
    ui.margin.addEventListener("keydown", (e) => e.stopPropagation())
    ui.margin.addEventListener("change", () => {
      this.margin = clamp(Number(ui.margin.value) || 0, -1, 1)
      ui.margin.value = this.margin
      this.saveNow()
    })
    root.appendChild(
      el("div", { class: "wc-row" }, [
        ui.transcribe, ui.status,
        el("span", { class: "wc-muted", text: "margin" }), ui.marginMode, ui.margin, el("span", { class: "wc-muted", text: "s" }),
      ])
    )
    ui.progress = el("div", { class: "wc-progress" }, [el("div")])
    root.appendChild(ui.progress)
    ui.keepOnly = el("button", { text: "Keep only", title: "Keep just the selected words and cut everything else", onclick: () => this.applyWords("keep") })
    ui.remove = el("button", { class: "wc-danger", text: "Delete", title: "Cut the selected words out (Delete)", onclick: () => this.applyWords("delete") })
    ui.restoreSel = el("button", { text: "Restore", title: "Bring the selected words back", onclick: () => this.applyWords("restore") })
    ui.selInfo = el("span", { class: "wc-grow wc-muted", text: "" })
    root.appendChild(el("div", { class: "wc-row" }, [ui.keepOnly, ui.remove, ui.restoreSel, ui.selInfo]))
    ui.words = el("div", { class: "wc-words" })
    this.bindWords(ui.words)
    root.appendChild(ui.words)

  }

  buildThumb(edge) {
    const img = el("img", { draggable: "false" })
    const cap = el("div", { class: "wc-cap", text: edge === "start" ? "Start" : "End" })
    const nudge = (d) =>
      el("button", {
        text: d < 0 ? "−1f" : "+1f",
        title: `Move this cut ${d < 0 ? "one frame earlier" : "one frame later"}`,
        onclick: () => this.nudge(edge, d),
      })
    const minus = nudge(-1)
    const plus = nudge(1)
    const box = el("div", { class: "wc-thumb" }, [el("div", { class: "wc-img" }, [img]), el("div", { class: "wc-caprow" }, [minus, cap, plus])])
    return { box, img, cap, minus, plus }
  }

  bindDrop(target) {
    let depth = 0
    const isVideo = (f) => f && (f.type.startsWith("video/") || /\.(mp4|webm|mkv|avi|mov|m4v|wmv|flv|mpg|mpeg|ts|m2ts)$/i.test(f.name))
    target.addEventListener("dragenter", (e) => {
      if (!e.dataTransfer?.types?.includes("Files")) return
      e.preventDefault()
      e.stopPropagation()
      if (++depth === 1) this.ui.drop.style.display = "flex"
    })
    target.addEventListener("dragover", (e) => {
      if (!e.dataTransfer?.types?.includes("Files")) return
      e.preventDefault()
      e.stopPropagation()
    })
    target.addEventListener("dragleave", (e) => {
      e.stopPropagation()
      if (--depth <= 0) {
        depth = 0
        this.ui.drop.style.display = "none"
      }
    })
    target.addEventListener("drop", (e) => {
      depth = 0
      this.ui.drop.style.display = "none"
      const f = e.dataTransfer?.files?.[0]
      if (!isVideo(f)) return
      e.preventDefault()
      e.stopPropagation()
      this.upload(f)
    })
  }

  // ---- file ----------------------------------------------------------------

  async upload(file) {
    const ui = this.ui
    ui.upload.disabled = true
    ui.upload.textContent = "Uploading…"
    try {
      const body = new FormData()
      body.append("image", file)
      let resp
      try {
        resp = await api.fetchApi("/upload/image", { method: "POST", body })
      } catch (err) {
        if (file.size > DEFAULT_UPLOAD_LIMIT_MB * MB) err.advice = uploadLimitAdvice(file, 0, false)
        throw err
      }
      if (resp.status === 413) {
        const text = await resp.text().catch(() => "")
        const limit = Number(/Maximum request body size (\d+)/.exec(text)?.[1]) || 0
        const err = new Error("413 Request Entity Too Large")
        err.advice = uploadLimitAdvice(file, limit, true)
        throw err
      }
      if (resp.status !== 200) throw new Error(`${resp.status} ${resp.statusText}`)
      const data = await resp.json()
      const name = data.subfolder ? `${data.subfolder}/${data.name}` : data.name
      const w = this.widgets.file
      if (w) {
        const values = w.options?.values
        if (Array.isArray(values) && !values.includes(name)) values.push(name)
        w.value = name
        w.callback?.(name)
        this.node.graph?.setDirtyCanvas(true, true)
      }
    } catch (err) {
      console.error("[WhispCut] upload failed", err)
      if (err.advice) this.setStatus(err.advice, true, true)
      else this.setStatus(`Upload failed: ${err.message || err}`, true)
    } finally {
      ui.upload.disabled = false
      ui.upload.textContent = "Upload"
    }
  }

  onFileChanged(reset) {
    const name = this.file
    if (reset) {
      this.pause()
      this.setW("ranges", "")
      this.setW("text_edits", "")
      this.frame = 0
      this.undoStack = []
      this.saveNow()
    }
    if (name === this.loadedFile && this.info) {
      this.syncRanges()
      this.refreshAll()
      return
    }
    this.loadedFile = name
    this.info = null
    this.wave = null
    this.zoom = 1
    this.viewStart = 0
    this.imageMode = false
    this.sel = 0
    this.setTranscript(null)
    if (this.busy) this.setBusy(false)
    this.abort?.abort()
    this.abort = null
    const ui = this.ui
    ui.still.style.display = "none"
    ui.video.style.display = ""
    ui.video.removeAttribute("src")
    ui.video.load()
    this.setLoading("")
    if (!name) {
      ui.empty.style.display = "flex"
      ui.info.textContent = "No file"
      this.syncRanges()
      this.refreshAll()
      return
    }
    ui.empty.style.display = "none"
    ui.video.src = this.viewURL(name)
    ui.info.textContent = `${name} — indexing…`
    ui.info.classList.add("wc-spinner")
    this.setLoading(`Reading ${splitName(name)[1]}… indexing frames`)
    this.fetchInfo(name)
  }

  setLoading(text) {
    this.ui.loading.textContent = text
    this.ui.loading.style.display = text ? "block" : "none"
  }

  async fetchInfo(name) {
    const ctrl = (this.abort = new AbortController())
    try {
      const resp = await api.fetchApi(`${ROUTE}/info?file=${encodeURIComponent(name)}`, { signal: ctrl.signal })
      const data = await resp.json()
      if (ctrl.signal.aborted || name !== this.loadedFile) return
      this.ui.info.classList.remove("wc-spinner")
      this.setLoading("")
      if (!resp.ok) throw new Error(data.error || resp.statusText)
      this.info = data
      this.frame = clamp(this.frame, 0, data.frames - 1)
      const [, base] = splitName(name)
      const seconds = data.frames / (data.fps || 1)
      this.ui.info.textContent = `${base} — ${data.width}×${data.height}, ${data.frames} frames, ${+data.fps.toFixed(3)} fps, ${seconds.toFixed(2)} s${data.audio ? "" : ", no audio"}`
      this.ui.info.title = name
      this.syncRanges()
      this.refreshAll()
      this.seek(this.frame, true)
      this.fetchTranscript()
    } catch (err) {
      if (ctrl.signal.aborted) return
      console.error("[WhispCut] info failed", err)
      this.ui.info.classList.remove("wc-spinner")
      this.setLoading("")
      this.ui.info.textContent = `${name} — ${err.message || err}`
      this.ui.info.classList.add("wc-error")
      setTimeout(() => this.ui.info.classList.remove("wc-error"), 4000)
    }
  }

  onVideoError() {
    // The browser cannot play this container; fall back to server-rendered frames.
    if (!this.file) return
    this.imageMode = true
    this.pause()
    this.ui.video.style.display = "none"
    this.ui.still.style.display = ""
    this.seek(this.frame, true)
    this.refreshTransport()
  }

  viewURL(name) {
    const [subfolder, base] = splitName(name)
    return api.apiURL(`/view?filename=${encodeURIComponent(base)}&type=input&subfolder=${encodeURIComponent(subfolder)}`)
  }

  frameURL(frame, size) {
    const v = this.info?.key ? `&v=${encodeURIComponent(this.info.key)}` : ""
    return api.apiURL(`${ROUTE}/frame?file=${encodeURIComponent(this.file)}&frame=${frame}&size=${size}${v}`)
  }

  async postJSON(route, body) {
    const resp = await api.fetchApi(`${ROUTE}/${route}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    })
    const data = await resp.json().catch(() => ({}))
    if (!resp.ok) throw new Error(data.error || resp.statusText)
    return data
  }

  // ---- waveform ------------------------------------------------------------

  toggleWave() {
    this.waveOn = !this.waveOn
    this.saveNow()
    this.refreshWave()
    const node = this.node
    const [, h] = node.computeSize()
    if (this.waveOn && node.size[1] < h) node.setSize([node.size[0], h])
    node.graph?.setDirtyCanvas(true, true)
  }

  refreshWave() {
    const ui = this.ui
    ui.waveBtn.classList.toggle("wc-on", this.waveOn)
    ui.track.classList.toggle("wc-waveon", this.waveOn)
    let note = ""
    let loading = false
    if (this.waveOn && this.info) {
      const key = `${this.loadedFile}|${this.info.key}`
      if (this.wave?.key !== key) this.fetchWave(key)
      const w = this.wave
      loading = !w.data && !w.error
      if (w.error) note = `waveform: ${w.error}`
      else if (loading) note = "reading audio…"
      else if (!w.data.audio) note = "no audio track"
    }
    ui.waveNote.textContent = note
    ui.waveNote.classList.toggle("wc-spinner", loading)
    this.drawWave()
  }

  async fetchWave(key) {
    const name = this.loadedFile
    const wave = (this.wave = { key, data: null, error: null })
    try {
      const resp = await api.fetchApi(
        `${ROUTE}/waveform?file=${encodeURIComponent(name)}&bins=${WAVE_BINS}&v=${encodeURIComponent(this.info.key)}`
      )
      const data = await resp.json()
      if (!resp.ok) throw new Error(data.error || resp.statusText)
      wave.data = data
    } catch (err) {
      console.error("[WhispCut] waveform failed", err)
      wave.error = err.message || String(err)
    }
    if (this.wave === wave) this.refreshWave()
  }

  drawWave() {
    const ui = this.ui
    const canvas = ui.wave
    const cw = ui.track.clientWidth
    const ch = ui.track.clientHeight
    if (!this.waveOn || !cw || !ch) return
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const W = Math.round(cw * dpr)
    const H = Math.round(ch * dpr)
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W
      canvas.height = H
    }
    const g = canvas.getContext("2d")
    g.clearRect(0, 0, W, H)
    const d = this.wave?.data
    if (!d?.audio) return
    const n = d.bins
    let peak = 8
    for (let i = 0; i < n; i++) peak = Math.max(peak, -d.low[i], d.high[i])
    const mid = H / 2
    const amp = (mid - 1) / peak
    g.fillStyle = WAVE_COLOR
    const first = (this.viewStart / this.denom) * n
    const per = n / (W * this.zoom)
    for (let x = 0; x < W; x++) {
      const a = clamp(Math.floor(first + x * per), 0, n - 1)
      const b = Math.min(n, Math.max(a + 1, Math.floor(first + (x + 1) * per)))
      let lo = 0
      let hi = 0
      for (let i = a; i < b; i++) {
        if (d.low[i] < lo) lo = d.low[i]
        if (d.high[i] > hi) hi = d.high[i]
      }
      g.fillRect(x, mid - hi * amp, 1, Math.max(1, (hi - lo) * amp))
    }
  }

  // ---- playhead ------------------------------------------------------------

  seek(frame, force = false) {
    if (!this.info) return
    frame = clamp(Math.round(frame), 0, this.frames - 1)
    const changed = frame !== this.frame
    this.frame = frame
    if (this.imageMode) {
      if (changed || force) this.ui.still.src = this.frameURL(frame, PREVIEW_SIZE)
    } else if (changed || force) {
      // Mid-frame time: browsers show the frame whose interval contains currentTime.
      this.ui.video.currentTime = (frame + 0.5) / this.fps
    }
    if (!this.playing) this.selectRangeAt(frame)
    this.refreshPlayhead()
    this.save()
  }

  toggleSound() {
    this.soundOn = !this.soundOn
    this.ui.video.muted = !this.soundOn
    this.saveNow()
    this.refreshTransport()
  }

  togglePlay() {
    if (this.playing) this.pause()
    else this.play()
  }

  // Index of the kept range holding `frame`, or -1 when the frame is cut.
  rangeAt(frame) {
    const r = this.ranges
    for (let i = 0; i < r.length; i++) {
      if (frame < r[i][0]) return -1
      if (frame < r[i][1]) return i
    }
    return -1
  }

  // The first kept frame at or after `frame`, wrapping to the first range.
  nextKept(frame) {
    for (const [s, e] of this.ranges) {
      if (frame < s) return s
      if (frame < e) return frame
    }
    return this.ranges[0]?.[0] ?? 0
  }

  play() {
    if (!this.info || this.imageMode) return
    const v = this.ui.video
    if (this.skipCuts && this.rangeAt(this.frame) < 0) this.seek(this.nextKept(this.frame))
    this.playing = true
    v.play().catch(() => {
      this.playing = false
      this.refreshTransport()
    })
    const jump = (frame) => {
      v.currentTime = (frame + 0.5) / this.fps
      if (v.ended || v.paused) v.play().catch(() => {})
      this.frame = frame
    }
    const tick = () => {
      if (!this.playing) return
      const fps = this.fps
      const f = Math.floor(v.currentTime * fps)
      if (this.skipCuts) {
        // With the cuts skipped the preview is the result: at the end of a
        // kept range it jumps to the next one, and after the last to the first.
        const i = v.ended ? -1 : this.rangeAt(f)
        if (i < 0) jump(this.nextKept(f >= this.frames ? this.frames : f))
        else if (v.currentTime >= this.ranges[i][1] / fps - SKIP_LOOKAHEAD) jump(this.nextKept(this.ranges[i][1]))
        else this.frame = f
      } else if (v.ended || f >= this.frames) {
        jump(0)
      } else {
        this.frame = f
      }
      this.refreshPlayhead()
      this.raf = requestAnimationFrame(tick)
    }
    this.raf = requestAnimationFrame(tick)
    this.refreshTransport()
  }

  pause() {
    if (this.raf) cancelAnimationFrame(this.raf)
    this.raf = null
    if (!this.playing) return
    this.playing = false
    this.ui.video.pause()
    this.seek(this.frame, true)
    this.refreshTransport()
    this.save()
  }

  onKey(e) {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return
    const big = e.shiftKey ? 10 : 1
    let handled = {
      ArrowLeft: () => this.seek(this.frame - big),
      ArrowRight: () => this.seek(this.frame + big),
      Home: () => this.seek(this.selRange[0]),
      End: () => this.seek(this.selRange[1] - 1),
      " ": () => this.togglePlay(),
      "[": () => this.setEdge("start", this.frame),
      "]": () => this.setEdge("end", this.frame),
      Delete: () => this.applyWords("delete"),
      Escape: () => this.setSelection(null, null),
    }[e.key]
    if (!handled && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") handled = () => this.undo()
    if (!handled) return
    e.preventDefault()
    e.stopPropagation()
    if (this.playing && e.key !== " ") this.pause()
    handled()
  }

  // ---- ranges --------------------------------------------------------------

  get selRange() {
    return this.ranges[clamp(this.sel, 0, this.ranges.length - 1)] ?? [0, this.frames]
  }

  // Reads the `ranges` widget into `this.ranges`; unreadable text keeps the
  // whole file here and is flagged, and the node refuses to run on it.
  syncRanges() {
    const total = this.frames
    const parsed = parseRanges(this.ws("ranges"), total)
    this.rangesValid = parsed != null
    this.ranges = parsed ?? [[0, total]]
    this.sel = clamp(this.sel, 0, this.ranges.length - 1)
    this.refreshRanges()
  }

  // Makes `list` the kept ranges: normalizes it, writes the widget, redraws.
  writeRanges(list, undoable = true) {
    if (!this.info) return
    const total = this.frames
    const next = normalizeRanges(list, total)
    if (!next.length) {
      this.setStatus("That would cut the whole file; nothing was changed.", true)
      return false
    }
    const text = formatRanges(next, total)
    if (undoable && text !== this.ws("ranges")) this.pushUndo()
    this.ranges = next
    this.rangesValid = true
    this.sel = clamp(this.sel, 0, next.length - 1)
    this.setW("ranges", text)
    this.refreshRanges()
    this.refreshCuesSoon()
    return true
  }

  pushUndo() {
    this.undoStack.push(this.ws("ranges"))
    if (this.undoStack.length > UNDO_LIMIT) this.undoStack.shift()
  }

  undo() {
    if (!this.undoStack.length) return
    this.setW("ranges", this.undoStack.pop())
    this.syncRanges()
    this.selectRangeAt(this.frame)
    this.refreshCuesSoon()
  }

  resetRanges() {
    if (!this.info) return
    this.sel = 0
    this.writeRanges([[0, this.frames]])
  }

  selectRangeAt(frame) {
    const i = this.rangeAt(frame)
    if (i >= 0 && i !== this.sel) {
      this.sel = i
      this.refreshRanges()
    }
  }

  stepRange(d) {
    if (!this.info) return
    this.sel = clamp(this.sel + d, 0, this.ranges.length - 1)
    if (this.playing) this.pause()
    this.refreshRanges()
    this.seek(this.selRange[0])
  }

  // The frames an edge of range `i` may move between without crossing its
  // other edge or the neighbouring range.
  edgeLimits(i, edge) {
    const r = this.ranges
    if (edge === "start") return [i > 0 ? r[i - 1][1] : 0, r[i][1] - 1]
    return [r[i][0] + 1, i < r.length - 1 ? r[i + 1][0] : this.frames]
  }

  setEdge(edge, frame) {
    if (!this.info) return
    const i = clamp(this.sel, 0, this.ranges.length - 1)
    const [lo, hi] = this.edgeLimits(i, edge)
    // `end` is excluded, so ending "at the playhead" keeps the frame before it.
    if (frame < lo || frame > hi) {
      this.setStatus(
        `The ${edge} of range ${i + 1} can be set between #${lo} and #${hi}; the playhead is at #${frame}.`,
        true
      )
      return
    }
    const list = this.ranges.map((r) => [...r])
    list[i][edge === "start" ? 0 : 1] = frame
    this.writeRanges(list)
    this.selectRangeAt(edge === "start" ? frame : frame - 1)
  }

  nudge(edge, d) {
    if (!this.info) return
    const i = clamp(this.sel, 0, this.ranges.length - 1)
    const [lo, hi] = this.edgeLimits(i, edge)
    const k = edge === "start" ? 0 : 1
    const frame = clamp(this.ranges[i][k] + d, lo, hi)
    if (frame === this.ranges[i][k]) return
    const anchor = this.ranges[i][1 - k] // the edge that does not move identifies the range afterwards
    const list = this.ranges.map((r) => [...r])
    list[i][k] = frame
    if (this.playing) this.pause()
    this.writeRanges(list)
    const at = this.ranges.findIndex((r) => r[1 - k] === anchor)
    if (at >= 0) this.sel = at
    this.refreshRanges()
    this.seek(edge === "start" ? frame : frame - 1)
  }

  removeRange() {
    if (!this.info || this.ranges.length < 2) return
    const i = clamp(this.sel, 0, this.ranges.length - 1)
    this.writeRanges(this.ranges.filter((_, k) => k !== i))
  }

  bindTrack(track) {
    let drag = null // { edge, i } for a handle, "play" for the playhead
    const frameAt = (e) => {
      const r = track.getBoundingClientRect()
      const x = clamp(e.clientX - r.left, 0, r.width)
      return Math.round(clamp(this.viewStart + (x / r.width) * this.viewSpan, 0, this.denom))
    }
    const px = (frame) => ((Math.min(frame, this.denom) - this.viewStart) / this.viewSpan) * track.getBoundingClientRect().width
    track.addEventListener("pointerdown", (e) => {
      if (!this.info || e.button !== 0) return
      e.preventDefault()
      e.stopPropagation()
      const x = e.clientX - track.getBoundingClientRect().left
      let best = null
      this.ranges.forEach(([s, en], i) => {
        for (const [edge, f] of [["start", s], ["end", en]]) {
          const d = Math.abs(x - px(f))
          if (d <= HANDLE_GRAB && (!best || d < best.d)) best = { edge, i, d }
        }
      })
      drag = best ?? "play"
      if (best) {
        this.pushUndo()
        this.sel = best.i
      }
      if (this.playing) this.pause()
      try {
        track.setPointerCapture(e.pointerId)
      } catch {}
      apply(e)
    })
    const apply = (e) => {
      const f = frameAt(e)
      if (drag === "play") {
        this.seek(f)
        return
      }
      const { edge, i } = drag
      const [lo, hi] = this.edgeLimits(i, edge)
      // The track's last pixel is the last frame; an end handle dragged there means "to the end".
      const frame = clamp(edge === "end" && f >= this.denom ? this.frames : f, lo, hi)
      this.ranges[i][edge === "start" ? 0 : 1] = frame
      this.setW("ranges", formatRanges(this.ranges, this.frames))
      this.refreshRanges()
      this.seek(edge === "start" ? frame : frame - 1)
    }
    track.addEventListener("pointermove", (e) => {
      if (drag) apply(e)
    })
    const up = (e) => {
      if (!drag) return
      if (drag !== "play") {
        // Ranges dragged up against each other become one.
        const anchor = this.ranges[drag.i][drag.edge === "start" ? 1 : 0]
        this.writeRanges(this.ranges, false)
        const at = this.ranges.findIndex((r) => r[0] === anchor || r[1] === anchor)
        if (at >= 0) this.sel = at
        this.refreshRanges()
      }
      drag = null
      try {
        track.releasePointerCapture(e.pointerId)
      } catch {}
    }
    track.addEventListener("pointerup", up)
    track.addEventListener("pointercancel", up)
  }

  // ---- zoom ----------------------------------------------------------------

  get denom() {
    return Math.max(1, this.frames - 1)
  }

  get viewSpan() {
    return this.denom / this.zoom
  }

  setView(zoom, viewStart) {
    zoom = clamp(zoom, 1, Math.max(1, this.frames / MIN_VIEW_FRAMES))
    if (zoom < 1.01) zoom = 1
    this.zoom = zoom
    this.viewStart = clamp(viewStart, 0, this.denom - this.denom / zoom)
    this.refreshView()
  }

  zoomAt(factor, frame, frac) {
    const zoom = clamp(this.zoom * factor, 1, Math.max(1, this.frames / MIN_VIEW_FRAMES))
    this.setView(zoom, frame - (frac * this.denom) / zoom)
  }

  zoomStep(factor) {
    let frac = (this.frame - this.viewStart) / this.viewSpan
    if (!(frac >= 0 && frac <= 1)) frac = 0.5
    this.zoomAt(factor, this.frame, frac)
  }

  zoomToRange() {
    const [s, e] = this.selRange
    const count = Math.max(1, Math.min(e, this.denom) - s)
    const pad = count * 0.05
    this.setView(this.denom / (count + 2 * pad), s - pad)
  }

  revealPlayhead() {
    if (this.zoom <= 1) return
    const span = this.viewSpan
    const f = this.frame
    if (f >= this.viewStart - 1e-6 && f <= this.viewStart + span + 1e-6) return
    this.setView(this.zoom, this.playing || f < this.viewStart ? f : f - span)
  }

  refreshView() {
    const ui = this.ui
    const z = this.zoom
    const left = this.viewStart / this.denom
    ui.lane.style.width = `${z * 100}%`
    ui.lane.style.left = `${-left * z * 100}%`
    ui.thumbBar.style.left = `${left * 100}%`
    ui.thumbBar.style.width = `${100 / z}%`
    ui.scroll.classList.toggle("wc-zoomed", z > 1)
    ui.zoomLabel.textContent = `×${z < 10 ? +z.toFixed(1) : Math.round(z)}`
    const ok = !!this.info
    ui.zoomOut.disabled = ui.zoomAll.disabled = !ok || z <= 1
    ui.zoomIn.disabled = !ok || z >= this.frames / MIN_VIEW_FRAMES
    ui.zoomRange.disabled = !ok
    this.refreshRuler()
    this.drawWave()
  }

  refreshRuler() {
    const ui = this.ui
    const n = this.frames
    ui.ruler.replaceChildren()
    if (n <= 0) return
    const ticks = 5
    for (let i = 0; i <= ticks; i++) {
      const f = Math.round(clamp(this.viewStart + (this.viewSpan * i) / ticks, 0, n - 1))
      ui.ruler.appendChild(el("span", { style: { left: `${(i / ticks) * 100}%` }, text: String(f) }))
    }
  }

  bindScroll(bar) {
    let grab = null
    const frac = (e) => {
      const r = bar.getBoundingClientRect()
      return (e.clientX - r.left) / r.width
    }
    const move = (e) => this.setView(this.zoom, (frac(e) - grab) * this.denom)
    bar.addEventListener("pointerdown", (e) => {
      if (!this.info || e.button !== 0 || this.zoom <= 1) return
      e.preventDefault()
      e.stopPropagation()
      const f = frac(e)
      const left = this.viewStart / this.denom
      const width = 1 / this.zoom
      grab = f >= left && f <= left + width ? f - left : width / 2
      try {
        bar.setPointerCapture(e.pointerId)
      } catch {}
      move(e)
    })
    bar.addEventListener("pointermove", (e) => {
      if (grab != null) move(e)
    })
    const up = (e) => {
      if (grab == null) return
      grab = null
      try {
        bar.releasePointerCapture(e.pointerId)
      } catch {}
    }
    bar.addEventListener("pointerup", up)
    bar.addEventListener("pointercancel", up)
  }

  // ---- transcript ----------------------------------------------------------

  setStatus(text, error = false, wrap = false) {
    this.ui.status.textContent = text
    this.ui.status.classList.toggle("wc-error", error)
    this.ui.status.classList.toggle("wc-wrap", wrap)
  }

  setBusy(on, text = "") {
    this.busy = on
    const ui = this.ui
    this.root.classList.toggle("wc-busy", on)
    ui.status.classList.toggle("wc-spinner", on)
    ui.progress.classList.remove("wc-known")
    ui.progress.firstChild.style.width = "100%"
    if (on) this.setStatus(text)
    this.refreshTransport()
  }

  // Shows where a running transcription job is. A stage without a count (a
  // model loading, which on first use is a download of up to a few GB) shows
  // how long it has been going, so a long download does not look like a hang.
  showProgress(d) {
    const known = d.total > 0
    const ui = this.ui
    ui.progress.classList.toggle("wc-known", known)
    ui.progress.firstChild.style.width = known ? `${clamp((d.done / d.total) * 100, 0, 100)}%` : "100%"
    const waited = d.stage_elapsed >= 3 ? ` ${Math.round(d.stage_elapsed)} s` : ""
    const slow = !known && d.stage_elapsed >= 20 && /download/i.test(d.text) ? " — a first-time download can take several minutes" : ""
    this.setStatus(known ? `${d.text} ${Math.round(clamp((d.done / d.total) * 100, 0, 100))}%` : `${d.text}${waited}${slow}`, false, !!slow)
  }

  transcriptParams() {
    return { file: this.file, model: this.ws("model"), language: this.ws("language") || "auto" }
  }

  // Loads the cached transcript for the file / model / language on the node, if there is one.
  async fetchTranscript() {
    if (!this.info) return
    const p = this.transcriptParams()
    const key = `${p.file}|${p.model}|${p.language}|${this.info.key}`
    // Another model or language: stop following the job of the previous one
    // (it carries on at the server and is found again when switching back).
    if (this.busy && key !== this.transcriptKey) this.setBusy(false)
    this.transcriptKey = key
    try {
      const resp = await api.fetchApi(
        `${ROUTE}/transcript?file=${encodeURIComponent(p.file)}&model=${encodeURIComponent(p.model)}&language=${encodeURIComponent(p.language)}`
      )
      const data = await resp.json()
      if (key !== this.transcriptKey) return
      if (!resp.ok) throw new Error(data.error || resp.statusText)
      this.setTranscript(data.transcribed ? data : null)
      // A transcription started before the page was reloaded is picked up again.
      if (!data.transcribed && !this.busy && (await this.jobState(p))?.state === "running" && key === this.transcriptKey) {
        this.setBusy(true, "Transcribing…")
        this.watchJob(p, key)
      }
    } catch (err) {
      console.error("[WhispCut] transcript failed", err)
      if (key === this.transcriptKey) this.setStatus(`Transcript: ${err.message || err}`, true)
    }
  }

  async jobState(p) {
    const resp = await api.fetchApi(
      `${ROUTE}/job?file=${encodeURIComponent(p.file)}&model=${encodeURIComponent(p.model)}&language=${encodeURIComponent(p.language)}`
    )
    const data = await resp.json().catch(() => ({}))
    if (!resp.ok) throw new Error(data.error || resp.statusText)
    return data
  }

  // Follows a transcription job to its end. The work runs on the server
  // whatever happens to this page's requests, so a poll that fails is simply
  // tried again; only a long silence is reported, and even then the job can
  // be picked up later by pressing Transcribe.
  async watchJob(p, key) {
    let misses = 0
    while (this.busy && key === this.transcriptKey) {
      await new Promise((r) => setTimeout(r, JOB_POLL_MS))
      if (!this.busy || key !== this.transcriptKey) return
      let job
      try {
        job = await this.jobState(p)
        misses = 0
      } catch (err) {
        if (++misses < JOB_MAX_MISSES) {
          if (misses >= 3) this.setStatus("The server is not answering; still trying…")
          continue
        }
        this.setBusy(false)
        this.setStatus(
          "Lost contact with the ComfyUI server. If it is still running, the transcription continues there: press Transcribe again to pick it up — nothing is downloaded or transcribed twice.",
          true,
          true
        )
        return
      }
      if (key !== this.transcriptKey) return
      if (job.state === "running") {
        this.showProgress(job)
      } else if (job.state === "done") {
        this.setBusy(false)
        await this.fetchTranscript()
        return
      } else {
        this.setBusy(false)
        this.setStatus(
          job.state === "error"
            ? `Transcription failed: ${job.error} — if a download was interrupted, press Transcribe again; it resumes where it stopped.`
            : "The transcription is no longer running on the server (was ComfyUI restarted?). Press Transcribe to start it again.",
          true,
          true
        )
        return
      }
    }
  }

  async transcribe() {
    if (!this.info || this.busy) return
    const p = this.transcriptParams()
    const key = `${p.file}|${p.model}|${p.language}|${this.info.key}`
    this.transcriptKey = key
    const again = !!this.transcript
    this.setBusy(true, `Transcribing with ${p.model}…`)
    try {
      // Starts the job (or joins the one already running) and returns at once.
      this.showProgress(await this.postJSON("transcribe", { ...p, force: again }))
    } catch (err) {
      console.error("[WhispCut] transcribe failed", err)
      this.setBusy(false)
      this.setStatus(`Could not start the transcription: ${err.message || err}. Press Transcribe to try again.`, true, true)
      return
    }
    this.watchJob(p, key)
  }

  setTranscript(data) {
    this.transcript = data
    this.words = data?.words ?? []
    this.selA = this.selB = null
    this.nowWord = -1
    this.cues = []
    this.readEdits()
    this.renderWords()
    this.refreshSelection()
    this.refreshTransport()
    this.refreshCuesSoon()
    if (!this.busy) {
      if (!this.info) this.setStatus("")
      else if (!data) this.setStatus(`Not transcribed yet with ${this.ws("model")} / ${this.ws("language")}.`)
      else if (!this.words.length) this.setStatus("No speech was found in this file.")
      else this.setStatus(`${this.words.length} ${this.spaced ? "words" : "characters"}, ${data.language}, ${data.model}`)
    }
  }

  get spaced() {
    return !NO_SPACE_LANGUAGES.includes(this.transcript?.language)
  }

  // Text corrections live in the `text_edits` widget as {"id", "edits"}; they
  // only apply to the transcript they were typed against.
  readEdits() {
    this.edits = {}
    const text = this.ws("text_edits").trim()
    if (!text || !this.transcript) return
    try {
      const data = JSON.parse(text)
      if (data?.id === this.transcript.id && data.edits && typeof data.edits === "object") {
        for (const [k, v] of Object.entries(data.edits)) {
          const i = Number(k)
          if (Number.isInteger(i) && i >= 0 && i < this.words.length) this.edits[i] = String(v)
        }
      }
    } catch {}
  }

  writeEdits() {
    const has = Object.keys(this.edits).length > 0
    this.setW("text_edits", has ? JSON.stringify({ id: this.transcript.id, edits: this.edits }) : "")
  }

  wordText(i) {
    return i in this.edits ? this.edits[i] : this.words[i][2]
  }

  renderWords() {
    const box = this.ui.words
    box.replaceChildren()
    this.wordEls = []
    this.editing = null
    box.classList.toggle("wc-spaced", this.spaced)
    if (!this.words.length) {
      if (this.info && !this.transcript && this.info.audio) {
        // The first thing to do with a new file, so it is offered where the
        // words will appear, not only as the small button above.
        const button = el("button", {
          class: "wc-primary",
          text: this.busy ? "Transcribing…" : "Transcribe",
          onclick: () => this.transcribe(),
        })
        button.disabled = this.busy
        box.appendChild(
          el("div", { class: "wc-cta" }, [
            button,
            el("div", {
              class: "wc-note",
              text: this.busy
                ? "The words appear here when it is done."
                : `Start here: turns the speech into words (${this.ws("model")}, ${this.ws("language")}). The first run downloads the models. Then drag across the words and use Keep only / Delete.`,
            }),
          ])
        )
        return
      }
      const text = !this.info ? "" : this.transcript ? "No speech was found in this file." : "This file has no audio track to transcribe."
      box.appendChild(el("div", { class: "wc-note", text }))
      return
    }
    const frag = document.createDocumentFragment()
    this.words.forEach((w, i) => {
      if (i > 0) {
        const gap = w[0] - this.words[i - 1][1]
        if (gap >= PAUSE_MARK) frag.appendChild(el("span", { class: "wc-pause", text: `${gap.toFixed(1)}s`, title: `${gap.toFixed(2)} s without speech` }))
      }
      const text = this.wordText(i)
      const span = el("span", { class: "wc-w" + (i in this.edits ? " wc-edited" : ""), "data-i": String(i), text: text || "∅" })
      span.title = `${fmtTime(w[0])} – ${fmtTime(w[1])} (frames ${w[3]}–${w[4] - 1})\nDouble-click to correct the text`
      this.wordEls.push(span)
      frag.appendChild(span)
    })
    box.appendChild(frag)
    this.refreshWordStates()
    this.refreshSelection()
  }

  // Marks every word kept or cut by the frame at the middle of its sound.
  refreshWordStates() {
    const r = this.ranges
    let k = 0
    this.words.forEach((w, i) => {
      const m = w[5]
      // Words are in time order, so the range pointer only moves forward
      // (and is rewound for the rare word that is not).
      if (k > 0 && m < r[k - 1][1]) k = 0
      while (k < r.length && m >= r[k][1]) k++
      const kept = k < r.length && m >= r[k][0]
      this.wordEls[i]?.classList.toggle("wc-cut", !kept)
    })
  }

  refreshWordStatesSoon() {
    if (this.stateRaf) return
    this.stateRaf = requestAnimationFrame(() => {
      this.stateRaf = null
      this.refreshWordStates()
    })
  }

  get selection() {
    if (this.selA == null || this.selB == null) return null
    return [Math.min(this.selA, this.selB), Math.max(this.selA, this.selB)]
  }

  setSelection(a, b) {
    const old = this.selection
    this.selA = a
    this.selB = b
    const now = this.selection
    const lo = Math.min(old?.[0] ?? Infinity, now?.[0] ?? Infinity)
    const hi = Math.max(old?.[1] ?? -1, now?.[1] ?? -1)
    for (let i = lo; i <= hi && i < this.wordEls.length; i++) {
      this.wordEls[i].classList.toggle("wc-sel", !!now && i >= now[0] && i <= now[1])
    }
    this.refreshSelection()
  }

  refreshSelection() {
    const ui = this.ui
    const s = this.selection
    for (let i = 0; i < this.wordEls.length; i++) {
      const on = !!s && i >= s[0] && i <= s[1]
      if (this.wordEls[i].classList.contains("wc-sel") !== on) this.wordEls[i].classList.toggle("wc-sel", on)
    }
    const ok = !!s && !!this.info && !this.busy
    ui.keepOnly.disabled = ui.remove.disabled = ui.restoreSel.disabled = !ok
    if (!s) {
      ui.selInfo.textContent = this.words.length ? "Drag across words to select them (Shift+click extends); double-click a word to correct it." : ""
      ui.wsel.style.display = "none"
      return
    }
    const a = this.words[s[0]]
    const b = this.words[s[1]]
    const text = this.words.slice(s[0], s[1] + 1).map((_, k) => this.wordText(s[0] + k)).join(this.spaced ? " " : "")
    ui.selInfo.textContent = `${fmtTime(a[0])}–${fmtTime(b[1])} (${(b[1] - a[0]).toFixed(2)} s): ${text}`
    ui.selInfo.title = text
    // The selection's span on the timeline, as a strip along its top.
    const denom = this.denom
    Object.assign(ui.wsel.style, {
      display: "block",
      left: `${(clamp(a[3], 0, denom) / denom) * 100}%`,
      width: `${(clamp(b[4] - a[3], 0, denom) / denom) * 100}%`,
    })
  }

  bindWords(box) {
    let drag = false
    let moved = false
    let down = -1
    const indexAt = (e) => {
      const w = document.elementFromPoint(e.clientX, e.clientY)?.closest?.(".wc-w")
      return w && box.contains(w) ? Number(w.dataset.i) : -1
    }
    box.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || this.editing != null) return
      const i = indexAt(e)
      if (i < 0) return
      e.preventDefault()
      drag = true
      moved = false
      down = i
      if (e.shiftKey && this.selA != null) {
        moved = true
        this.setSelection(this.selA, i)
      } else {
        this.setSelection(i, i)
      }
      try {
        box.setPointerCapture(e.pointerId)
      } catch {}
    })
    box.addEventListener("pointermove", (e) => {
      if (!drag) return
      const i = indexAt(e)
      if (i >= 0 && i !== this.selB) {
        moved = true
        this.setSelection(this.selA, i)
      }
    })
    const up = (e) => {
      if (!drag) return
      drag = false
      try {
        box.releasePointerCapture(e.pointerId)
      } catch {}
      // A plain click also brings the playhead to the word.
      if (!moved && down >= 0 && this.words[down]) {
        if (this.playing) this.pause()
        this.seek(this.words[down][3])
      }
    }
    box.addEventListener("pointerup", up)
    box.addEventListener("pointercancel", up)
    box.addEventListener("dblclick", (e) => {
      const i = indexAt(e)
      if (i >= 0) this.editWord(i)
    })
  }

  editWord(i) {
    if (this.editing != null || !this.wordEls[i]) return
    const span = this.wordEls[i]
    const current = this.wordText(i)
    const input = el("input", { type: "text", class: "wc-edit" })
    input.value = current
    input.style.width = `${Math.max(3, current.length + 2)}em`
    span.replaceChildren(input)
    this.editing = i
    const done = (commit) => {
      if (this.editing !== i) return
      this.editing = null
      if (commit) {
        const text = input.value.trim()
        if (text === this.words[i][2]) delete this.edits[i]
        else this.edits[i] = text
        this.writeEdits()
        this.refreshCuesSoon()
      }
      span.textContent = this.wordText(i) || "∅"
      span.classList.toggle("wc-edited", i in this.edits)
      this.refreshSelection()
    }
    input.addEventListener("keydown", (e) => {
      e.stopPropagation()
      if (e.key === "Enter") done(true)
      else if (e.key === "Escape") done(false)
    })
    input.addEventListener("blur", () => done(true))
    input.addEventListener("pointerdown", (e) => e.stopPropagation())
    input.addEventListener("dblclick", (e) => e.stopPropagation())
    input.focus()
    input.select()
  }

  // Keep only / delete / restore the selected words: the server says where
  // the two cuts go (margin, or the quietest point), the ranges are rewritten.
  async applyWords(op) {
    const s = this.selection
    if (!s || !this.info || this.busy) return
    const [lo, hi] = s
    const w = this.words
    const n = w.length
    const total = this.frames
    // For words that stay, the cuts go just outside them; for words that go,
    // just outside their neighbours — so in both cases the margin is kept
    // around speech that stays, and what lies beyond it goes.
    const keeping = op !== "delete"
    const items = keeping
      ? [
          { side: "start", kept: w[lo][0], cut: lo > 0 ? w[lo - 1][1] : null },
          { side: "end", kept: w[hi][1], cut: hi < n - 1 ? w[hi + 1][0] : null },
        ]
      : [
          lo > 0 ? { side: "end", kept: w[lo - 1][1], cut: w[lo][0] } : null,
          hi < n - 1 ? { side: "start", kept: w[hi + 1][0], cut: w[hi][1] } : null,
        ]
    try {
      const asked = items.filter(Boolean)
      const got = asked.length
        ? (await this.postJSON("snap", { file: this.file, mode: this.marginMode, margin: this.margin, items: asked })).frames
        : []
      let a = items[0] ? got.shift() : 0
      let b = items[1] ? got.shift() : total
      if (b <= a) b = Math.min(total, a + 1)
      let list
      if (op === "keep") list = [[a, b]]
      else if (op === "restore") list = [...this.ranges.map((r) => [...r]), [a, b]]
      else {
        list = []
        for (const [rs, re] of this.ranges) {
          if (rs < a) list.push([rs, Math.min(re, a)])
          if (re > b) list.push([Math.max(rs, b), re])
        }
      }
      if (this.playing) this.pause()
      if (this.writeRanges(list)) {
        const verb = { keep: "Kept only", delete: "Cut", restore: "Restored" }[op]
        this.setStatus(`${verb} frames ${a}–${b - 1} (${fmtTime((b - a) / this.fps)}).`)
        this.selectRangeAt(keeping ? a : this.nextKept(b))
      }
    } catch (err) {
      console.error("[WhispCut] snap failed", err)
      this.setStatus(`Could not place the cut: ${err.message || err}`, true)
    }
  }

  // ---- subtitles -----------------------------------------------------------

  refreshCuesSoon() {
    clearTimeout(this.cueTimer)
    this.cueTimer = setTimeout(() => this.refreshCues(), 250)
  }

  // The subtitle lines for the current cut and corrections, as the node will
  // write them; only fetched while they are shown.
  async refreshCues() {
    clearTimeout(this.cueTimer)
    if (!this.info || !this.transcript || !this.burn || !this.rangesValid) {
      this.cues = []
      this.refreshSubtitle(false)
      return
    }
    const token = (this.cueToken = {})
    try {
      const data = await this.postJSON("cues", {
        ...this.transcriptParams(),
        ranges: this.ws("ranges"),
        text_edits: this.ws("text_edits"),
        width: this.wv("subtitle_width"),
      })
      if (token !== this.cueToken) return
      this.cues = data.cues ?? []
    } catch (err) {
      console.error("[WhispCut] cues failed", err)
      if (token !== this.cueToken) return
      this.cues = []
    }
    this.refreshSubtitle(false)
  }

  // Shows the subtitle that is on screen at the playhead, rendered by the server.
  refreshSubtitle(refetch = true) {
    const ui = this.ui
    if (refetch && this.burn && this.transcript && !this.cues.length) {
      this.refreshCuesSoon()
    }
    let cue = null
    if (this.burn && this.info && this.rangeAt(this.frame) >= 0) {
      const f = this.frame
      for (const c of this.cues) {
        const a = this.words[c.first]
        const b = this.words[c.last]
        if (a && b && f >= a[3] && f < b[4]) {
          cue = c
          break
        }
      }
    }
    if (!cue) {
      ui.sub.style.display = "none"
      this.subKey = ""
      return
    }
    const font = this.ws("font") || "auto"
    const size = this.wv("subtitle_size") || 5
    const key = `${cue.text}|${font}|${size}|${this.info.width}x${this.info.height}`
    if (key !== this.subKey) {
      this.subKey = key
      ui.sub.src = api.apiURL(
        `${ROUTE}/subtitle?text=${encodeURIComponent(cue.text)}&font=${encodeURIComponent(font)}&size=${size}&width=${this.info.width}&height=${this.info.height}`
      )
    }
    ui.sub.style.display = "block"
    this.placeSubtitle()
  }

  // Where the picture sits inside the preview box (object-fit: contain).
  mediaRect() {
    const box = this.ui.preview
    const W = this.info?.width || 0
    const H = this.info?.height || 0
    const cw = box.clientWidth
    const ch = box.clientHeight
    if (!W || !H || !cw || !ch) return null
    const scale = Math.min(cw / W, ch / H)
    return { left: (cw - W * scale) / 2, top: (ch - H * scale) / 2, scale, W, H }
  }

  // Mirrors subtitles.place(): centred on (x, y), pushed back inside the frame.
  placeSubtitle() {
    const img = this.ui.sub
    const m = this.mediaRect()
    if (!m || img.style.display === "none" || !img.naturalWidth) return
    const w = Math.min(img.naturalWidth, m.W)
    const h = Math.min(img.naturalHeight, m.H)
    const left = clamp(Math.round(this.wv("subtitle_x") * m.W - w / 2), 0, m.W - w)
    const top = clamp(Math.round(this.wv("subtitle_y") * m.H - h / 2), 0, m.H - h)
    Object.assign(img.style, {
      left: `${m.left + left * m.scale}px`,
      top: `${m.top + top * m.scale}px`,
      width: `${w * m.scale}px`,
      height: `${h * m.scale}px`,
    })
  }

  bindSubtitle(img) {
    let grab = null // pointer offset from the subtitle's centre, in source pixels
    const point = (e) => {
      const m = this.mediaRect()
      const r = this.ui.preview.getBoundingClientRect()
      return m ? { x: (e.clientX - r.left - m.left) / m.scale, y: (e.clientY - r.top - m.top) / m.scale, m } : null
    }
    img.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return
      const p = point(e)
      if (!p) return
      e.preventDefault()
      e.stopPropagation()
      if (this.playing) this.pause()
      grab = { dx: p.x - this.wv("subtitle_x") * p.m.W, dy: p.y - this.wv("subtitle_y") * p.m.H }
      try {
        img.setPointerCapture(e.pointerId)
      } catch {}
    })
    img.addEventListener("pointermove", (e) => {
      if (!grab) return
      const p = point(e)
      if (!p) return
      const round = (v) => Math.round(clamp(v, 0, 1) * 1000) / 1000
      this.setW("subtitle_x", round((p.x - grab.dx) / p.m.W))
      this.setW("subtitle_y", round((p.y - grab.dy) / p.m.H))
      this.placeSubtitle()
    })
    const up = (e) => {
      if (!grab) return
      grab = null
      try {
        img.releasePointerCapture(e.pointerId)
      } catch {}
    }
    img.addEventListener("pointerup", up)
    img.addEventListener("pointercancel", up)
  }

  // ---- refresh -------------------------------------------------------------

  refreshAll() {
    this.setView(this.zoom, this.viewStart)
    this.refreshRanges()
    this.refreshPlayhead()
    this.refreshTransport()
    this.refreshWave()
    this.refreshSelection()
  }

  refreshTransport() {
    const ui = this.ui
    const ok = !!this.info
    ui.play.textContent = this.playing ? "❚❚" : "▶"
    ui.play.disabled = !ok || this.imageMode
    ui.play.title = this.imageMode ? "This container cannot be played by the browser; step through frames instead" : "Play / pause (Space)"
    ui.sound.textContent = this.soundOn ? "🔊" : "🔇"
    ui.sound.classList.toggle("wc-on", this.soundOn)
    ui.sound.disabled = !ok || this.imageMode
    ui.sound.title = this.imageMode
      ? "This container cannot be played by the browser, so there is no sound to preview"
      : this.soundOn
        ? "Preview sound is on; click to mute"
        : "Preview is muted; click to hear the audio"
    ui.volume.disabled = !ok || this.imageMode
    ui.volume.title = `Preview volume ${Math.round(this.volume * 100)}% — the preview only; the audio the node outputs is unchanged`
    ui.skip.checked = this.skipCuts
    ui.skip.disabled = !ok
    ui.skipLabel.title = this.skipCuts
      ? "Playback jumps over the cut parts, so it plays as the result will. Untick to play the whole file."
      : "Playback runs through the whole file, cut parts included. Tick to preview the result."
    ui.transcribe.disabled = !ok || this.busy || !this.info?.audio
    ui.transcribe.textContent = this.busy ? "Transcribing…" : this.transcript ? "Transcribe again" : "Transcribe"
    ui.transcribe.classList.toggle("wc-primary", ok && !this.transcript && !this.busy)
    // The empty transcript box carries the same button; keep it in step.
    if (!this.words.length && this.wordsBusy !== this.busy) {
      this.wordsBusy = this.busy
      this.renderWords()
    }
    ui.transcribe.title = !ok
      ? ""
      : !this.info.audio
        ? "This file has no audio track"
        : "Turn the speech into words with timestamps, using the model and language set on the node. The first run downloads the models."
    this.refreshSelection()
  }

  refreshPlayhead() {
    const ui = this.ui
    this.revealPlayhead()
    const denom = this.denom
    ui.playhead.style.left = `${(clamp(this.frame, 0, denom) / denom) * 100}%`
    if (document.activeElement !== ui.frameInput) ui.frameInput.value = this.frame
    ui.frameInput.max = String(Math.max(0, this.frames - 1))
    ui.time.textContent = this.info ? fmtTime(this.frame / this.fps) : ""
    ui.cutNote.style.display = this.info && this.rangeAt(this.frame) < 0 ? "block" : "none"
    this.refreshNowWord()
    this.refreshSubtitle(false)
  }

  // Underlines the word being spoken at the playhead and keeps it in view while playing.
  refreshNowWord() {
    const w = this.words
    let now = -1
    if (w.length) {
      let lo = 0
      let hi = w.length - 1
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1
        if (w[mid][3] <= this.frame) lo = mid
        else hi = mid - 1
      }
      if (w[lo][3] <= this.frame && this.frame < w[lo][4]) now = lo
    }
    if (now === this.nowWord) return
    this.wordEls[this.nowWord]?.classList.remove("wc-now")
    this.nowWord = now
    const span = this.wordEls[now]
    if (!span) return
    span.classList.add("wc-now")
    if (this.playing) {
      const box = this.ui.words
      const top = span.offsetTop - box.offsetTop
      if (top < box.scrollTop || top + span.offsetHeight > box.scrollTop + box.clientHeight) {
        box.scrollTop = Math.max(0, top - box.clientHeight / 3)
      }
    }
  }

  refreshRanges() {
    const ui = this.ui
    const n = this.frames
    const denom = this.denom
    const pct = (f) => (clamp(f, 0, denom) / denom) * 100
    ui.fills.replaceChildren()
    ui.rangeLabel.replaceChildren()
    const ok = !!this.info
    for (const b of [ui.setStart, ui.setEnd, ui.prevRange, ui.nextRange, ui.reset]) b.disabled = !ok
    ui.undo.disabled = !ok || !this.undoStack.length
    ui.removeRange.disabled = !ok || this.ranges.length < 2
    if (!ok) {
      ui.rangeName.textContent = ""
      this.refreshThumbs()
      return
    }
    this.ranges.forEach(([s, e], i) => {
      ui.fills.appendChild(
        el("div", { class: "wc-fill" + (i === this.sel ? " wc-selrange" : ""), style: { left: `${pct(s)}%`, width: `${pct(e) - pct(s)}%` } })
      )
      ui.fills.appendChild(el("div", { class: "wc-rhandle", style: { left: `${pct(s)}%` } }))
      ui.fills.appendChild(el("div", { class: "wc-rhandle", style: { left: `${pct(e)}%` } }))
    })
    const count = this.ranges.reduce((sum, [s, e]) => sum + (e - s), 0)
    const whole = this.ranges.length === 1 && count === n
    ui.rangeName.textContent = `range ${this.sel + 1} / ${this.ranges.length}`
    ui.prevRange.disabled = this.sel <= 0
    ui.nextRange.disabled = this.sel >= this.ranges.length - 1
    if (!this.rangesValid) {
      ui.rangeLabel.appendChild(el("span", { class: "wc-error", text: "The ranges widget is not a list like 0-120, 300-452; the node will refuse to run." }))
    } else {
      const text = whole
        ? `whole file kept: ${n} frames, ${fmtTime(n / this.fps)}`
        : `${this.ranges.length} range${this.ranges.length === 1 ? "" : "s"} kept: ${count} of ${n} frames, ${fmtTime(count / this.fps)} of ${fmtTime(n / this.fps)}`
      ui.rangeLabel.appendChild(el("span", { text }))
    }
    this.refreshWordStatesSoon()
    clearTimeout(this.thumbTimer)
    this.thumbTimer = setTimeout(() => this.refreshThumbs(), 120)
    ui.cutNote.style.display = this.rangeAt(this.frame) < 0 ? "block" : "none"
  }

  refreshThumbs() {
    const ui = this.ui
    const ok = !!this.info
    for (const t of [ui.thumbStart, ui.thumbEnd]) t.minus.disabled = t.plus.disabled = !ok
    if (!ok) {
      ui.thumbStart.img.removeAttribute("src")
      ui.thumbEnd.img.removeAttribute("src")
      ui.thumbStart.cap.textContent = "Start"
      ui.thumbEnd.cap.textContent = "End"
      return
    }
    const [s, e] = this.selRange
    ui.thumbStart.img.src = this.frameURL(s, THUMB_SIZE)
    ui.thumbStart.cap.textContent = `Start #${s}`
    ui.thumbStart.cap.title = "The first frame of the selected range."
    // The end is excluded: the last frame that is kept is the one before it.
    ui.thumbEnd.img.src = this.frameURL(e - 1, THUMB_SIZE)
    ui.thumbEnd.cap.textContent = e >= this.frames ? `Last #${e - 1} (end of file)` : `Last #${e - 1} (cut before #${e})`
    ui.thumbEnd.cap.title = "The last frame of the selected range; the range stops before the frame after it."
    const [slo, shi] = this.edgeLimits(this.sel, "start")
    const [elo, ehi] = this.edgeLimits(this.sel, "end")
    ui.thumbStart.minus.disabled = s <= slo
    ui.thumbStart.plus.disabled = s >= shi
    ui.thumbEnd.minus.disabled = e <= elo
    ui.thumbEnd.plus.disabled = e >= ehi
  }

  // ---- lifecycle -----------------------------------------------------------

  onConfigure() {
    // Widget values and properties have been restored; sync the panel to them.
    this.configuring = true
    try {
      this.restore()
      this.onFileChanged(false)
    } finally {
      this.configuring = false
    }
  }

  destroy() {
    this.pause()
    document.removeEventListener("wheel", this.onWheelCapture, { capture: true })
    this.busy = false // ends watchJob's loop
    this.abort?.abort()
    clearTimeout(this.saveTimer)
    clearTimeout(this.thumbTimer)
    clearTimeout(this.cueTimer)
    if (this.stateRaf) cancelAnimationFrame(this.stateRaf)
    this.resizeObserver?.disconnect()
    this.ui.video.removeAttribute("src")
    this.ui.video.load()
  }
}

app.registerExtension({
  name: "WhispCut.panel",
  nodeCreated(node) {
    if (node.comfyClass !== NODE_CLASS) return
    const panel = new CutPanel(node)
    node.whispCutPanel = panel

    const widget = node.addDOMWidget("cut_panel", "WHISPCUT_PANEL", panel.root, {
      hideOnZoom: false,
      getMinHeight: () => PANEL_MIN_HEIGHT + (panel.waveOn ? WAVE_TRACK_HEIGHT - TRACK_HEIGHT : 0),
      getValue: () => "",
      setValue: () => {},
      serialize: false, // keeps the panel out of the prompt…
    })
    widget.serialize = false // …and out of the workflow's widgets_values

    const onConfigure = node.onConfigure
    node.onConfigure = function (info) {
      const r = onConfigure?.apply(this, arguments)
      panel.onConfigure(info)
      return r
    }
    const onRemoved = node.onRemoved
    node.onRemoved = function () {
      panel.destroy()
      return onRemoved?.apply(this, arguments)
    }

    requestAnimationFrame(() => {
      const [w, h] = node.computeSize()
      node.setSize([Math.max(node.size[0], MIN_WIDTH, w), Math.max(node.size[1], h)])
      node.graph?.setDirtyCanvas(true, true)
    })
  },
})
