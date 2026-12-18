# ComfyUI-WhispCut

**English** | [日本語](#日本語)

One node, **WhispCut (Transcript Video Cutter)**: open a video, transcribe it, and cut it by selecting words.

- Transcribes with Whisper and word-level forced alignment (the WhisperX method), so every word — every character in Japanese and Chinese — has its own timestamp.
- Select words in the transcript and **keep only** them, **delete** them or **restore** them. The edit is a list of kept frame ranges.
- Cut points get a margin instead of sitting exactly on the timestamps, or snap to the quietest point nearby (`auto`). Every cut can then be moved frame by frame.
- Preview with sound; playback skips the cut parts, so it plays as the result will.
- Models are downloaded automatically for the chosen (or detected) language.
- Optionally burns the subtitles into the frames, with a font, a size and a position you drag on the preview; the text of any word can be corrected.
- Outputs `VIDEO`, `IMAGE`, `AUDIO` and the subtitles as SRT text (`STRING`).
- No subprocess calls anywhere in the package: decoding is PyAV, transcription runs in-process.

![screenshot](docs/screenshot1.webp)

![phrase deletion UI](docs/screenshot1_crop.webp)

## Install

Clone into `ComfyUI/custom_nodes/` and install the one requirement:

```
pip install -r requirements.txt   # faster-whisper
```

Everything else (PyTorch, transformers, PyAV, Pillow) is what ComfyUI already ships.

### Why not the `whisperx` package

`pip install whisperx` pins `torch~=2.8.0` (and torchaudio, torchvision, an old `huggingface-hub`) and would replace the PyTorch your ComfyUI runs on. This node therefore does not depend on it. It runs the same pipeline with what ComfyUI already has: voice activity detection → faster-whisper (the engine WhisperX uses) in 30-second spans → wav2vec2 forced alignment, ported from WhisperX's `alignment.py` (BSD-2-Clause, see `LICENSE-WhisperX`) with the same default alignment model per language. Two things differ on purpose, because the timestamps are used for cutting: punctuation is not aligned as if it were spoken, and a word's end is pulled back to where its sound stops instead of running through the following pause.

### GPU

The alignment model runs on PyTorch and uses the GPU as it is. Whisper runs on CTranslate2, which needs the CUDA 12 runtime libraries; if your PyTorch was built for another CUDA version they are missing, the console says so, and Whisper falls back to the CPU (correct, just slower). To get the GPU back:

```
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

The node finds these by itself; they do not touch PyTorch.

## Use

1. Pick or drop a video. Choose `model` and `language` (`auto` detects it; pick the language if the detection is wrong).
2. Press **Transcribe**. The first run downloads the Whisper model and the alignment model of the language into `models/whisperx/`. Transcripts are cached (`user/whispcut/`), so reopening a workflow shows the words at once.
3. Drag across words to select them (Shift+click extends, a click also moves the playhead), then **Keep only**, **Delete** (or the Delete key) or **Restore**. Cut words are struck through; `0.9s` marks are pauses.
4. Fine-tune. Blue bands on the timeline are kept; drag their edges, or use `−1f` / `+1f` under the Start / Last thumbnails of the selected range, `Set start` / `Set end` (`[` / `]`) at the playhead, `Remove range`, `Undo` (Ctrl+Z), `Keep all`.
5. Play (Space). With `Skip cuts` on, the preview jumps over what is cut.
6. Queue. `video` carries the audio; `images`, `audio` and `srt` are the same cut.

**Margin.** `fixed` keeps the given seconds beyond the kept words, never more than the gap to the neighbouring word. `auto` starts from the same place and moves to the quietest point within reach, so a cut lands in a pause or in the dip between two words rather than inside a sound. The margin is applied when a word operation is made; afterwards the ranges are plain frame numbers.

**Ranges.** The `ranges` widget is the edit: `start-end` pairs with the end excluded, e.g. `0-167, 240-630`; empty keeps the whole file. It can be typed or linked, so the node works from the API without the panel (it then transcribes on its own when no cached transcript exists).

**Subtitles.** `srt` holds the kept words on the cut result's timeline. A new line starts at a pause, after a sentence, and at `subtitle_width` half-width characters (a Japanese character counts as 2), preferably after a comma. Double-click a word to correct its text (an empty text hides it). With `burn_subtitles` on, the lines are drawn into the frames in `font` at `subtitle_size` percent of the frame height, centred on `subtitle_x` / `subtitle_y` — drag the subtitle on the preview. One style and position for all lines.

## Limits

- `IMAGE` is an uncompressed float batch: 1080p is about 25 MB per frame, so a minute at 30 fps is 45 GB. The node refuses up front when the kept ranges do not fit in free memory. Cut short clips, or scale the source down first.
- Languages with an alignment model: ja, en, zh, de, fr, es, it, ko, pt, ru, nl and about 25 more (WhisperX's list).
- A container the browser cannot play (AVI, some MKV) is previewed as still frames: stepping works, playback and sound do not. The node itself reads it normally.
- A variable-frame-rate file is written at its average rate.

---

## 日本語

ノードは **WhispCut (Transcript Video Cutter)** の1つです。動画を開いて文字起こしし、単語を選んでカット編集します。

- Whisper + 単語単位の強制アライメント（WhisperX 方式）で文字起こし。日本語・中国語は1文字単位でタイムスタンプが付きます。
- 字幕の単語を選択して **Keep only（そこだけ残す）**／**Delete（そこだけ削除）**／**Restore（復元）**。編集内容は「残すフレーム範囲のリスト」です。
- カット位置はタイムスタンプそのものではなく余裕（margin）を持たせるか、近くの最も静かな位置に自動スナップ（`auto`）。その後はフレーム単位で微調整できます。
- 音声付きプレビュー。再生はカット部分を飛ばすので、結果どおりに確認できます。
- 言語（選択または自動判定）に合わせてモデルを自動ダウンロード。
- おまけ：字幕の焼き込み。フォント・サイズ・位置（プレビュー上でドラッグ）を指定でき、単語のテキストも修正できます。
- 出力は `VIDEO`・`IMAGE`・`AUDIO`・SRT テキスト（`STRING`）。
- パッケージ内でサブプロセス実行は一切使っていません（デコードは PyAV、文字起こしはプロセス内）。

### インストール

`ComfyUI/custom_nodes/` に置いて `pip install -r requirements.txt`（faster-whisper のみ）。

**`whisperx` パッケージを依存に入れていない理由：** `pip install whisperx` は `torch~=2.8.0` などを固定しており、ComfyUI の PyTorch を入れ替えてしまいます。そのためこのノードは同じ処理（VAD → faster-whisper → wav2vec2 強制アライメント。アライメントは WhisperX の `alignment.py` を移植、言語ごとの既定モデルも同じ）を ComfyUI 既存のライブラリだけで実行します。カット用途のために、句読点を音としてアライメントしないことと、語尾を後続の無音まで伸ばさず音の終わりで切ることの2点だけ変えています。

**GPU：** アライメントは PyTorch の GPU をそのまま使います。Whisper 本体（CTranslate2）は CUDA 12 のランタイムが必要で、無い場合はコンソールにその旨を出して CPU で動きます（結果は同じで遅いだけ）。GPU で動かすには `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`（PyTorch には影響しません。ノードが自動で見つけます）。

### 使い方

1. 動画を選ぶ（ドロップ可）。`model` と `language` を選ぶ（`auto` は自動判定。誤判定するときは言語を指定）。
2. **Transcribe** を押す。初回は Whisper モデルと言語別アライメントモデルを `models/whisperx/` にダウンロードします。結果は `user/whispcut/` にキャッシュされます。
3. 単語をドラッグで範囲選択（Shift+クリックで延長、クリックで再生位置も移動）し、**Keep only**／**Delete**（Delete キー）／**Restore**。カットされた単語は取り消し線、`0.9s` は無音の長さです。
4. 微調整。タイムラインの青い帯が残す範囲です。端をドラッグするか、選択中の範囲の Start／Last サムネイル下の `−1f`／`+1f`、再生位置での `Set start`／`Set end`（`[`／`]`）、`Remove range`、`Undo`（Ctrl+Z）、`Keep all` を使います。
5. 再生（Space）。`Skip cuts` が有効ならカット部分を飛ばします。
6. 実行。`video` は音声付き、`images`・`audio`・`srt` も同じカット結果です。

**margin：** `fixed` は残す単語の外側に指定秒数の余裕を取ります（隣の単語までの隙間を超えません。負の値で内側に詰めます）。`auto` は同じ位置を起点に、届く範囲で最も静かな位置へ移動するので、カットが無音や単語間の谷に入ります。margin は単語操作のときに適用され、その後の `ranges` はただのフレーム番号です。

**ranges：** `開始-終了`（終了は含まない）をカンマ区切り。例 `0-167, 240-630`。空なら全体。手入力やリンクも可能なので、パネル無し（API）でも動きます。

**字幕：** `srt` はカット後のタイムライン上の時刻です。行は無音・文末・`subtitle_width`（半角換算。日本語1文字＝2）で区切り、できるだけ読点の後で折ります。単語をダブルクリックでテキスト修正（空にすると非表示）。`burn_subtitles` を有効にすると `font`・`subtitle_size`（フレーム高さに対する%）・`subtitle_x`／`subtitle_y` で全行同じ書式・位置で焼き込みます。

### 制限

- `IMAGE` は非圧縮の float バッチです（1080p は1フレーム約25MB）。残す範囲が空きメモリに収まらない場合は実行前にエラーにします。
- ブラウザが再生できないコンテナ（AVI など）は静止フレームでのプレビューになります（コマ送りは可、再生と音は不可）。
- 可変フレームレートの動画は平均レートで出力します。

## License

MIT. The alignment code is adapted from [WhisperX](https://github.com/m-bain/whisperX) (BSD-2-Clause); see `LICENSE-WhisperX`.
