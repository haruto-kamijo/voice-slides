# 日本語の音声認識の速さの試験（Windows の PC で流す手順）

voice-slides のリリースの技術選定のための試験。**オンボード GPU だけの Windows で、日本語の音声認識がどの速さで動くか**を測る。
精度は Mac でも測れるので、ここでは主に**速さ**（1 発話あたりの時間）を見る。結果は `results/<PC の名前>.jsonl` に足され、表で見られる。

- 音声：`audio/` の 28 発話（三匹の子ぶたの台本の文 16・声の命令 12。macOS の say で作った 16kHz・モノラル）。正しい文字は `refs.json`
- 目安：命令は言い終えてから 1 秒以内に動かしたい。音声認識は 1 発話 **0.5 秒以内**だと余裕がある、1 秒を超えると厳しい

## この PC の Claude へ

この README の手順で、下の表の全部を測ってください。**測る前に本人へ確認すること**：インストールしてよいか（Python は uv で、このフォルダの `.venv` に入れる）、ダウンロードしてよいか（モデルは合計 3〜4GB。置き場はこのフォルダの `models/`。git には入らない）。

決まり（Playground 共通）：
- commit するのはこのフォルダの `results/` だけ。push はしない（夜の pg-backup が上げる）。`git pull` が要るときは本人に任せる
- whisper.cpp のサーバーはポート **8767**（`~/Playground/_shared/ports.md` に登録済み）。起動前に、使われていないことを確かめる
- 測るときは、ほかの重い作業を止めておく（数字がぶれる）

### 1. 準備

```powershell
cd <Playground>\pocs\2026-10-voice-slides\bench\stt
uv venv -p 3.11 .venv
uv pip install --python .venv faster-whisper sherpa-onnx numpy
```

PC の情報を控える（結果と一緒に本人へ報告する）：CPU の名前とコア数、メモリ、GPU の名前（タスクマネージャーのパフォーマンス）、Windows の版。

### 2. faster-whisper（CPU）

```powershell
$env:HF_HOME = "$PWD\models\hf"
.venv\Scripts\python bench_stt.py --engine faster-whisper --model large-v3-turbo
.venv\Scripts\python bench_stt.py --engine faster-whisper --model kotoba-tech/kotoba-whisper-v2.0-faster
.venv\Scripts\python bench_stt.py --engine faster-whisper --model small
```

### 3. sherpa-onnx（CPU）

https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models から次の 2 つを落として `models\` に展開する（int8 の版があればそれを使う）。

- `sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01`（日本語専用）
- `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`（多言語）

```powershell
.venv\Scripts\python bench_stt.py --engine sherpa-reazon --model-dir models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01
.venv\Scripts\python bench_stt.py --engine sherpa-sensevoice --model-dir models\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17
```

（展開したフォルダの中のファイル名が違えば、bench_stt.py の glob に合うか確かめる。合わなければ直してよい）

### 4. whisper.cpp（CPU と内蔵 GPU）

https://github.com/ggml-org/whisper.cpp/releases から Windows 用の配布物を落とす。CPU 版（`whisper-bin-x64.zip` など）と、**Vulkan 版**があればそれも（内蔵 GPU で動く）。モデルは https://huggingface.co/ggerganov/whisper.cpp の `ggml-large-v3-turbo-q5_0.bin` と `ggml-small-q5_1.bin`。

サーバーを立てて（モデルは起動時に 1 回読む）、スクリプトから送る：

```powershell
.\whisper-server.exe -m models\ggml-large-v3-turbo-q5_0.bin -l ja --host 127.0.0.1 --port 8767 -t 4
# 別の端末で
.venv\Scripts\python bench_stt.py --engine whispercpp --url http://127.0.0.1:8767 --label "whisper.cpp cpu large-v3-turbo-q5_0"
```

Vulkan 版でも同じように（`--label` を `whisper.cpp vulkan ...` に）。small でも測る。終わったらサーバーを止める。

### 5. speech.cpp ＋ Haas-ja-v1.0（日本語専用。第一候補）

https://github.com/nyosegawa/speech.cpp/releases から `speech-<版>-windows-x64-vulkan.zip` と `SHA256SUMS` を落とし、チェックサムを確かめて `models\speechcpp\` に展開する（公式の install.ps1 は PATH を書き換えるので使わない）。Vulkan のローダー（`vulkan-1.dll`）が要る。GPU のドライバーに入っている。

```powershell
models\speechcpp\speech.exe devices          # Vulkan の GPU と CPU が見えるか
models\speechcpp\speech.exe serve --help     # 待ち受けの番号の指定の仕方を確かめる（8767 を使う）
models\speechcpp\speech.exe serve haas-ja-v1.0 <8767 で待つ指定>   # 初回は Q8_0（0.66GB）を落とす
# 別の端末で（語彙の指定なし／あり）
.venv\Scripts\python bench_stt.py --engine openai-http --url http://127.0.0.1:8767 --model Haas-ja-v1.0 --label "speech.cpp vulkan haas-ja-v1.0 q8_0"
.venv\Scripts\python bench_stt.py --engine openai-http --url http://127.0.0.1:8767 --model Haas-ja-v1.0 --keywords keywords.txt --label "speech.cpp vulkan haas-ja-v1.0 q8_0 語彙あり"
```

GPU を使わない（CPU だけの）場合も測る（`speech serve --help` で CPU を選ぶ指定を確かめる）。終わったらサーバーを止める。

### 6. まとめて報告

```powershell
.venv\Scripts\python bench_stt.py --table
```

表と PC の情報を本人に見せ、`results\` を commit する（push はしない）。本人が Mac の会話（voice-slides）にこの表を渡す。
