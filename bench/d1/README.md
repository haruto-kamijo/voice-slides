# d1-Omni-2B（台本の判定）の速さの試験（Windows の PC で流す手順）

voice-slides の台本の判定に使う d1-Omni-2B を、**PyTorch なしの ONNX Runtime** で動かし、**オンボード GPU だけの Windows で何秒かかるか**を測る。
音声は `../stt/audio` の台本の文 16 発話。1 回＝1 発話に「その文を話したか」「別の文を話したか」の 2 問（voice-slides と同じ形）。

- 目安：1 回 **1 秒以内**なら使える。Mac（Apple M5）の WebGPU で 0.38 秒（中央値）、Mac の CPU では 5 秒前後（遅すぎる）
- 中身：`d1np.py`（torch を使わない d1。公式の ONNX 版の Python コードのうち torch を使わない部品 `d1code/` をそのまま使い、残りを numpy で書いた。LFM Open License v1.0、`d1code/LICENSE`）
- 「P 自分」は 0.8〜0.95、「P 別」は 0.1〜0.2 くらいなら答えは正しく出ている

## この PC の Claude へ

`../stt/README.md`（音声認識の速さ）と同じ決まりで進めてください。**測る前に本人へ確認すること**：インストールしてよいか、ダウンロードしてよいか（モデルは約 2.2GB〜3.8GB。置き場はこのフォルダの `models\`）。

実行の口ごとに、別々の環境を作る（onnxruntime・onnxruntime-directml・onnxruntime-webgpu は同じ環境に入れると壊れる）：

```powershell
cd <Playground>\pocs\2026-10-voice-slides\bench\d1
$env:HF_HOME = "$PWD\models\hf"

# 1. CPU
uv venv -p 3.11 .venv-cpu;    uv pip install --python .venv-cpu onnxruntime numpy tokenizers huggingface_hub
.venv-cpu\Scripts\python bench_d1.py --ep cpu

# 2. DirectML（内蔵 GPU）
uv venv -p 3.11 .venv-dml;    uv pip install --python .venv-dml onnxruntime-directml numpy tokenizers huggingface_hub
.venv-dml\Scripts\python bench_d1.py --ep dml

# 3. WebGPU（内蔵 GPU、D3D12）
uv venv -p 3.11 .venv-webgpu; uv pip install --python .venv-webgpu onnxruntime-webgpu numpy tokenizers huggingface_hub
.venv-webgpu\Scripts\python bench_d1.py --ep webgpu

.venv-cpu\Scripts\python bench_d1.py --table
```

- 最初の行に「使われている口」が出る。DirectML・WebGPU を選んだのに CPU になっていたら、その旨を表に書き添える（パッケージが無い・GPU が対応していないなど）
- DirectML は、4bit の行列計算（MatMulNBits）が GPU に乗らず CPU に戻ることがある。遅ければそれが理由かもしれない（その場合も数字はそのまま記録する）
- 測るときは、ほかの重い作業を止めておく
- 終わったら表を本人に見せ、`results\` だけを commit する（push はしない）
