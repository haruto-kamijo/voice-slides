# d1-Omni-2B を PyTorch なし（ONNX Runtime）で動かせるか（技術選定の確認1・前段）

2026-11-02。リリース版のエンジンを Rust（Tauri）で作れるかを決めるための確認。まず Python の ONNX Runtime で、PyTorch 版（`d1_server.py` の `system_one`）と同じ確率が出るかを見た。Rust 版はまだ。

## 結論

- **同じ答えが出る。** 前処理（行の組み立て・答えの位置・log-mel）は公式の torch 版と完全に一致し、P(話した) の差は平均 0.019（量子化 q4 のため）。判定が変わったのは基準 0.6 で 76 件中 2 件（どちらも ONNX がわずかに低く 0.6 を割った）、0.5 では 0 件
- **ONNX の経路で torch は読み込んでいない**（`"torch" in sys.modules` が False）。使うのは onnxruntime・numpy・tokenizers だけ
- **速さは実行の口（EP）しだい。** Mac の CPU では 1 回 5 秒前後で使えない。CoreML はさらに遅い（54 秒）。**WebGPU（GPU）なら 1 回約 0.9 秒で、PyTorch(MPS) の約 0.8 秒とほぼ同じ**。メモリも 1.2GB と小さい
- つまり Rust で作るなら **ort（ONNX Runtime）を WebGPU の口で動かす**のが前提になる。Windows（オンボード GPU）で WebGPU（D3D12）か DirectML がどれだけ速いかは未確認

## 数字（見本デッキ pitch-fictional の 4 枚 14 ステップ、say の声で台本どおり・言い換え、各ステップで「そのステップのまとまり」と「次のステップのまとまり」を聞く。76 件）

| 経路 | P の差（平均／90%点／最大） | 判定の変化 @0.6 ／ @0.5 | 1 回（中央値） | うち音声の符号化 | うち判定（decoder） | メモリ（最大） |
|---|---|---|---|---|---|---|
| PyTorch（MPS、bf16、d1_server） | 基準 | 基準 | 約 0.8 秒 | | | 8GB 前後（サーバーの常駐） |
| ONNX CPU（decoder_q4、onnxruntime 1.31） | 0.019 ／ 0.038 ／ 0.182 | 2 ／ 0 | **5.0 秒** | 0.2 秒 | 4.8 秒 | 2.9GB |
| ONNX CoreML（同） | — | — | **54 秒** | 7 秒 | 45 秒 | — |
| **ONNX WebGPU（decoder_q4f16、onnxruntime-webgpu 1.27）** | **0.019 ／ 0.038 ／ 0.151** | **2 ／ 0** | **0.9 秒** | 0.1 秒 | 0.8 秒 | **1.2GB** |

- 1 回＝1 発話（2〜10 秒）＋問い 2〜4 個、行の長さは中央値 181 トークン
- 「話した」の P の中央値：PyTorch 0.923 → ONNX 0.905（台本どおり）。ONNX は少し低めに出る。基準を決めるときは ONNX の値で決め直す
- CPU が遅いのは、int4／int8 の行列計算（MatMulNBits）が 9 割を占めるため（すでに accuracy_level=4、int8 で計算する設定になっていた）。2B のモデルの 180 トークンを CPU で通すとこのくらいかかる
- 速さはその時の機械の混み具合で揺れた（CPU は 5〜9 秒）。Apple M5、メモリ 34GB

## やったこと（ファイル）

- `d1np.py`：torch なしの d1。ONNX リポジトリの torch を使わない部品（`d1code/`：prompt.py・media.py・calibration.py・grid.py・box.py を**そのまま写した**。LFM Open License v1.0）で問いの文を作り、torch を使っていた所だけ numpy で書き直した
  - 行の詰め方（`attention.pack_set` の torch を使わない部分）、log-mel（`torch.stft` → `np.fft.rfft`）、音声の展開（`<|vision_start|>` ＋ `<|audio|>`×N ＋ `<|vision_end|>`、N＝ceil(フレーム数/8)）、答えの読み方
  - トークナイザーは `tokenizers`（Rust の tokenizers クレートの Python 版）で `tokenizer.json` をそのまま読む
- `oracle_check.py`：公式の torch 版の前処理（`runner.SlotReader._sequences`・`Lfm3OmniFeatureExtractor`）と比べる。**ids・question_ids・答えの位置が完全に一致、log-mel の差 4e-6、mel のフィルターの差 0**
- `compare.py`：`d1_server.py`（127.0.0.1:8093）と同じ音声・同じ問いで P を並べる。当時のデッキのフォルダを `VOICE_SLIDES_EVAL_DECK` に指定する。結果は `compare_cpu.json`・`compare_webgpu.json`
- `bench.py`：スレッド数・CoreML・プロファイル
- モデル：`LiquidAI/d1-Omni-2B-ONNX` の `decoder_q4`（1.7GB）・`decoder_q4f16`（1.6GB）・`audio_encoder`（510MB、32bit）を試験で使用した（計 3.6GB）。モデルは Hugging Face のキャッシュを参照する。`D1_ONNX_DIR` で展開済みのフォルダも指定できる。WebGPU 用の環境は `spike/d1_onnx/.venv-webgpu`（onnxruntime-webgpu。普通の onnxruntime には WebGPU の口が無い）

## Rust に移すときに要る部品

| 部品 | 中身 | Rust での当て | 手間の見積もり |
|---|---|---|---|
| モデルの実行 | `audio_encoder`：input_features [1,128,frames] → audio_features [N,2048]。`decoder`：input_ids・attention_mask（全部 1）・position_ids（0..T）・image/video_features（[0,2048] の空）・audio_features・question_ids（状態 −1、k 番目の問い k）・slot_positions → logits [問いの数, 128000] | `ort` クレート（ONNX Runtime）。**WebGPU の口が使えるビルドが要る**（Mac は Metal、Windows は D3D12。ort の WebGPU 対応と、配る onnxruntime の作り方を確かめる）。Windows は DirectML も候補 | 1 日（WebGPU のビルドで詰まると＋α） |
| トークナイザー | `tokenizer.json` | `tokenizers` クレート（Python 版と同じ中身。ids が一致することは確認済み） | 半日 |
| log-mel | 16kHz、n_fft 400、hop 160、周期的な Hann、center なし、パワー、slaney の mel 128（フィルターは numpy で再現済み）、log10、下限 −12、(x+4)/4。長さは n_fft 以上に右を 0 で埋め、hop の倍数にそろえる | `rustfft` ＋ 自前の mel（100 行ほど） | 半日 |
| 行の組み立て | `<|startoftext|><|im_start|>user\n` ＋ 音声の展開 ＋ 1 問目の `{問い}\n\nReply with yes or no only.<|im_end|>\n<|im_start|>assistant\n<think></think>` ＋ 2 問目以降を同じ形で後ろに続ける（状態がある時は各問いの前に `QUESTION:\n`）。状態の長さ＝全体 − 1 問目の文のトークン数。答えの位置＝各問いの最後のトークン。問いの文に特別なトークンの文字列があれば、1 文字目の後に幅ゼロの空白を入れて壊す（`plain`）。1 行に 16 問まで | 自前（noul・choice・score だけなら 200〜300 行） | 1〜2 日 |
| 答えの読み方 | logits を log_softmax → noul は「yes／Yes／YES」と「no／No／NO」の各 1 トークンのうち一番高いもの → 温度 3.383（`calibration.json` の default。noul に表は使わない）で割る → softmax → P(yes) | 自前 | 半日 |
| 試験 | Python 版（d1np）と同じ入力で同じ P が出ることを、決まった音声と問いの組で確かめる | 金の答え（ids・features・P）を書き出して比べる | 1 日 |

**合わせて 4〜6 日**（noul・choice・score だけ。数・日付・箱などの型付きの答えは使わないので入れない）。

## つまずいた所

- ONNX リポジトリの Python コードも、行の詰め方（runner.py・attention.py）・音声の前処理（feature_extraction・media.py）は torch を使う。問いの文を作る prompt.py は torch なしで使えた
- transformers の `AutoProcessor` がこのリポジトリではトークナイザーだけを返したので、比べるときは `Lfm3OmniProcessor` を直接読んだ
- PyTorch 版の d1-Omni-2B は 2 つの版（c8d48c・431f1d）が手元にあるが、重みは同じファイル。prompt.py の差は入力の検査だけで、文の作り方は ONNX 版と同じ
- CPU の口は遅く、CoreML の口はもっと遅い（MatMulNBits などが CoreML に乗らず、行き来が増える）。GPU で動かすには WebGPU の口が要り、それは別の Python パッケージ（onnxruntime-webgpu 1.27）に入っていた
