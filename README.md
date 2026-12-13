# voice-slides

話し終えたら自動で次に進む、日本語の発表スライドです。見本は「三匹の子ぶた」です。

紹介記事：[声だけで、スライドを操作する！？voice-slidesを作成した話（Qiita）](https://qiita.com/haruto-kamijo/items/b34ebc409c2f8fe144f4)

## できること

- 台本の情報のまとまりをすべて話し終え、ひと息置くと、次の段階または次のスライドに進みます。既定では Whisper の文字起こしを、文の埋め込み、文字の重なり、数字で台本と照合します。
- 「次お願いします」「1枚戻して」「まとめのスライドに飛んで」「画面を暗くして」など、声で操作できます。
- 台本で指定した情報を話し終えると、対応する表の行やグラフの棒にチェックが付きます。
- 「質疑応答に移ります」と言うか、発表者画面で「質疑へ」を押すと、自動送りが止まります。最後の段階を話し終えたときも質疑モードに入ります。「発表に戻ります」で再開できます。

## 動作環境と準備

作者が試した環境は Apple Silicon の Mac です。ほかの環境でのアプリの動作は未確認です。

```sh
brew install uv llama.cpp
```

本体は Python 3.11 以上を使います。Python 環境と依存パッケージは `uv run` が準備します。`llama-server` は PATH から探します。別のビルドを使う場合は、`LLAMA_SERVER` に実行ファイルの絶対パスを指定できます。

## 見本を起動する

リポジトリのルートで実行します。

```sh
./run.sh
```

1. 既定の起動では、LFM3 が 8091、埋め込みが 8092、本体が 8766 を使います。いずれかのポートが使用中なら、何も起動せずに終了します。
2. LFM3 と埋め込みのモデルは `llama-server -hf` で取得し、llama.cpp の既定のキャッシュを使います。Whisper のモデルは初めて音声を認識するときに取得します。初回はダウンロードに時間がかかります。モデルサーバーのログは `cache/servers/<ポート>.log` に出ます。
3. 本体の準備ができると既定のブラウザで [スライド画面](http://127.0.0.1:8766/) が開きます。話した箇所、残り、聞き取った言葉は [発表者画面](http://127.0.0.1:8766/presenter) で確認できます。
4. macOS がターミナルアプリのマイクへのアクセスを求めたら許可します。[見本の読み上げ原稿](decks/three-pigs/voice-script.md) を使って試せます。終了はターミナルで Ctrl-C です。

架空の会社のピッチのデッキでも試せます。[Egatari Studio](https://github.com/egatari/egatari-studio) の `examples/pitch-fictional` を書き出し（`out/deck.html` と `narration.md` があるフォルダ）、`VOICE_SLIDES_NARRATION=demo/narration.md ./run.sh <そのフォルダ>` で起動して、[1分の台本](demo/narration.md) の「> 」の行を順に読みます。このデッキはこのリポジトリには含めていません。

## 自分のデッキを使う

[三匹の子ぶたのデッキ](decks/three-pigs) と同じ構成で、フォルダに `out/deck.html` と `narration.md` を置きます。

- `out/deck.html` は Egatari の書き出し済み HTML です。アプリはデッキから現在のスライド ID と段階を受け取り、送りや戻りを指示します。書き出した `.ega.html` を直接使う場合は、`VOICE_SLIDES_DECK_HTML` にファイルのパスを指定できます。
- `narration.md` は UTF-8 で、デッキと同じ順に見出し `## 題名 {#スライドID}` を書きます。各見出しの下に `[0] 台本`、`[1] 台本`、`[concl] 台本` のように、デッキの段階に合わせて 1 段階 1 行で書きます。[見本の台本](decks/three-pigs/narration.md) を参照してください。
- 話し終えた箇所に印を付けるには、台本に `{mark:row-straw}` を書き、対応する HTML 要素の `id` または `data-mark` を `row-straw` にします。
- この HTML デッキでは、段階ごとの台本が自動送りの判定対象です。メモの `[手動]` で手動送り、`[合図] 合図の文。` で実際に言う必要のある文を指定できます。アプリを Canva 連携で使う場合は、メモがなければスライドの文字を判定に使います。その場合は注記や出典などに加え、`[読まない] 語句、語句` で指定した行を除き、動画のあるページは手動で送ります。

フォルダを指定して起動します。

```sh
./run.sh ./decks/three-pigs
```

## 判定・埋め込み・音声認識を切り替える

| 設定 | 選択肢と準備 |
| --- | --- |
| `VOICE_SLIDES_JUDGE` | 既定の `text` は文字起こしで判定します。`d1` は音声を直接 d1-Omni-2B に渡して判定します。d1 はポート 8093 と専用の Python 環境が必要です。 |
| `VOICE_SLIDES_EMBED` | 既定の `lfm` は LFM2.5-Embedding-350M を使います。`ruri` は Ruri v3 130m を Apple Silicon の MPS で動かします。Ruri はポート 8769 と専用の Python 環境が必要です。 |
| `VOICE_SLIDES_STT` | 既定は mlx-whisper です。`haas` は文字起こしを、ポート 8767 の speech.cpp と Haas-ja-v1.0 に切り替えます。 |

d1 と Ruri の Python 環境は、リポジトリのルートで作ります。使うモデルの行だけ実行してください。初回は Hugging Face からモデルを取得します。d1 はモデルと一緒に配布される Python コードを読み込みます。

```sh
uv venv --python 3.11 .venv-d1
# d1
uv pip install --python .venv-d1/bin/python torch==2.14.1 torchvision transformers==5.21.0 pillow numpy
VOICE_SLIDES_JUDGE=d1 ./run.sh
# Ruri
uv pip install --python .venv-d1/bin/python torch sentence-transformers
VOICE_SLIDES_EMBED=ruri ./run.sh
```

Haas-ja を使う場合は、[speech.cpp](https://github.com/nyosegawa/speech.cpp) の Mac 用実行ファイル `speech` と [Haas-ja-v1.0 の Q8_0 GGUF](https://huggingface.co/sakasegawa/Haas-ja-v1.0-GGUF) を用意します。`speech` が PATH にあれば `SPEECH_CPP` は省略できます。

```sh
VOICE_SLIDES_STT=haas SPEECH_CPP=/path/to/speech \
  HAAS_MODEL=/path/to/Haas-616M-ja-v1.0-Q8_0.gguf ./run.sh
```

## 試験スクリプト

- [sim.py](sim.py) は macOS の `say` で台本を読み上げ、音声認識から自動送りまでをマイクなしで試します。文字起こしによる情報の判定を試すには、モデルサーバーを起動した状態で `uv run python sim.py --mode=info` を実行します。`--paraphrase` は過去の評価用で、当時のデッキを `VOICE_SLIDES_EVAL_DECK` に指定します。
- [router_eval.py](router_eval.py) は、台本と声の命令を文字で入力して命令判定を評価します。過去の試験の行き先を再現するには、公開用の写しに含まれない当時のデッキを `VOICE_SLIDES_EVAL_DECK` に指定します。
- [bench/](bench/) には、音声認識、d1 の ONNX 版、質疑の試験があります。手順は [bench/stt](bench/stt/README.md) と [bench/d1](bench/d1/README.md) を参照してください。

## モデルとライセンス

| モデル | 用途 | ライセンス |
| --- | --- | --- |
| [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) | 声の命令で移動する先を選ぶ | LFM Open License v1.0 |
| [LFM2.5-Embedding-350M](https://huggingface.co/LiquidAI/LFM2.5-Embedding-350M-GGUF) | 発話と台本の埋め込み | LFM Open License v1.0 |
| [Whisper large-v3-turbo](https://huggingface.co/mlx-community/whisper-large-v3-turbo)（mlx-whisper） | 既定の音声認識 | MLX 配布版は要確認 |
| [d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B) | 音声から台本の情報を話したか判定 | LFM Open License v1.0 |
| [Ruri v3 130m](https://huggingface.co/cl-nagoya/ruri-v3-130m) | 発話と台本の埋め込み | Apache-2.0 |
| [Haas-ja-v1.0](https://huggingface.co/sakasegawa/Haas-ja-v1.0-GGUF) | 日本語の音声認識 | 要確認 |

本体のコードは [MIT License](LICENSE) です。[bench/d1/d1code](bench/d1/d1code) と [spike/d1_onnx/d1code](spike/d1_onnx/d1code) は LiquidAI の ONNX 版コードの写しで、[LFM Open License v1.0](bench/d1/d1code/LICENSE) が適用されます。

## 限界

試験の多くは macOS の `say` による読み上げで行いました。肉声、雑談、質疑でどのくらい誤って送るかは、十分に確かめられていません。台本と関係のない話が長く続くと、誤って自動で送ることがあります。
