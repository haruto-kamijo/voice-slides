#!/bin/zsh
# 声で動くスライドを起動する：LFM3（8091）・埋め込み（8092、VOICE_SLIDES_EMBED=ruri なら Ruri v3 の 8769）の llama-server と d1-Omni（8093、d1_server.py）を立て、app.py を動かしてブラウザで開く。
#   ./run.sh [デッキのフォルダ]   既定は Egatari の見本（架空のピッチ）。Ctrl-C で全部止まる
# 初回は macOS が「マイクへのアクセス」を聞いてくるので許可する（このターミナルのアプリに対して）
set -u
cd "${0:A:h}"
export LLAMA_CACHE=~/Playground/_shared/models/llama.cpp
BIN=~/Playground/_shared/tools/llama-b11946/llama-server
pids=()
# ポートは ~/Playground/_shared/ports.md の割り当て（8091・8092 は共有、8093・8766 はこの PoC）。
# 「応答があれば動いている」とはみなさず、pg-port --expect で中身まで確かめる：期待どおりなら使う、空きなら立てる、
# 別のものが動いていたら何も立てず・何も止めずに終わる（2026-10-29、8093 で別の PoC のサーバーと取り違えたことがある）
declare -A want=([8091]=LFM3-1.7B [8092]=Embedding [8093]=d1_server [8767]=Haas-ja [8769]=Ruri)
# 判定の埋め込み：VOICE_SLIDES_EMBED=ruri なら Ruri v3（8769、ruri_server.py、Apache-2.0）、既定は LFM2.5-Embedding（8092）
if [[ "${VOICE_SLIDES_EMBED:-lfm}" == ruri ]]; then ports=(8091 8769); else ports=(8091 8092); fi
[[ "${VOICE_SLIDES_STT:-}" == haas ]] && ports+=(8767)   # 音声認識を speech.cpp の Haas-ja にするとき（bench/stt/models/speechcpp-src でビルドしたもの）
[[ "${VOICE_SLIDES_JUDGE:-d1}" == d1 ]] && ports+=(8093)   # 台本の判定に d1-Omni-2B を使うとき（既定。VOICE_SLIDES_JUDGE=text なら立てない）
start=()
for p in $ports; do
  pg-port --expect $p ${want[$p]}; rc=$?
  if (( rc == 2 )); then start+=($p)
  elif (( rc != 0 )); then echo "ポート $p で別のものが動いている（期待：${want[$p]}）。何も立てずに終わる。~/Playground/_shared/ports.md を確かめて" >&2; exit 1
  fi
done
if ! pg-port 8766 | grep -q 空き; then pg-port 8766; echo "本体のポート 8766 が使われている。何も立てずに終わる" >&2; exit 1; fi
for p in $start; do
  case $p in
    8091) $BIN -hf LiquidAI/LFM3-1.7B-GGUF:Q4_K_M --host 127.0.0.1 --port 8091 --jinja -c 8192 --temp 0.1 --top-k 50 --repeat-penalty 1.1 >/tmp/voice-slides-lfm3.log 2>&1 & pids+=($!) ;;
    8092) $BIN -hf LiquidAI/LFM2.5-Embedding-350M-GGUF:Q8_0 --embeddings --host 127.0.0.1 --port 8092 >/tmp/voice-slides-embed.log 2>&1 & pids+=($!) ;;
    8767) bench/stt/models/speechcpp-src/build/speech serve ~/Playground/_shared/models/hf/hub/models--sakasegawa--Haas-ja-v1.0-GGUF/snapshots/6b965d5007ba780585de51549d57a8c1c0d67c7e/Haas-616M-ja-v1.0-Q8_0.gguf --host 127.0.0.1 --port 8767 --device gpu >/tmp/voice-slides-haas.log 2>&1 & pids+=($!) ;;
    8769) HF_HOME=~/Playground/_shared/models/hf HF_HUB_OFFLINE=1 .venv-d1/bin/python ruri_server.py >/tmp/voice-slides-ruri.log 2>&1 & pids+=($!) ;;   # torch が要るので .venv-d1
    8093) HF_HOME=~/Playground/_shared/models/hf HF_HUB_OFFLINE=1 .venv-d1/bin/python d1_server.py >/tmp/voice-slides-d1.log 2>&1 & pids+=($!) ;;   # torch が要るので .venv-d1
  esac
done
trap 'kill ${pids[@]} 2>/dev/null' EXIT INT TERM
# 立ち上がるのを待つ：応答があり、かつ中身が期待どおりになるまで（途中で別のものだと分かったら終わる）
for p in $ports; do
  for i in {1..90}; do
    if curl -sf "localhost:$p/health" >/dev/null; then
      pg-port --expect $p ${want[$p]} >/dev/null && break
      echo "ポート $p で別のものが動いている（期待：${want[$p]}）。終わる" >&2; exit 1
    fi
    sleep 1
  done
done
[[ -z "${VOICE_SLIDES_CANVA:-}" ]] && (sleep 4; open http://127.0.0.1:8766) &   # Canva を動かすときは開かない（全画面の発表の前に出てしまう）
uv run python app.py "${1:-$HOME/Projects/egatari-studio/examples/pitch-fictional}"
