#!/bin/zsh
# LFM3 と選んだ判定・音声認識のサーバーを立て、見本デッキを開く。
# ./run.sh [デッキのフォルダ]。指定した相対パスは呼び出し元から解決する。
set -eu
unsetopt BG_NICE

deck=${1:-${0:A:h}/decks/three-pigs}
deck=${deck:A}
cd "${0:A:h}"

app_port=${VOICE_SLIDES_PORT:-8766}
if [[ ! $app_port =~ '^[1-9][0-9]{0,4}$' ]] || (( app_port > 65535 )); then
  print -u2 "VOICE_SLIDES_PORT は 1〜65535 の整数を指定してください。"
  exit 1
fi
ports=(8091)
if [[ "${VOICE_SLIDES_EMBED:-lfm}" == ruri ]]; then
  ports+=(8769)
else
  ports+=(8092)
fi
[[ "${VOICE_SLIDES_JUDGE:-text}" == d1 ]] && ports+=(8093)
[[ "${VOICE_SLIDES_STT:-}" == haas ]] && ports+=(8767)

for tool in lsof curl uv; do
  if ! command -v "$tool" >/dev/null; then
    print -u2 "$tool が見つかりません。README.md の準備を確認してください。"
    exit 1
  fi
done
for port in "${ports[@]}"; do
  if [[ $port == $app_port ]]; then
    print -u2 "本体とモデルサーバーのポート $port が重複しています。"
    exit 1
  fi
done
for port in "${ports[@]}" "$app_port"; do
  if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null; then
    print -u2 "ポート $port は使用中です。何も起動せずに終了します。"
    exit 1
  fi
done

llama_server=${LLAMA_SERVER:-llama-server}
if ! command -v "$llama_server" >/dev/null; then
  print -u2 "llama-server が見つかりません。brew install llama.cpp を実行するか、LLAMA_SERVER を指定してください。"
  exit 1
fi
if [[ "${VOICE_SLIDES_EMBED:-lfm}" == ruri || "${VOICE_SLIDES_JUDGE:-text}" == d1 ]]; then
  if [[ ! -x .venv-d1/bin/python ]]; then
    print -u2 "Ruri または d1 に必要な .venv-d1 がありません。README.md の準備を確認してください。"
    exit 1
  fi
fi
if [[ "${VOICE_SLIDES_STT:-}" == haas ]]; then
  speech_cpp=${SPEECH_CPP:-speech}
  if ! command -v "$speech_cpp" >/dev/null || [[ ! -r "${HAAS_MODEL:-}" ]]; then
    print -u2 "Haas-ja には speech.cpp の実行ファイルと、HAAS_MODEL で指定した GGUF が必要です。"
    exit 1
  fi
fi

log_dir=cache/servers
mkdir -p "$log_dir"
pids=()
cleanup() {
  if (( ${#pids[@]} )); then
    kill "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for port in "${ports[@]}"; do
  log="$log_dir/$port.log"
  case $port in
    8091) "$llama_server" -hf LiquidAI/LFM3-1.7B-GGUF:Q4_K_M --host 127.0.0.1 --port 8091 --jinja -c 8192 --temp 0.1 --top-k 50 --repeat-penalty 1.1 >"$log" 2>&1 & ;;
    8092) "$llama_server" -hf LiquidAI/LFM2.5-Embedding-350M-GGUF:Q8_0 --embeddings --host 127.0.0.1 --port 8092 >"$log" 2>&1 & ;;
    8093) .venv-d1/bin/python d1_server.py >"$log" 2>&1 & ;;
    8767) "$speech_cpp" serve "$HAAS_MODEL" --host 127.0.0.1 --port 8767 --device gpu >"$log" 2>&1 & ;;
    8769) .venv-d1/bin/python ruri_server.py >"$log" 2>&1 & ;;
  esac
  pids+=($!)
done

for (( i = 1; i <= ${#ports[@]}; i++ )); do
  port=${ports[$i]}
  print "ポート $port の準備を待っています（ログ: $log_dir/$port.log）"
  ready=0
  for attempt in {1..300}; do
    if ! kill -0 "${pids[$i]}" 2>/dev/null; then
      break
    fi
    if curl -fs --max-time 2 "http://127.0.0.1:$port/health" >/dev/null; then
      ready=1
      break
    fi
    sleep 1
  done
  if (( ! ready )); then
    print -u2 "ポート $port のサーバーを起動できませんでした。$log_dir/$port.log を確認してください。"
    exit 1
  fi
done

if [[ -z "${VOICE_SLIDES_CANVA:-}" ]]; then
  (
    while ! curl -fs --max-time 2 "http://127.0.0.1:$app_port/" >/dev/null; do
      sleep 1
    done
    open "http://127.0.0.1:$app_port/"
  ) &
  pids+=($!)
fi
VOICE_SLIDES_PORT=$app_port uv run python app.py "$deck"
