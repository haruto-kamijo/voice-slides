# 日本語の音声認識の速さと誤りを、同じ音声（audio/ の 28 発話、refs.json に正しい文字）で比べる。Mac・Windows 共通
#   python bench_stt.py --engine faster-whisper --model large-v3-turbo [--device cpu] [--compute int8]
#   python bench_stt.py --engine whispercpp --url http://127.0.0.1:8767 --label "whisper.cpp vulkan large-v3-turbo-q5_0"
#   python bench_stt.py --engine openai-http --url http://127.0.0.1:8767 --model Haas-ja-v1.0 [--keywords keywords.txt] --label "speech.cpp metal haas-ja-v1.0 q8_0"
#   python bench_stt.py --engine sherpa-reazon --model-dir <sherpa-onnx-zipformer-ja-reazonspeech-...>
#   python bench_stt.py --engine sherpa-sensevoice --model-dir <sherpa-onnx-sense-voice-...>
# 結果は results/<機械の名前>.jsonl に 1 行ずつ足し、表を表示する（python bench_stt.py --table）
# 測るもの：1 発話の時間（中央値・90% 点。最初の 1 回は温め運転として除く）、実時間比（RTF＝処理時間／音声の長さ）、文字誤り率（CER）
import argparse
import json
import platform
import re
import socket
import time
import wave
from pathlib import Path

HERE = Path(__file__).parent
AUDIO = HERE / "audio"
REFS = json.loads((HERE / "refs.json").read_text(encoding="utf-8"))
RESULTS = HERE / "results"


def load(path):
    import numpy as np
    with wave.open(str(path)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


KANJI_NUM = str.maketrans("〇一二三四五六七八九", "0123456789")


def norm(s):
    """比べる前にそろえる：句読点・空白を消し、全角数字と漢数字（1 字）を算用数字に、カタカナをひらがなに"""
    s = s.translate(str.maketrans("０１２３４５６７８９", "0123456789")).translate(KANJI_NUM)
    s = s.translate({c: c - 0x60 for c in range(0x30A1, 0x30F7)})
    return re.sub(r"[\s、。，,．.・「」『』（）()：:！!？?〜ー—\-]", "", s)


def cer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(1, len(r))


def engine(args):
    """音声（float32、16kHz）→ 文字 を返す関数を作る"""
    if args.engine == "faster-whisper":
        from faster_whisper import WhisperModel
        m = WhisperModel(args.model, device=args.device, compute_type=args.compute)
        return lambda a: "".join(s.text for s in m.transcribe(a, language="ja", beam_size=1, condition_on_previous_text=False)[0])
    if args.engine == "whispercpp":   # whisper-server（whisper.cpp）に wav を送る。モデルは起動時に読み込み済み
        import urllib.request
        import uuid

        def run(a, path=None):
            data = Path(path).read_bytes()
            b = uuid.uuid4().hex
            body = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n").encode() + data + \
                   (f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n--{b}--\r\n").encode()
            req = urllib.request.Request(args.url.rstrip("/") + "/inference", body, {"Content-Type": f"multipart/form-data; boundary={b}"})
            with urllib.request.urlopen(req) as r:
                return json.load(r)["text"]
        run.wants_path = True
        return run
    if args.engine == "openai-http":   # OpenAI の音声 API と同じ形のサーバー（speech.cpp の `speech serve` など）に wav を送る
        import urllib.request
        import uuid

        def run(a, path=None):
            data = Path(path).read_bytes()
            b = uuid.uuid4().hex
            fields = [("model", args.model or "Haas-ja-v1.0"), ("language", "ja"), ("response_format", "json")]
            if args.keywords:   # 語彙の指定（speech.cpp の HTTP は keywords[] に 1 語ずつ。「表記=読み」も可）
                fields += [("keywords[]", w) for w in Path(args.keywords).read_text(encoding="utf-8").splitlines() if w.strip()]
            body = b"".join(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode() for k, v in fields)
            body += (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
            req = urllib.request.Request(args.url.rstrip("/") + "/v1/audio/transcriptions", body, {"Content-Type": f"multipart/form-data; boundary={b}"})
            with urllib.request.urlopen(req) as r:
                return json.load(r)["text"]
        run.wants_path = True
        return run
    if args.engine in ("sherpa-reazon", "sherpa-sensevoice"):
        import sherpa_onnx
        d = Path(args.model_dir)
        pick = lambda pat: str(sorted(d.glob(pat))[0])
        if args.engine == "sherpa-reazon":
            rec = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=pick("encoder*.onnx"), decoder=pick("decoder*.onnx"), joiner=pick("joiner*.onnx"),
                tokens=pick("tokens.txt"), num_threads=args.threads, decoding_method="greedy_search")
        else:
            rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=pick("model*.onnx"), tokens=pick("tokens.txt"), num_threads=args.threads, language="ja", use_itn=True)

        def run(a):
            s = rec.create_stream(); s.accept_waveform(16000, a); rec.decode_stream(s)
            return s.result.text
        return run
    raise SystemExit(f"知らないエンジン：{args.engine}")


def bench(args):
    run = engine(args)
    files = sorted(AUDIO.glob("*.wav"))
    rows = []
    for k, f in enumerate([files[0]] + files):   # 最初の 1 回は温め運転
        a = load(f)
        t0 = time.perf_counter()
        text = run(a, str(f)) if getattr(run, "wants_path", False) else run(a)
        dt = time.perf_counter() - t0
        if k == 0:
            continue
        ref = REFS[f.name]
        rows.append({"file": f.name, "kind": ref["kind"], "sec": len(a) / 16000, "ms": dt * 1000, "cer": cer(ref["text"], text), "hyp": text.strip()})
        print(f"{f.name} {dt * 1000:7.0f}ms  CER {rows[-1]['cer']:.2f}  {text.strip()[:40]}", flush=True)
    ms = sorted(r["ms"] for r in rows)
    res = {
        "machine": socket.gethostname(), "os": f"{platform.system()} {platform.release()}", "cpu": platform.processor() or platform.machine(),
        "label": args.label or f"{args.engine} {args.model or Path(args.model_dir or '').name} {args.device or ''} {args.compute or ''}".strip(),
        "n": len(rows), "ms_median": ms[len(ms) // 2], "ms_p90": ms[int(len(ms) * 0.9) - 1],
        "rtf": sum(r["ms"] for r in rows) / 1000 / sum(r["sec"] for r in rows),
        "cer_script": sum(r["cer"] for r in rows if r["kind"] == "script") / max(1, sum(r["kind"] == "script" for r in rows)),
        "cer_command": sum(r["cer"] for r in rows if r["kind"] == "command") / max(1, sum(r["kind"] == "command" for r in rows)),
        "date": time.strftime("%Y-%m-%d %H:%M"), "rows": rows,
    }
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{res['machine']}.jsonl", "a", encoding="utf-8") as fp:
        fp.write(json.dumps(res, ensure_ascii=False) + "\n")
    table()


def table():
    print(f"\n| 機械 | 方式 | 1発話の中央値 | 90%点 | RTF | CER 台本 | CER 命令 |\n|---|---|---|---|---|---|---|")
    for p in sorted(RESULTS.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            print(f"| {r['machine']} | {r['label']} | {r['ms_median']:.0f}ms | {r['ms_p90']:.0f}ms | {r['rtf']:.2f} | {r['cer_script']:.2f} | {r['cer_command']:.2f} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine")
    ap.add_argument("--model")
    ap.add_argument("--model-dir")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compute", default="int8")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--url", default="http://127.0.0.1:8767")
    ap.add_argument("--label")
    ap.add_argument("--keywords", help="語彙の指定のファイル（openai-http のとき）")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    table() if a.table else bench(a)
