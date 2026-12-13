# ONNX の decoder の速さを、スレッド数・実行の口（EP）で比べる。どの演算に時間がかかっているか（プロファイル）も見る
import json, os, sys, time, glob, collections
import numpy as np, onnxruntime as ort
sys.path.insert(0, os.path.dirname(__file__))
import d1np
mode = sys.argv[1] if len(sys.argv) > 1 else "threads"
rng = np.random.default_rng(0)
clip = (rng.standard_normal(16000 * 6) * 0.05).astype(np.float32)
texts = ["わらの家は、1 日・千円。", "木の家は、3 日・5 千円。", "れんがの家は、10 日・2 万円。", "三匹は、違う材料で家を建てました。"]
def run(e, n=3):
    e.noul([clip], texts)
    ts = []
    for _ in range(n):
        t0 = time.time(); e.noul([clip], texts); ts.append(time.time() - t0)
    return np.median(ts), dict(e.last_timing)
if mode == "threads":
    for th in (0, 4, 8, 10):
        e = d1np.D1Onnx.__new__(d1np.D1Onnx)
        so = ort.SessionOptions(); so.intra_op_num_threads = th; so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        e.tok, e.cal, e.mel, e.set_size, e.lead = d1np.Tok(d1np.REPO), d1np.Calibration.load(d1np.REPO / "calibration.json"), d1np.LogMel(), 16, "<think></think>"
        e.audio_id = e.tok.convert_tokens_to_ids("<|audio|>")
        e.audio = ort.InferenceSession(str(d1np.REPO / "onnx/audio_encoder.onnx"), so, providers=["CPUExecutionProvider"])
        e.dec = ort.InferenceSession(str(d1np.REPO / "onnx/decoder_q4.onnx"), so, providers=["CPUExecutionProvider"])
        t, tm = run(e)
        print(f"threads={th or 'default'} 合計 {t*1000:.0f}ms decoder {tm['decoder']*1000:.0f}ms audio {tm['audio']*1000:.0f}ms tokens {tm['tokens']}", flush=True)
elif mode == "profile":
    so = ort.SessionOptions(); so.enable_profiling = True; so.profile_file_prefix = "/tmp/d1prof"
    e = d1np.D1Onnx.__new__(d1np.D1Onnx)
    e.tok, e.cal, e.mel, e.set_size, e.lead = d1np.Tok(d1np.REPO), d1np.Calibration.load(d1np.REPO / "calibration.json"), d1np.LogMel(), 16, "<think></think>"
    e.audio_id = e.tok.convert_tokens_to_ids("<|audio|>")
    e.audio = ort.InferenceSession(str(d1np.REPO / "onnx/audio_encoder.onnx"), providers=["CPUExecutionProvider"])
    e.dec = ort.InferenceSession(str(d1np.REPO / "onnx/decoder_q4.onnx"), so, providers=["CPUExecutionProvider"])
    run(e, 1)
    f = e.dec.end_profiling()
    ev = json.load(open(f)); agg = collections.Counter()
    for x in ev:
        if x.get("cat") == "Node": agg[x["args"].get("op_name")] += x["dur"]
    tot = sum(agg.values())
    for op, d in agg.most_common(12): print(f"{op:28s} {d/1000:8.1f}ms {d/tot:5.1%}")
    os.remove(f)
if mode == "coreml":
    t0 = time.time()
    e = d1np.D1Onnx(providers=["CoreMLExecutionProvider", "CPUExecutionProvider"])
    print(f"読み込み {time.time()-t0:.1f}s providers dec={e.dec.get_providers()} audio={e.audio.get_providers()}", flush=True)
    t, tm = run(e)
    print(f"coreml 合計 {t*1000:.0f}ms decoder {tm['decoder']*1000:.0f}ms audio {tm['audio']*1000:.0f}ms tokens {tm['tokens']}")
if mode == "cpu1":
    e = d1np.D1Onnx()
    t, tm = run(e, 5)
    print(f"cpu 合計 {t*1000:.0f}ms decoder {tm['decoder']*1000:.0f}ms audio {tm['audio']*1000:.0f}ms tokens {tm['tokens']}")
