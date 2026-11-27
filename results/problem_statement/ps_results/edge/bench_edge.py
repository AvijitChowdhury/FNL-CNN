# Run on the edge board (e.g. Raspberry Pi 4/5):  pip install onnxruntime numpy ;  python bench_edge.py
import glob, time, numpy as np, onnxruntime as ort
for f in sorted(glob.glob('*.onnx')):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; s = ort.InferenceSession(f, so, providers=['CPUExecutionProvider'])
    x = np.random.randn(*[d if isinstance(d, int) else 1 for d in s.get_inputs()[0].shape]).astype(np.float32) * 10 - 40
    for _ in range(5): s.run(None, {'x': x})
    t = time.perf_counter(); n = 50
    for _ in range(n): s.run(None, {'x': x})
    print(f'{f:<32} {(time.perf_counter() - t) / n * 1e3:7.2f} ms per 10-s clip (1 thread)')
