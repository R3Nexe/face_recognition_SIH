# Model artifact

- `w600k_mbf.onnx` — the recognition (embedding) model from InsightFace
  `buffalo_s`, copied verbatim from `~/.insightface/models/buffalo_s/`.
- Input: 112×112×3 RGB, `(px − 127.5) / 127.5`, NCHW float32, shape (1,3,112,112).
- Output: 512-d embedding; **L2-normalize before use** (cosine = dot product).
- Android runs this file **unchanged** via ONNX Runtime Mobile. Do not convert.
- Detection/alignment (SCRFD `det_500m.onnx`) is NOT shipped — the phone owns
  detect+align and must reproduce the ArcFace 5-point alignment (see CONTRACT.md).
