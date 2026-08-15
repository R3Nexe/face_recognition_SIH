"""Print the recognition model's actual preprocessing constants.

    python android_port/verify_constants.py
"""
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))
rec = app.models["recognition"]
print("input_size :", rec.input_size)
print("input_mean :", rec.input_mean)
print("input_std  :", rec.input_std)
print("output_shape:", rec.output_shape)
