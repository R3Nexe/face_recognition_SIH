# Stage-1 sample faces (input only — not committed as a deliverable)

Drop 5-10 .jpg/.png images here, one clear detectable face each, distinct
filenames (the filename stem becomes the crop label). Identity does not matter
here — these only verify embedder parity.

Generate the golden vectors with:

    uv run python android_port/export_reference.py android_port/sample_faces --out android_port/reference

The deliverables are android_port/reference/crops/*.png + embeddings.json.
These source photos need not be committed.
