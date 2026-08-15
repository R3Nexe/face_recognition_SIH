import json
import numpy as np

from android_port.export_gallery_cases import build_cases, write_cases


def test_build_cases_is_deterministic():
    a = build_cases(seed=0)
    b = build_cases(seed=0)
    assert a == b


def test_cases_cover_all_three_states():
    doc = build_cases(seed=0)
    states = {c["expected"]["state"] for c in doc["cases"]}
    assert states == {"known", "seen", "unknown"}


def test_every_stored_embedding_is_unit_norm():
    doc = build_cases(seed=0)
    for c in doc["cases"]:
        for person in c["gallery"]:
            for e in person["embeddings"]:
                assert abs(np.linalg.norm(e) - 1.0) < 1e-5


def test_expected_matches_gallery_engine(tmp_path):
    # Reload the written file and re-run the real Gallery: expected must reproduce.
    from gallery import Gallery
    out = tmp_path / "gallery_cases.json"
    write_cases(str(out), seed=0)
    doc = json.loads(out.read_text())
    for c in doc["cases"]:
        g = Gallery(announce_t=doc["announce_t"], enroll_t=doc["enroll_t"])
        for person in c["gallery"]:
            first, *rest = person["embeddings"]
            g.add(person["pid"], person["name"], np.asarray(first, dtype=np.float32),
                  approved=person["approved"])
            for e in rest:
                g.people[person["pid"]].embeddings.append(e)
            g._dirty = True
        state, ppl, score, enrolled = g.observe(np.asarray(c["query"], dtype=np.float32))
        assert state == c["expected"]["state"]
        assert score == c["expected"]["score"]
        assert enrolled == c["expected"]["enrolled"]
