import numpy as np
import pytest

from gallery import Gallery, MAX_EMB


def unit(i, dim=8):
    """Deterministic i-th standard basis vector (already L2-normalized)."""
    v = np.zeros(dim, dtype=np.float32)
    v[i] = 1.0
    return v


def test_empty_gallery_is_unknown():
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    state, person, score = g.match(unit(0))
    assert state == "unknown"
    assert person is None
    assert score == 0.0


def test_approved_match_is_known():
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    g.add("p1", "Alice", unit(0), approved=True)
    state, person, score = g.match(unit(0))
    assert state == "known"
    assert person.name == "Alice"
    assert score == pytest.approx(1.0)


def test_unapproved_match_is_seen_never_named():
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    g.add("p1", "Bob", unit(0), approved=False)
    state, person, score = g.match(unit(0))
    assert state == "seen"
    assert person.pid == "p1"  # matched, but caller must not announce the name


def test_orthogonal_query_is_unknown():
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    g.add("p1", "Alice", unit(0), approved=True)
    state, person, score = g.match(unit(1))
    assert state == "unknown"
    assert score == pytest.approx(0.0)


def test_observe_does_not_enroll_below_enroll_t():
    # score lands between announce_t and enroll_t: matched, not enrolled.
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    g.add("p1", "Alice", unit(0), approved=True)
    # a query at cos = 0.5 with the stored vector
    q = np.array([0.5, np.sqrt(0.75), 0, 0, 0, 0, 0, 0], dtype=np.float32)
    state, person, score, enrolled = g.observe(q)
    assert score == pytest.approx(0.5, abs=1e-4)
    assert enrolled is False
    assert len(person.embeddings) == 1


def test_observe_enrolls_when_confident():
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    g.add("p1", "Alice", unit(0), approved=True)
    # exact match, score 1.0 >= enroll_t -> appends the query embedding
    state, person, score, enrolled = g.observe(unit(0))
    assert enrolled is True
    assert len(person.embeddings) == 2


def test_observe_stops_enrolling_at_max_emb():
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    g.add("p1", "Alice", unit(0), approved=True)
    # starts at 1 embedding; confident observes append until MAX_EMB reached
    for _ in range(MAX_EMB + 3):
        g.observe(unit(0))
    assert len(g.people["p1"].embeddings) == MAX_EMB


def test_person_score_is_best_of_their_embeddings():
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    g.add("p1", "Alice", unit(0), approved=True)
    g.people["p1"].embeddings.append(unit(1).tolist())
    g._dirty = True
    # query aligned with the second embedding -> best score wins
    state, person, score = g.match(unit(1))
    assert state == "known"
    assert score == pytest.approx(1.0)
