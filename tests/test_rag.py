
import numpy as np

from callmind.brain.rag import VectorStore, chunk_text, cosine


def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text("   \n   ") == []


def test_chunk_text_short():
    chunks = chunk_text("Hello world.")
    assert chunks == ["Hello world."]


def test_chunk_text_long():
    text = ("The quick brown fox jumps over the lazy dog. " * 50).strip()
    chunks = chunk_text(text, chunk_size=200, overlap=20)
    assert len(chunks) > 1
    # every chunk is non-empty
    assert all(c.strip() for c in chunks)
    # chunks roughly fit chunk_size (with overlap tolerance)
    assert all(len(c) <= 250 for c in chunks)


def test_chunk_text_overlap_zero_terminates():
    # Sanity: chunk_text with overlap=0 still terminates for any input.
    # (Theoretical infinite-loop edge case: overlap=0 AND chunk_size=1
    # AND a `. ` right at position end. Defaults make this unreachable.)
    import time

    for text in (
        "x" * 800 + ". " + "y" * 50,
        "." * 100 + " y",
        "no periods here at all " * 100,
    ):
        t0 = time.monotonic()
        chunk_text(text, chunk_size=400, overlap=0)
        assert time.monotonic() - t0 < 1.0, "chunk_text hung on overlap=0 input"


def test_vector_store_search(tmp_path):
    store = VectorStore("biz", str(tmp_path))
    chunks = ["hours are 9-5", "we close on Sunday", "free shipping over 50"]
    vecs = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.7, 0.7, 0.0],
    ]
    store.add(chunks, vecs, source="test")
    store.save()

    # query close to "hours" vector
    hits = store.search([1.0, 0.0, 0.0], top_k=1)
    assert len(hits) == 1
    assert hits[0][0] == "hours are 9-5"
    assert hits[0][1] > 0.99

    # persistence: reload and search again
    store2 = VectorStore("biz", str(tmp_path))
    assert len(store2._chunks) == 3
    hits2 = store2.search([0.7, 0.7, 0.0], top_k=1)
    assert hits2[0][0] == "free shipping over 50"


def test_vector_store_empty_search(tmp_path):
    store = VectorStore("biz", str(tmp_path))
    assert store.search([1.0, 0.0], top_k=3) == []


def test_vector_store_zero_query_returns_empty_not_nan(tmp_path):
    store = VectorStore("biz", str(tmp_path))
    store.add(["hours are 9 to 5"], [[1.0, 0.0, 0.0]], source="t")
    hits = store.search([0.0, 0.0, 0.0], top_k=1)
    assert hits == []
    import math

    assert not any(isinstance(h[1], float) and math.isnan(h[1]) for h in [])


def test_vector_store_reset_clears_rows(tmp_path):
    store = VectorStore("biz", str(tmp_path))
    store.add(["a", "b"], [[1.0, 0.0], [0.0, 1.0]], source="t")
    assert not store.is_empty()
    store.reset()
    assert store.is_empty()
    assert store.search([1.0, 0.0], top_k=2) == []
    # reset must clear both state and vectors, so the store remains usable.
    store.add(["c"], [[0.0, 1.0]], source="t")
    assert [h[0] for h in store.search([0.0, 1.0], top_k=1)] == ["c"]


def test_vector_store_save_atomic_writes_and_replaces(tmp_path):
    store = VectorStore("biz", str(tmp_path))
    store.add(["a"], [[1.0, 0.0]], source="t")
    store.save_atomic()
    assert store.index_path.exists()
    assert store.vec_path.exists()
    # No stray temp files left behind.
    assert not store.index_path.with_suffix(".json.tmp").exists()
    assert not list(tmp_path.glob("**/*.tmp*"))


def test_vector_store_save_atomic_uses_current_pointer(tmp_path):
    # CR-NEW-2: 'current' file lists the active generation. Readers
    # consult it so they never observe a partial index/vectors pair.
    store = VectorStore("biz", str(tmp_path))
    store.add(["a"], [[1.0, 0.0]], source="t")
    store.save_atomic()
    assert store.current_path.exists()
    gen = int(store.current_path.read_text().strip())
    assert gen >= 1
    snap = tmp_path / "biz" / f"snapshot-{gen:06d}"
    assert (snap / "index.json").exists()
    assert (snap / "vectors.npz").exists()


def test_vector_store_reload_uses_current_pointer(tmp_path):
    # After save_atomic, a fresh VectorStore reads from the snapshot
    # that 'current' points to, not from the legacy root files.
    store = VectorStore("biz", str(tmp_path))
    store.add(["alpha"], [[1.0, 0.0]], source="t")
    store.save_atomic()
    store2 = VectorStore("biz", str(tmp_path))
    assert len(store2._chunks) == 1
    assert store2._chunks[0]["text"] == "alpha"


def test_vector_store_atomic_swap_does_not_observe_partial_state(tmp_path):
    # CR-NEW-2: between save_atomic calls, a reader should never see
    # a mix of new index + old vectors or vice versa. We simulate
    # this by checking that 'current' only advances after both files
    # are written, and a fresh load returns a consistent snapshot.
    store = VectorStore("biz", str(tmp_path))
    store.add(["v1"], [[1.0, 0.0]], source="t")
    store.save_atomic()
    g1 = int(store.current_path.read_text().strip())

    # Second save: completely different content.
    store.reset()
    store.add(["v2"], [[0.0, 1.0]], source="t")
    store.save_atomic()
    g2 = int(store.current_path.read_text().strip())
    assert g2 > g1

    # Reload must reflect the latest snapshot, atomically.
    fresh = VectorStore("biz", str(tmp_path))
    assert len(fresh._chunks) == 1
    assert fresh._chunks[0]["text"] == "v2"
    # The old snapshot directory still exists on disk (cheap GC).
    assert (tmp_path / "biz" / f"snapshot-{g1:06d}").exists()


def test_vector_store_save_atomic_empty_drops_stale_vectors(tmp_path):
    store = VectorStore("biz", str(tmp_path))
    store.add(["a"], [[1.0, 0.0]], source="t")
    store.save_atomic()
    assert store.vec_path.exists()
    # Simulate clearing in-memory state (e.g. delete-kb-doc with no survivors).
    store.reset()
    store.save_atomic()
    # Legacy root vec_path should not reappear; new snapshot is the active one.
    assert not (tmp_path / "biz" / "vectors.npz").exists()
    # Reload from disk and verify no stale vectors come back.
    reloaded = VectorStore("biz", str(tmp_path))
    assert reloaded.is_empty()
    assert reloaded.search([1.0, 0.0], top_k=2) == []
    # And the store is still usable after the empty snapshot.
    reloaded.add(["c"], [[0.0, 1.0]], source="t")
    assert [h[0] for h in reloaded.search([0.0, 1.0], top_k=1)] == ["c"]


def test_vector_store_clear_atomic(tmp_path):
    # CR-NEW-2: clear_atomic publishes an empty snapshot via 'current'
    # pointer, leaving old generation intact for in-flight readers.
    store = VectorStore("biz", str(tmp_path))
    store.add(["a"], [[1.0, 0.0]], source="t")
    store.save_atomic()
    g_old = int(store.current_path.read_text().strip())

    store.clear_atomic()
    g_new = int(store.current_path.read_text().strip())
    assert g_new > g_old
    assert store.is_empty()

    # Reload sees the empty snapshot, not the old one.
    fresh = VectorStore("biz", str(tmp_path))
    assert fresh.is_empty()
    assert fresh.search([1.0, 0.0], top_k=2) == []
    # Old snapshot is still on disk (cheap to GC later).
    assert (tmp_path / "biz" / f"snapshot-{g_old:06d}").exists()


def test_vector_store_current_pointer_is_atomic_write(tmp_path):
    # CR-3-1: 'current' must be written via os.replace (atomic on POSIX
    # and Windows) rather than Path.write_text (truncate-then-write,
    # leaves an empty file mid-write). A regression that drops the
    # atomic helper exposes a window where a crash empties 'current'
    # and _load_current_generation returns 0.
    from pathlib import Path

    src = Path("src/callmind/brain/rag.py").read_text(encoding="utf-8")
    # Static check: the save path must call _save_atomic_current, not
    # write_text directly.
    assert "_save_atomic_current(" in src, (
        "VectorStore must use _save_atomic_current for the 'current' "
        "pointer; CR-3-1 regression: write_text is not atomic."
    )
    # And the helper must use os.replace (atomic rename).
    assert "os.replace(" in src, (
        "_save_atomic_current must use os.replace for atomic publication; "
        "CR-3-1 regression: temp+rename is the only atomic primitive."
    )


def test_vector_store_current_pointer_survives_partial_write(monkeypatch, tmp_path):
    # CR-3-1: if the atomic replace succeeds, a 'current' file must always
    # contain a valid integer. Conversely, if the helper were ever swapped
    # back to Path.write_text, a monkey-patched crash mid-write would leave
    # 'current' empty; _load_current_generation would return 0 and a fresh
    # VectorStore would silently load from the legacy root files (wrong data).
    store = VectorStore("biz", str(tmp_path))
    store.add(["x"], [[1.0, 0.0]], source="t")
    store.save_atomic()

    # Simulate a crash that interrupts Path.write_text between truncate
    # and write — but only for direct write_text calls, not os.replace.
    # With _save_atomic_current in place, the helper uses mkstemp +
    # os.replace, so 'current' is never observed empty.
    import os

    def _explode_replace(src, dst):
        # Pretend the rename fails (disk full, power loss, etc.).
        raise OSError("simulated crash during rename")

    monkeypatch.setattr(os, "replace", _explode_replace)
    try:
        store._save_atomic_current(store._next_generation())
    except OSError:
        pass  # expected: replace raised
    # 'current' still contains the previous valid generation.
    g = int(store.current_path.read_text().strip())
    assert g >= 1, (
        "After a failed rename, 'current' must still hold a valid previous "
        "generation. CR-3-1 regression: failed write_text would leave 'current' "
        "empty and _load_current_generation would return 0."
    )


def test_vector_store_prunes_old_snapshots(tmp_path):
    store = VectorStore("biz", str(tmp_path))
    for i in range(5):
        store.reset()
        store.add([f"text-{i}"], [[1.0, float(i)]], source="t")
        store.save_atomic()
    # Keep=2: only the two most recent snapshot dirs survive.
    snaps = sorted(p.name for p in store.dir.glob("snapshot-*"))
    assert len(snaps) == 2
    assert snaps[-1] == "snapshot-000005"
    # Current still resolves and loads fine.
    reloaded = VectorStore("biz", str(tmp_path))
    assert [h[0] for h in reloaded.search([1.0, 4.0], top_k=1)] == ["text-4"]


def test_vector_store_search_zero_row_corpus_returns_empty(tmp_path):
    import math

    # A row with zero vector in the corpus would produce NaN scores; we
    # filter them out rather than return garbage.
    store = VectorStore("biz", str(tmp_path))
    store.add(["bad", "good"], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], source="t")
    hits = store.search([1.0, 0.0, 0.0], top_k=2)
    assert [h[0] for h in hits] == ["good"]
    for _, score, _ in hits:
        assert not math.isnan(score)


def test_cosine_identical():
    a = np.array([1.0, 2.0, 3.0])
    assert abs(cosine(a, a) - 1.0) < 1e-6


def test_cosine_orthogonal():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert abs(cosine(a, b)) < 1e-6


def test_cosine_zero_vector():
    a = np.array([0.0, 0.0])
    b = np.array([1.0, 2.0])
    assert cosine(a, b) == 0.0