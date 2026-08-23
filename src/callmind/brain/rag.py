from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

log = logging.getLogger("callmind.rag")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n and (nxt := text.find(". ", end)) != -1 and nxt - end < 80:
            end = nxt + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class VectorStore:
    """Per-business on-disk vector store. JSON index, npz vectors.

    Simple and dependency-free. Fine for v1 (KBs < 10k chunks)."""

    def __init__(self, business_id: str, base_dir: str) -> None:
        self.business_id = business_id
        self.dir = Path(base_dir) / business_id
        self.dir.mkdir(parents=True, exist_ok=True)
        # 'current' points to the active snapshot directory; readers
        # consult it before consuming index.json/vectors.npz so a
        # half-written snapshot is never observed (CR-NEW-2).
        # index_path / vec_path are convenience properties that resolve
        # through the active snapshot, so existing call sites keep
        # working unchanged.
        self.current_path = self.dir / "current"
        self._chunks: list[dict] = []
        self._vectors: np.ndarray | None = None
        self._generation = self._load_current_generation()
        self._load()

    @property
    def index_path(self) -> Path:
        if not self._generation:
            return self.dir / "index.json"  # legacy root file
        return self._snapshot_dir(self._generation) / "index.json"

    @property
    def vec_path(self) -> Path:
        if not self._generation:
            return self.dir / "vectors.npz"  # legacy root file
        return self._snapshot_dir(self._generation) / "vectors.npz"

    def _load_current_generation(self) -> int:
        if not self.current_path.exists():
            return 0
        try:
            return int(self.current_path.read_text().strip())
        except (ValueError, OSError):
            return 0

    def _save_atomic_current(self, next_gen: int) -> None:
        """Atomically write 'current' so a crash mid-write never leaves
        a partial/empty pointer on disk.

        Path.write_text() truncates then writes — between those steps the
        file is empty, so a process crash there causes _load_current_generation
        to return 0 and the store silently falls back to a stale/legacy view.
        os.replace() is atomic on the same filesystem on POSIX and Windows.
        (CR-3-1)
        """
        fd, tmp_path = tempfile.mkstemp(prefix="current.", dir=str(self.dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(f"{next_gen}\n")
            os.replace(tmp_path, self.current_path)
        except Exception:
            # If the rename fails, clean up the orphan temp file.
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def _snapshot_dir(self, generation: int) -> Path:
        return self.dir / f"snapshot-{generation:06d}"

    def _prune_old_snapshots(self, keep: int = 2) -> None:
        """Drop snapshot dirs beyond the `keep` most recent generations.

        Readers resolve 'current' then load files immediately, so keeping
        the previous generation gives in-flight readers a grace window.
        Best-effort: prune failures never break the publish path.
        """
        cutoff = self._generation - keep
        if cutoff <= 0:
            return
        for snap in self.dir.glob("snapshot-*"):
            try:
                gen = int(snap.name.split("-")[1])
            except (IndexError, ValueError):
                continue
            if gen <= cutoff:
                try:
                    shutil.rmtree(snap)
                except OSError:
                    log.warning("failed to prune stale snapshot %s", snap, exc_info=True)

    def _next_generation(self) -> int:
        # monotonic — we never reuse a snapshot directory.
        return self._generation + 1

    def _load(self) -> None:
        # CR-NEW-2: only consume the snapshot that 'current' points to.
        # Pre-2a5db29 reads used index.json/vectors.npz directly; that
        # path is preserved for backward compatibility but new writes
        # always go through snapshots/.
        gen = self._load_current_generation()
        if gen:
            snap = self._snapshot_dir(gen)
            idx = snap / "index.json"
            vec = snap / "vectors.npz"
            if idx.exists():
                with idx.open("r", encoding="utf-8") as f:
                    self._chunks = json.load(f)
            if vec.exists():
                self._vectors = np.load(vec)["v"]
            return
        # Legacy load path: read the root files directly if 'current' is missing.
        if self.index_path.exists():
            with self.index_path.open("r", encoding="utf-8") as f:
                self._chunks = json.load(f)
        if self.vec_path.exists():
            self._vectors = np.load(self.vec_path)["v"]

    def save(self) -> None:
        # Legacy save path (not atomic). New code should call save_atomic.
        with self.index_path.open("w", encoding="utf-8") as f:
            json.dump(self._chunks, f, ensure_ascii=False, indent=2)
        if self._vectors is not None and self._vectors.size:
            np.savez_compressed(self.vec_path, v=self._vectors)
        elif self.vec_path.exists():
            self.vec_path.unlink()

    def save_atomic(self) -> None:
        """Publish both index.json and vectors.npz as a single atomic unit.

        Writes the next snapshot to a fresh directory, then atomically
        renames a 'current' pointer so readers see either the old full
        snapshot or the new full snapshot — never a half-written mix.
        (CR-NEW-2)
        """
        next_gen = self._next_generation()
        snap = self._snapshot_dir(next_gen)
        snap.mkdir(parents=True, exist_ok=True)
        idx = snap / "index.json"
        vec = snap / "vectors.npz"
        # 1. Write both files in the snapshot directory.
        with idx.open("w", encoding="utf-8") as f:
            json.dump(self._chunks, f, ensure_ascii=False, indent=2)
        if self._vectors is not None and self._vectors.size:
            np.savez_compressed(vec, v=self._vectors)
        else:
            # Empty snapshot: ensure no vectors file.
            if vec.exists():
                vec.unlink()
        # 2. Atomically repoint 'current' to this generation. Readers
        # observe either the old generation (fully consistent) or the
        # new one (also fully consistent). No partial state.
        self._save_atomic_current(next_gen)
        self._generation = next_gen
        self._prune_old_snapshots()

    def clear_atomic(self) -> None:
        """Atomically mark the store as empty.

        Equivalent to a snapshot with zero chunks and no vectors. Bumps
        the generation so any in-flight readers holding the old snapshot
        are unaffected. Also clears in-memory state so subsequent is_empty()
        reflects the published state. (CR-NEW-2)
        """
        next_gen = self._next_generation()
        snap = self._snapshot_dir(next_gen)
        snap.mkdir(parents=True, exist_ok=True)
        idx = snap / "index.json"
        idx.write_text("[]", encoding="utf-8")
        self._save_atomic_current(next_gen)
        self._generation = next_gen
        self._prune_old_snapshots()
        # Clear in-memory state so is_empty() matches what's on disk.
        self._chunks = []
        self._vectors = None

    def reset(self) -> None:
        """Drop all in-memory chunks and vectors; on-disk index untouched."""
        self._chunks = []
        self._vectors = None

    def is_empty(self) -> bool:
        return len(self._chunks) == 0

    def add(self, chunks: list[str], vectors: list[list[float]], source: str = "") -> None:
        if not chunks:
            return
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(chunks):
            raise ValueError("vectors must align with chunks")
        start_id = len(self._chunks)
        for i, ch in enumerate(chunks):
            self._chunks.append({"id": start_id + i, "text": ch, "source": source})
        if self._vectors is None:
            self._vectors = arr
        else:
            self._vectors = np.vstack([self._vectors, arr])

    def search(self, query_vec: list[float], top_k: int = 3) -> list[tuple[str, float, str]]:
        if self._vectors is None or not self._chunks:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return []
        row_norms = np.linalg.norm(self._vectors, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = (self._vectors @ q) / (row_norms * q_norm + 1e-12)
        scores = np.where(np.isfinite(scores), scores, -np.inf)
        # Drop rows whose stored vector is itself zero (no signal to match).
        scores = np.where(row_norms > 0, scores, -np.inf)
        order = np.argsort(-scores)
        out: list[tuple[str, float, str]] = []
        for i in order:
            if scores[i] == -np.inf:
                continue
            if len(out) >= top_k:
                break
            out.append(
                (
                    self._chunks[i]["text"],
                    float(scores[i]),
                    self._chunks[i].get("source", ""),
                )
            )
        return out