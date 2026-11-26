"""On-disk dataset format and parallel generation.

A dataset is one uncompressed ``.npz`` file:

* ``images``    uint8  (N, H, W)
* ``boxes``     float32 (M, 4)   xyxy, all objects of all images concatenated
* ``labels``    int64  (M,)
* ``image_idx`` int64  (M,)      which image each box belongs to
* ``meta``      json string      domain config, seed, version

Scene ``i`` is rendered from ``SeedSequence([seed, i])``, so the content does
not depend on worker count or chunking.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import CLASSES, __version__
from .synth import DomainConfig, get_domain, render_index


@dataclass
class Dataset:
    images: np.ndarray
    boxes: list[np.ndarray]
    labels: list[np.ndarray]
    meta: dict

    def __len__(self) -> int:
        return len(self.images)

    def subset(self, idx: np.ndarray | list[int]) -> Dataset:
        idx = np.asarray(idx, dtype=np.int64)
        return Dataset(
            self.images[idx],
            [self.boxes[i] for i in idx],
            [self.labels[i] for i in idx],
            dict(self.meta, subset=len(idx)),
        )

    def num_objects(self) -> int:
        return int(sum(len(b) for b in self.boxes))


def _render_chunk(args: tuple[dict, int, list[int]]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    cfg_dict, seed, indices = args
    cfg = DomainConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg_dict.items()})
    out = []
    for i in indices:
        sc = render_index(cfg, seed, i)
        out.append((sc.image, sc.boxes, sc.labels))
    return out


def generate(
    domain: str | DomainConfig,
    n: int,
    seed: int,
    workers: int | None = None,
    image_size: int | None = None,
) -> Dataset:
    cfg = get_domain(domain, image_size) if isinstance(domain, str) else domain
    workers = workers or max(1, min(16, (os.cpu_count() or 2) - 2))
    chunk = max(1, min(256, n // (workers * 4) or 1))
    jobs = [(cfg.to_dict(), seed, list(range(s, min(n, s + chunk)))) for s in range(0, n, chunk)]
    results: list = []
    if workers == 1 or n <= chunk:
        for j in jobs:
            results.extend(_render_chunk(j))
    else:
        with ProcessPoolExecutor(workers) as ex:
            for r in ex.map(_render_chunk, jobs):
                results.extend(r)
    images = np.stack([r[0] for r in results])
    meta = {"domain": cfg.to_dict(), "seed": seed, "n": n, "classes": list(CLASSES), "version": __version__}
    return Dataset(images, [r[1] for r in results], [r[2] for r in results], meta)


def save(ds: Dataset, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = [len(b) for b in ds.boxes]
    np.savez(
        path,
        images=ds.images,
        boxes=np.concatenate(ds.boxes).astype(np.float32) if sum(counts) else np.zeros((0, 4), np.float32),
        labels=np.concatenate(ds.labels).astype(np.int64) if sum(counts) else np.zeros((0,), np.int64),
        image_idx=np.repeat(np.arange(len(ds.images)), counts).astype(np.int64),
        meta=np.array(json.dumps(ds.meta)),
    )


def load(path: str | Path) -> Dataset:
    with np.load(path, allow_pickle=False) as z:
        images = z["images"]
        boxes, labels, idx = z["boxes"], z["labels"], z["image_idx"]
        meta = json.loads(str(z["meta"]))
    order = np.argsort(idx, kind="stable")
    boxes, labels, idx = boxes[order], labels[order], idx[order]
    splits = np.searchsorted(idx, np.arange(1, len(images)))
    return Dataset(images, np.split(boxes, splits), np.split(labels, splits), meta)
