"""Observation history for the downsampled collision surface.

A collision point stays fixed as a 3 mm sampling bin is revisited. The
newest observation time belongs to the bin, not necessarily to that point.
Keep every distinct sampled coordinate until the surface is disproved.
A later observation can refresh only that exact coordinate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SurfaceSamples:
    """Ragged samples with row numbers local to the caller's selected bins."""

    count: int
    row: np.ndarray
    xyz: np.ndarray
    step: np.ndarray

    def all(self, accepted):
        """Every witness of a bin must pass before exempting or retiring it."""
        return np.bincount(self.row[~accepted], minlength=self.count) == 0

    def unique_matches(self, index, size, *, eligible=None):
        """Repeats within a bin are one match. Competing bins are ambiguous."""
        idx, row = index, self.row
        if eligible is not None:
            idx, row = idx[eligible], row[eligible]
        low = np.full(size, self.count, np.intp)
        high = np.full(size, -1, np.intp)
        np.minimum.at(low, idx, row)
        np.maximum.at(high, idx, row)
        return (low[index] == self.row) & (high[index] == self.row)


@dataclass(frozen=True)
class SurfaceHistory:
    first: np.ndarray
    last: np.ndarray
    row: np.ndarray
    xyz: np.ndarray
    step: np.ndarray

    @classmethod
    def exposure(cls, points, step):
        stamps = np.full(len(points), step, np.int32)
        return cls(stamps, stamps, np.arange(len(points)), points, stamps)

    @classmethod
    def combine(cls, chunks):
        if len(chunks) == 1:
            return chunks[0]
        offsets = np.cumsum([0] + [len(chunk.first) for chunk in chunks[:-1]])
        return cls(np.concatenate([chunk.first for chunk in chunks]),
                   np.concatenate([chunk.last for chunk in chunks]),
                   np.concatenate([chunk.row + offset for chunk, offset in zip(chunks, offsets)]),
                   np.concatenate([chunk.xyz for chunk in chunks]),
                   np.concatenate([chunk.step for chunk in chunks]))

    def retain(self, keep):
        valid = keep[self.row]
        rows = np.cumsum(keep)[self.row[valid]] - 1
        return SurfaceHistory(self.first[keep], self.last[keep], rows, self.xyz[valid], self.step[valid])

    def merge(self, groups, selected, group_count):
        """Fuse only within a (sampling bin, occupancy cell) pair."""
        first = np.full(group_count, np.iinfo(np.int32).max, np.int32)
        last = np.full(group_count, np.iinfo(np.int32).min, np.int32)
        np.minimum.at(first, groups, self.first)
        np.maximum.at(last, groups, self.last)
        destination = np.full(group_count, -1, np.intp)
        destination[selected] = np.arange(len(selected))
        row = destination[groups[self.row]]
        valid = row >= 0
        row, xyz, step = row[valid], self.xyz[valid], self.step[valid]
        # Coalesce repeated rays without discarding other positions in the
        # same bin. Keep the newest time even for out-of-order integration.
        if len(row) > len(selected):
            multi = np.flatnonzero(np.bincount(row)[row] > 1)
            order = multi[np.lexsort((step[multi], *xyz[multi].T, row[multi]))]
            duplicate = (np.diff(row[order]) == 0) & np.all(np.diff(xyz[order], axis=0) == 0, axis=1)
            if duplicate.any():
                keep = np.ones(len(row), bool)
                keep[order[:-1][duplicate]] = False
                row, xyz, step = row[keep], xyz[keep], step[keep]
        return SurfaceHistory(first[selected], last[selected], row, xyz, step)

    def samples(self, indices):
        """Return the actual observations in the selected collision bins."""
        lookup = np.full(len(self.first), -1, np.intp)
        lookup[indices] = np.arange(len(indices))
        local = lookup[self.row]
        take = local >= 0
        return SurfaceSamples(len(indices), local[take], self.xyz[take], self.step[take])
