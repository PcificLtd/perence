import math
from collections import deque
from dataclasses import dataclass, field
from itertools import count
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .layout import proposal_shape
from .model import History, Step
from .output import Ranking

EOS = (1, 50, 106)


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0
    top_p: float = 1

    def __post_init__(self):
        if (
            not math.isfinite(self.temperature)
            or self.temperature < 0
            or not 0 < self.top_p <= 1
        ):
            raise ValueError("invalid temperature or top_p")


def sample(values, indices, settings, rng):
    if not np.isfinite(values).all():
        raise FloatingPointError("nonfinite logits")
    if settings.temperature == 0:
        return int(indices[0])
    prob = np.exp((values.astype(np.float64) - values[0]) / settings.temperature)
    end = 1 + np.searchsorted(np.cumsum(prob), settings.top_p * prob.sum())
    prob = prob[:end]
    return int(rng.choice(indices[:end], p=prob / prob.sum()))


@jax.jit
def _best(logits):
    if isinstance(logits, Ranking):
        peaks = jnp.max(logits.scores, axis=-1)
        ids = jnp.where(
            logits.scores == peaks[:, None], logits.ids, jnp.iinfo(jnp.int32).max
        )
        return jnp.min(ids, axis=-1), peaks
    return jnp.argmax(logits, axis=-1), jnp.max(logits, axis=-1)


def greedy(logits, n):
    if not n:
        return []
    if isinstance(logits, Ranking) and isinstance(logits.scores, np.ndarray):
        peaks = logits.scores.max(axis=1)
        ids = np.where(
            logits.scores == peaks[:, None], logits.ids, np.iinfo(np.int32).max
        ).min(axis=1)
    else:
        ids, peaks = jax.device_get(_best(logits))
    if not np.isfinite(peaks[:n]).all():
        raise FloatingPointError("nonfinite logits")
    return ids[:n].tolist()


class Image(NamedTuple):
    start: int
    rows: np.ndarray

    @property
    def end(self):
        return self.start + len(self.rows)


@dataclass(eq=False)
class Job:
    id: int
    prompt: tuple[int, ...]
    limit: int
    scope: str | None
    images: tuple[Image, ...]
    generated: list[int] = field(default_factory=list)
    cursor: int = 0
    cached: int = 0
    reason: str | None = None
    hidden: np.ndarray | None = None
    accepted: int = 0
    rejected: int = 0

    @property
    def end(self):
        return len(self.prompt) + len(self.generated)

    def tokens(self, start, end):
        return self.prompt[start:end] + tuple(
            self.generated[
                max(0, start - len(self.prompt)) : max(0, end - len(self.prompt))
            ]
        )

    def chunk_end(self, budget, allow_extension):
        end = min(self.end, self.cursor + budget)
        for im in self.images:
            if im.start < end < im.end:
                return (
                    im.end if allow_extension and self.cursor == im.start else im.start
                )
        return end


class Batch(NamedTuple):
    step: Step
    outputs: list[Job]
    patches: list[tuple[int, np.ndarray]]
    lookahead: int = 0
    moves: tuple[np.ndarray | None, np.ndarray | None] = (None, None)


class Pool:
    def __init__(self, capacity, window=None, resident=None):
        self.owners = np.full(capacity, -1, np.int32)
        self.positions = np.full(capacity, -1, np.int32)
        self.window = window
        self.base = resident or capacity
        self.page = min(self.base, 4096)
        self.used = 0

    def trim(self):
        if self.used and self.owners[self.used - 1] < 0:
            live = np.flatnonzero(self.owners[: self.used] >= 0)
            self.used = int(live[-1]) + 1 if len(live) else 0

    def release(self, uid):
        owners = self.owners[: self.used]
        owners[owners == uid] = -1
        self.trim()

    def rollback(self, job, keep):
        owners = self.owners[: self.used]
        positions = self.positions[: self.used]
        discard = positions >= job.cursor
        if self.window:
            discard |= positions < job.cursor - self.window - keep
        owners[(owners == job.id) & discard] = -1
        self.trim()

    def transfer(self, uid, job):
        owners = self.owners[: self.used]
        old = owners == uid
        owners[old] = np.where(
            self.positions[: self.used][old] < job.cached, job.id, -1
        )
        self.trim()

    def make_room(self, window):
        resident = self.owners[: self.base]
        free = np.flatnonzero(resident < 0)
        n = min(window, len(free))
        if not np.any(resident[:n] >= 0):
            return None
        live = np.flatnonzero(resident >= 0)
        order = np.concatenate((free[:n], live, free[n:])).astype(np.int32)
        resident[:] = resident[order]
        self.positions[: self.base] = self.positions[order]
        if self.used <= self.base:
            self.used = n + len(live)
        return order

    def assign(self, owners, positions, cuts, reserve=0):
        beyond = max(0, self.used + reserve - self.base)
        n = self.base + ((beyond + self.page - 1) // self.page) * self.page
        old_owners = self.owners[:n].copy()
        old_positions = self.positions[:n].copy()
        need = owners >= 0
        if self.window:
            for uid, end, keep in cuts:
                if end > keep:
                    self.owners[
                        (self.owners == uid) & (self.positions < end - keep)
                    ] = -1
                    need &= (owners != uid) | (positions >= end - keep)
        count = np.count_nonzero(need)
        free = np.flatnonzero(self.owners[: self.used + count] < 0)[:count]
        if len(free) != count:
            raise MemoryError("cache capacity invariant")
        if count:
            self.used = max(self.used, int(free[-1]) + 1)
        self.owners[free] = owners[need]
        self.positions[free] = positions[need]
        write = np.full(len(owners), len(self.owners), np.int32)
        write[need] = free
        return History(old_owners, old_positions, write)


def bucket(n, verify=False):
    if n <= 1:
        return n
    if n <= 8:
        return 8
    if n <= 32:
        return 32
    if verify and n <= 64:
        return 64
    return ((n + 127) // 128) * 128


class Scheduler:
    def __init__(
        self, layout, chunk=128, concurrency=32, retain=0, prefill=None, draft=0
    ):
        if not 0 <= draft <= 7:
            raise ValueError("draft depth must be between 0 and 7")
        self.draft = draft
        self.prefill = chunk if prefill is None else prefill
        if (
            chunk < concurrency
            or concurrency <= 0
            or retain < 0
            or self.prefill < chunk
            or layout.local < min(layout.model.window, layout.extent)
        ):
            raise ValueError("chunk, concurrency or local cache too small")
        self.layout = layout
        self.local = Pool(layout.local, layout.model.window)
        self.full = Pool(layout.extent, resident=layout.full)
        self.retain = retain
        self.chunk = chunk
        self.concurrency = concurrency
        self.waiting = deque()
        self.active = {}
        self.parked = {}
        self.delivering = set()
        self.preemptions = 0
        self.ids = count()
        self.pending = None

    def __bool__(self):
        return bool(self.waiting or self.active)

    def submit(self, tokens, limit, scope=None, images=()):
        tokens = tuple(tokens)
        if not tokens or limit < 1 or len(tokens) + limit - 1 > self.layout.extent:
            raise ValueError("prompt and output exceed available context or are empty")
        if min(tokens) < 0 or max(tokens) >= self.layout.model.vocab:
            raise ValueError("token outside model vocabulary")
        previous = 0
        for im in images:
            if (
                im.start < previous
                or im.end > len(tokens)
                or im.rows.shape != (len(im.rows), self.layout.model.hidden)
                or not len(im.rows)
            ):
                raise ValueError("invalid image embedding span")
            previous = im.end
        job = Job(
            next(self.ids), tokens, limit, None if images else scope, tuple(images)
        )
        self.waiting.append(job)
        return job

    def release(self, uid):
        self.local.release(uid)
        self.full.release(uid)

    def cancel(self, job):
        if job.reason:
            if job.id not in self.delivering:
                return
            self.parked.pop(job.id, None)
        elif self.active.pop(job.id, None) is None:
            self.waiting.remove(job)
        job.reason = "cancelled"
        self.release(job.id)

    def _reuse(self, job):
        if not job.scope:
            return
        best = 0
        winner = None
        for uid, (scope, tokens) in self.parked.items():
            if scope != job.scope or uid in self.delivering:
                continue
            n = min(len(tokens), len(job.prompt) - 1)
            if n <= best:
                continue
            shared = next((i for i in range(n) if tokens[i] != job.prompt[i]), n)
            if shared < min(self.chunk, (n + 1) // 2):
                continue
            if shared > best and shared - min(shared, self.local.window) >= len(
                tokens
            ) - np.count_nonzero(self.local.owners == uid):
                winner, best = uid, shared
        if winner is not None:
            self.parked.pop(winner)
            job.cached = job.cursor = best
            self.local.transfer(winner, job)
            self.full.transfer(winner, job)

    def _budget(self, jobs):
        return (
            self.chunk
            if any(j.end - j.cursor <= self.chunk for j in jobs)
            else self.prefill
        )

    def _needs(self, jobs, extra=0):
        full = local = 0
        mixed = (
            self.prefill > self.chunk
            and self._budget(jobs) == self.chunk
            and (
                not extra
                or len(jobs) == 2
                and jobs[-1].end - jobs[-1].cursor <= self.chunk
            )
        )
        for j in jobs:
            reserve = extra
            if extra:
                target = min(self.local.window, j.limit) // 2
                reserve = max(extra, target - len(j.generated))
            n = min(j.end + reserve, len(j.prompt) + j.limit - 1)
            full += n
            if mixed and not j.scope and not j.images and j.end - j.cursor > self.chunk:
                n = min(n, j.cursor + self.chunk)
            local += min(n, self.local.window)
        return local, full

    def _fits(self, jobs, extra=0):
        local, full = self._needs(jobs, extra)
        return local <= self.layout.local and full <= self.layout.extent

    def _admit(self):
        while not self._fits(self.active.values()):
            uid, job = self.active.popitem()
            self.release(uid)
            job.cached = job.cursor = 0
            self.preemptions += 1
            self.waiting.appendleft(job)
        while self.waiting and len(self.active) < self.concurrency:
            job = self.waiting[0]
            if not self._fits(
                [*self.active.values(), job], min(128, self.layout.full // 8)
            ):
                break
            self.waiting.popleft()
            self._reuse(job)
            self.active[job.id] = job
        window = self.local.window
        used, available = self._needs(self.active.values())
        free = self.layout.local - used
        if self.draft:
            n = len(self.active)
            _, depth = proposal_shape(n, self.draft)
            if depth:
                free = max(0, free - n * (depth + 1))
        if self.parked:
            held = {
                uid: np.count_nonzero(self.local.owners == uid) for uid in self.parked
            }
            free -= sum(held.values())
            full = available + sum(len(t) for _, t in self.parked.values())
            while free < 0 or full > self.layout.extent:
                uid = next(iter(self.parked))
                scope, tokens = self.parked[uid]
                excess = free + held[uid] - window
                if (
                    full <= self.layout.extent
                    and excess >= 2 * self.chunk
                    and any(
                        j.scope == scope
                        and j.prompt[: self.chunk] == tokens[: self.chunk]
                        for j in self.active.values()
                    )
                ):
                    keep = window + excess // 2
                    self.local.owners[
                        (self.local.owners == uid)
                        & (self.local.positions < len(tokens) - keep)
                    ] = -1
                    free += held[uid] - keep
                    break
                self.parked.pop(uid)
                free += held[uid]
                full -= len(tokens)
                self.release(uid)
        keep = {}
        for j in self.active.values():
            extra = min(free, self.retain, max(0, j.end - window)) if j.scope else 0
            keep[j.id] = window + extra
            free -= extra
            if self.retain and j.scope and j.cursor > keep[j.id]:
                self.local.owners[
                    (self.local.owners == j.id)
                    & (self.local.positions < j.cursor - keep[j.id])
                ] = -1
        return keep

    def _lookahead(self, jobs):
        n = len(jobs)
        _, depth = proposal_shape(n, self.draft)
        rows = (depth + 1) * n
        if (
            not depth
            or rows > min(64, self.chunk)
            or self.full.used + rows > self.layout.extent
            or rows > np.count_nonzero(self.local.owners < 0)
            or any(j.hidden is None or j.end != j.cursor + 1 for j in jobs)
            or all(j.limit - len(j.generated) <= 1 for j in jobs)
        ):
            return 0
        return depth

    def plan(self):
        if self.pending is not None or not self:
            raise RuntimeError("no runnable batch")
        idle = not self.active
        keep = self._admit()
        moves = (None, None)
        if idle and self.parked and not any(j.scope for j in self.active.values()):
            window = self.local.window
            moves = self.local.make_room(window), self.full.make_room(window)
        cuts, outputs, patches = [], [], []
        tokens, owners, positions, images, select = [], [], [], [], []

        def priority(j):
            left = j.end - j.cursor
            if left == 1:
                return 0
            return 1 if left <= self.chunk or self.prefill == self.chunk else 2

        jobs = sorted(self.active.values(), key=priority)
        lookahead = self._lookahead(jobs)
        budget = self._budget(jobs)
        reserve = 0
        if priority(jobs[-1]) == 2 and budget == self.chunk:
            reserve = min(16, budget // 4)
        prefilling = False
        for job in jobs:
            offset = len(tokens)
            if offset >= budget:
                break
            start = job.cursor
            share = budget - offset - (reserve if priority(job) == 1 else 0)
            if share <= 0:
                continue
            end = job.chunk_end(share, not prefilling)
            if end <= start:
                continue
            prefilling |= end - start > 1
            tokens.extend(job.tokens(start, end))
            owners.extend([job.id] * (end - start))
            positions.extend(range(start, end))
            images.extend([-1] * (end - start))
            for i, im in enumerate(job.images):
                if start <= im.start < end:
                    a = offset + im.start - start
                    images[a : a + len(im.rows)] = [i] * len(im.rows)
                    patches.append((a, im.rows))
            job.cursor = end
            cuts.append((job.id, end, keep[job.id]))
            if end == job.end:
                outputs.append(job)
                select.extend(range(len(tokens) - 1, len(tokens) + lookahead))
                if lookahead:
                    tokens.extend([0] * lookahead)
                    positions.extend(range(end, end + lookahead))
                    owners.extend([job.id] * lookahead)
                    images.extend([-1] * lookahead)

        def pad(seq, value=0):
            return np.asarray(
                seq + [value] * (bucket(len(seq), bool(lookahead)) - len(seq)),
                dtype=np.int32,
            )

        ids = pad(owners, -1)
        pos = pad(positions)
        step = Step(
            pad(tokens),
            ids,
            pos,
            pad(images, -1),
            self.local.assign(ids, pos, [] if lookahead else cuts),
            self.full.assign(ids, pos, cuts, len(ids) if lookahead else 0),
            pad(select),
        )
        self.pending = Batch(step, outputs, patches, lookahead, moves)
        return self.pending

    def commit(self, batch, tokens):
        if batch is not self.pending or len(tokens) != len(batch.outputs):
            raise ValueError("invalid completion")
        for job, token in zip(batch.outputs, tokens, strict=True):
            if job.reason:
                continue
            if batch.lookahead:
                group = token
                remaining = job.limit - len(job.generated)
                if not 1 <= len(group) <= min(batch.lookahead + 1, remaining) or any(
                    v in EOS for v in group[:-1]
                ):
                    raise ValueError("invalid verification result")
                matched = len(group) - 1
                job.cursor += matched
                job.accepted += matched
                job.rejected += batch.lookahead - matched
                self.local.rollback(job, self.retain if job.scope else 0)
                self.full.rollback(job, 0)
            else:
                group = (token,)
            if group[-1] in EOS:
                job.reason = "stop"
                group = group[:-1]
            job.generated.extend(group)
            if len(job.generated) == job.limit:
                job.reason = "length"
            if job.reason:
                self.active.pop(job.id)
                if job.scope:
                    self.parked[job.id] = (job.scope, job.tokens(0, job.cursor))
                else:
                    self.release(job.id)
        self.pending = None
