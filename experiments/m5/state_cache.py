"""Byte-accounted admission and joint eviction for complete hybrid cache units.

The owning scheduler serializes mutations and consumes release receipts before
reusing slots. M2 remains the token/revision index. This module owns residency
decisions and physical reference counts, not device allocation or tensor copies.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Hashable, Literal


@dataclass(frozen=True, slots=True)
class Pool:
    rank: int
    kind: Literal["kv", "state", "unified"]


@dataclass(frozen=True, slots=True)
class Block:
    pool: Pool
    allocation: Hashable  # Include allocator generation when slots are reused.
    bytes: int

    @property
    def identity(self) -> tuple[Pool, Hashable]:
        return self.pool, self.allocation


@dataclass(frozen=True, slots=True)
class Benefit:
    recompute_ms: float
    restore_ms: float
    hit_compute_ms: float
    build_ms: float
    expected_reuses: float

    @property
    def ms(self) -> float:
        return self.expected_reuses * (self.recompute_ms - self.restore_ms - self.hit_compute_ms) - self.build_ms


@dataclass(frozen=True, slots=True)
class Unit:
    key: Hashable
    blocks: tuple[Block, ...]
    benefit: Benefit | None


@dataclass(frozen=True, slots=True)
class Change:
    admitted: bool
    reason: str
    unpublish: tuple[Hashable, ...] = ()
    release: tuple[Block, ...] = ()


@dataclass(slots=True)
class _Entry:
    unit: Unit
    priority: float
    last_access: int
    published_at: int
    stamp: float = 0.0
    pins: int = 0
    retired: bool = False


class StateCache:
    def __init__(self, capacity: dict[Pool, int], *, policy: Literal["gds", "lru", "latest_two"] = "gds",
                 cost_for=None):
        self.capacity = dict(capacity)
        self.policy = policy
        self.cost_for = cost_for
        self._entries: dict[Hashable, _Entry] = {}
        self._refs: Counter = Counter()
        self._blocks: dict[tuple[Pool, Hashable], Block] = {}
        self._used: Counter = Counter()
        self._age = 0.0
        self._clock = 0

    def used_bytes(self) -> dict[Pool, int]:
        return {pool: self._used[pool] for pool in self.capacity}

    def retained(self, key: Hashable) -> bool:
        return key in self._entries

    def shared_blocks(self, unit: Unit) -> tuple[Block, ...]:
        return tuple(block for block in unit.blocks if self._refs[block.identity])

    def pin(self, key: Hashable) -> bool:
        """Pin for a reader or in-flight transfer before borrowing the M2 unit."""
        entry = self._entries.get(key)
        if entry is None or entry.retired:
            return False
        entry.pins += 1
        self._touch(entry)
        return True

    def unpin(self, key: Hashable) -> tuple[Block, ...]:
        entry = self._entries[key]
        if not entry.pins:
            raise ValueError("unit has no outstanding pin")
        entry.pins -= 1
        return self._discard(key) if entry.retired and not entry.pins else ()

    def retire(self, key: Hashable) -> Change:
        """Unpublish immediately. Pinned physical blocks remain charged."""
        entry = self._entries.get(key)
        if entry is None or entry.retired:
            return Change(False, "not_resident")
        entry.retired = True
        release = self._discard(key) if not entry.pins else ()
        return Change(False, "retired", (key,), release)

    def admit(self, unit: Unit, *, preview: bool = False) -> Change:
        """Commit a complete unit or leave the existing cache untouched.

        I/O is separate. Give each physical page/slot a stable identity across
        all users. A rejection leaves incoming storage with the producer.
        Preview is advisory until the owner repeats it at commit.
        """
        if unit.key in self._entries:
            return Change(False, "already_resident_or_retiring")
        if self.policy == "gds" and (unit.benefit is None or unit.benefit.ms <= 0):
            return Change(False, "nonpositive_or_unknown_benefit")
        incoming = {block.identity: block for block in unit.blocks}
        if not incoming or len(incoming) != len(unit.blocks):
            raise ValueError("a unit needs unique physical block identities")
        for key, block in incoming.items():
            if block.pool not in self.capacity or block.bytes <= 0:
                raise ValueError("invalid physical pool or allocation size")
            if key in self._blocks and self._blocks[key] != block:
                raise ValueError("shared allocation has inconsistent bytes")

        # Count candidate references first. A shared page retained by the new
        # unit cannot fund admission even if all its old owners are evicted.
        refs = self._refs.copy()
        used = self._used.copy()
        incremental = 0.0
        for key, block in incoming.items():
            if not refs[key]:
                used[block.pool] += block.bytes
                incremental += self._weight(block)
            refs[key] += 1
        total = sum(self._weight(block) for block in incoming.values())
        credit = unit.benefit.ms / (incremental or total) if unit.benefit else 0.0
        priority = self._age + credit
        victims = []
        victim_priorities = {}
        candidates = dict((key, entry) for key, entry in self._entries.items()
                          if not entry.retired and not entry.pins)
        unavailable = set(incoming)
        unavailable.update(block.identity for key, entry in self._entries.items()
                           if key not in candidates for block in entry.unit.blocks)
        while over := {pool for pool, limit in self.capacity.items() if used[pool] > limit}:
            choices = [(key, entry) for key, entry in candidates.items()
                       if any(block.pool in over and block.identity not in unavailable for block in entry.unit.blocks)]
            if not choices:
                return Change(False, "pool_capacity_or_pinned")
            def order(item):
                entry = item[1]
                if self.cost_for:
                    released = sum(self._weight(block) for block in entry.unit.blocks if refs[block.identity] == 1)
                    resident = (key for key, other in self._entries.items() if not other.retired and key not in victims)
                    cost = self.cost_for(entry.unit.key, resident)
                    return (entry.stamp + cost / released if released else float("inf"),
                            entry.last_access)
                return self._eviction_order(entry)

            key, entry = min(choices, key=order)
            victim_priority = order((key, entry))[0]
            if self.policy == "gds" and victim_priority > priority:
                return Change(False, "retained_units_have_more_value")
            victims.append(key)
            victim_priorities[key] = victim_priority
            del candidates[key]
            for block in entry.unit.blocks:
                refs[block.identity] -= 1
                if not refs[block.identity]:
                    used[block.pool] -= block.bytes

        if preview:
            return Change(True, "preview", tuple(victims),
                          tuple(block for key, block in self._blocks.items() if not refs[key]))

        for key, block in incoming.items():
            if not self._refs[key]:
                self._blocks[key] = block
                self._used[block.pool] += block.bytes
            self._refs[key] += 1
        release = []
        for key in victims:
            if self.policy == "gds":
                self._age = max(self._age, victim_priorities[key])
            release.extend(self._discard(key))
        self._clock += 1
        self._entries[unit.key] = _Entry(unit, self._age + credit, self._clock, self._clock, self._age)
        return Change(True, "admitted", tuple(victims), tuple(release))

    def _eviction_order(self, entry: _Entry) -> tuple[float, int]:
        if self.policy == "latest_two":
            return 0.0, entry.published_at
        return (entry.priority if self.policy == "gds" else 0.0, entry.last_access)

    def _weight(self, block: Block) -> float:
        return block.bytes / self.capacity[block.pool] if self.cost_for else block.bytes

    def _touch(self, entry: _Entry) -> None:
        self._clock += 1
        entry.last_access = self._clock
        entry.stamp = self._age
        if self.policy == "gds" and entry.unit.benefit is not None:
            exclusive = sum(self._weight(block) for block in entry.unit.blocks if self._refs[block.identity] == 1)
            charged = exclusive or sum(self._weight(block) for block in entry.unit.blocks)
            entry.priority = self._age + entry.unit.benefit.ms / charged

    def _discard(self, key: Hashable) -> tuple[Block, ...]:
        released = []
        for block in self._entries.pop(key).unit.blocks:
            identity = block.identity
            self._refs[identity] -= 1
            if not self._refs[identity]:
                del self._refs[identity]
                del self._blocks[identity]
                self._used[block.pool] -= block.bytes
                released.append(block)
        return tuple(released)
