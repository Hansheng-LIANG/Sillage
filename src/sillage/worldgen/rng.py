"""Deterministic, entity-isolated random streams derived via BLAKE2b.

Isolating RNG streams by `(seed, domain, entity_id)` guarantees that adding or
removing a prop in one room never perturbs sampling in another room, actor
schedules, or structural disaster debris.
"""

from __future__ import annotations

import hashlib
import random


def derive_seed(seed: int, domain: str, entity_id: str = "") -> int:
    """Return a stable 64-bit integer seed for `(seed, domain, entity_id)`."""
    payload = f"{int(seed)}|{domain}|{entity_id}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big")


def entity_rng(seed: int, domain: str, entity_id: str = "") -> random.Random:
    """Return an isolated `random.Random` instance bound to one domain and entity."""
    return random.Random(derive_seed(seed, domain, entity_id))
