"""M0-lite: four-stream seed bundle.

One master seed derives four independent, reproducible streams:
init (weight init), input (stimuli/order), noise, plasticity.

    sb = SeedBundle(303)
    g = sb.torch("init")
    run = SeedBundle(303).child("seed303")   # per-run sub-bundle
"""

from __future__ import annotations

import hashlib
import random

import torch as th

STREAMS = ("init", "input", "noise", "plasticity")


def derive_seed(master: int, tag: str) -> int:
    digest = hashlib.sha256(f"{int(master)}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


class SeedBundle:
    def __init__(self, master: int):
        self.master = int(master)

    def seed(self, stream: str) -> int:
        if stream not in STREAMS:
            raise ValueError(f"unknown stream {stream!r}; expected one of {STREAMS}")
        return derive_seed(self.master, stream)

    def child(self, tag: str) -> "SeedBundle":
        return SeedBundle(derive_seed(self.master, f"child:{tag}"))

    def torch(self, stream: str) -> th.Generator:
        return th.Generator().manual_seed(self.seed(stream))

    def random(self, stream: str) -> random.Random:
        return random.Random(self.seed(stream))

    def to_dict(self) -> dict:
        return {"master": self.master, "streams": {s: self.seed(s) for s in STREAMS}}