"""The encoder's backbone: ``build(arch)`` makes the transformer an architecture dict describes (a trained encoder's
checkpoint carries its own).
"""

from __future__ import annotations

from .transformer import TransformerBackbone, TransformerConfig


def build(arch: dict) -> TransformerBackbone:
    a = dict(arch)
    return TransformerBackbone(config=TransformerConfig(**a.pop("config")), **a)
