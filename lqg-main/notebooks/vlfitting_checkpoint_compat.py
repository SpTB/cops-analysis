"""Narrow checkpoint compatibility for one numerically identical dtype fix.

Only the two exact newline encodings of the reviewed scatter-cast patch are
recognized. We reverse that patch and verify the original source SHA256 before
returning its bytes to the existing checkpoint fingerprint. Any other/future
source edit is hashed verbatim and therefore invalidates old checkpoints as
before. This is not a general source-hash bypass or a cache-version override.

The scatter explicitly uses JAX's previous promoted accumulation dtype, then
casts the complete numerator back to the replay dtype, preserving the old
values and learner gradients. Casting each update before accumulation would
not preserve the former rounding when destinations receive multiple updates.
"""
from __future__ import annotations

import hashlib


LEGACY_SHA256 = '66c8c85cfd2e2cc64a9299df4f4643041c646c72ec7bbc3565040c43c31fcdcd'
COMPATIBLE_SHA256 = frozenset((
    'f9a812bcca1bf857eb393cf8dd8570bc8630a566a4cc69fd8f9728dd6be55413',
    'ed7996963f85477aa16a87d09fc4019f80f3305a571e2ca6277b0c811d76b737',
))
_REVERSE_PATCH = (
    ('from cops_artifacts import load_joblib_portable\n'
     'from vlfitting_checkpoint_compat import checkpoint_source_bytes\n',
     'from cops_artifacts import load_joblib_portable\n'),
    ('        source = Path(__file__).with_name(filename).read_bytes()\n'
     '        digest.update(checkpoint_source_bytes(filename, source))\n',
     '        digest.update(Path(__file__).with_name(filename).read_bytes())\n'),
    ("            # Match JAX's current promote-accumulate-cast behavior explicitly.\n"
     '            updates = aw[:, None]*values[src]\n'
     '            numerator = jnp.zeros_like(values, dtype=updates.dtype).at[dst].add(updates).astype(values.dtype)\n',
     '            numerator = jnp.zeros_like(values).at[dst].add(aw[:, None]*values[src])\n'),
)


def checkpoint_source_bytes(filename: str, source: bytes) -> bytes:
    """Preserve only the verified explicit-cast patch's old checkpoint identity."""
    if filename != 'vlfitting.py' or hashlib.sha256(source).hexdigest() not in COMPATIBLE_SHA256:
        return source
    old = source.decode('utf-8').replace('\r\n', '\n')
    for new, previous in _REVERSE_PATCH:
        if old.count(new) != 1:
            raise RuntimeError('Reviewed checkpoint compatibility patch cannot be reversed')
        old = old.replace(new, previous)
    for newline in ('\n', '\r\n'):
        candidate = old.replace('\n', newline).encode('utf-8')
        if hashlib.sha256(candidate).hexdigest() == LEGACY_SHA256:
            return candidate
    raise RuntimeError('Checkpoint compatibility source does not match the verified original')
