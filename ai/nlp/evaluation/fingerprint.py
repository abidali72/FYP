"""Stable identity for an evaluated multiset of inputs and expected labels."""

import json
from collections.abc import Iterable
from hashlib import sha256


def samples_sha256(pairs: Iterable[tuple[str, str]]) -> str:
    """Hash exact pairs after loading and filtering, independent of row order and IDs."""
    # Canonical JSON preserves boundaries, case, Unicode and duplicate multiplicity.
    payload = json.dumps(sorted(pairs), ensure_ascii=False, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()
