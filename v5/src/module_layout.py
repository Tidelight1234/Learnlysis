# Copyright © 2026 Learnlysis. Licensed under the MIT License.
# Licensed under the MIT License; see the repository root LICENSE file.
"""Activate the source layout without changing persisted flat module identities."""
from pathlib import Path
import sys

SOURCE_GROUPS = ("ui", "media", "coding", "framework", "analysis", "ai", "security")


def source_root():
    return Path(__file__).resolve().parent


def activate():
    """Expose source groups; a flattened frozen/staged build needs no changes."""
    root = source_root()
    for name in (*SOURCE_GROUPS, "tools"):
        path = str(root / name)
        if (root / name).is_dir() and path not in sys.path:
            sys.path.insert(0, path)
