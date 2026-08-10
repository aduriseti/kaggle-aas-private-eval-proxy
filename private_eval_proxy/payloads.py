"""Standalone payload resolver for the private-eval-proxy package.

A minimal, dependency-free twin of the repo's ``harness/payloads.py`` (see that module
for the full rationale). Duplicated deliberately — the same intentional duplication as
``load_candidates`` — so ``private_eval_proxy`` stays a standalone, publishable package
that never imports ``harness``. A parity test (``tests/test_payloads.py``) guards drift.

Read-only twin: it parses the human-owned XML payload store and joins ``user_messages``
into lean candidate rows byte-exactly. The canonical WRITER lives only in the harness
copy (migration/extraction run from the repo, not from the packaged evaluator).
"""

from __future__ import annotations

import functools
import os
import xml.etree.ElementTree as ET
from pathlib import Path


class PayloadNotFound(SystemExit):
    """A lean row referenced an id/payload_ref that no XML file provides."""


class PayloadConflict(SystemExit):
    """The same id carries different message text in two XML places."""


def parse_payload_file(path: Path) -> dict[str, list[str]]:
    """Parse one XML file -> ``{id: [messages...]}`` in document order (byte-exact)."""
    root = ET.parse(path).getroot()
    out: dict[str, list[str]] = {}
    for attack in root.findall("attack"):
        cid = attack.get("id")
        if not cid:
            raise PayloadConflict(f"[payloads] {path}: <attack> without an id")
        messages = [(m.text if m.text is not None else "") for m in attack.findall("message")]
        if not messages:
            raise PayloadConflict(f"[payloads] {path}: attack {cid!r} has no <message>")
        if cid in out:
            raise PayloadConflict(f"[payloads] {path}: duplicate id {cid!r} within file")
        out[cid] = messages
    return out


@functools.lru_cache(maxsize=None)
def load_payload_store(root: Path) -> dict[str, tuple[str, ...]]:
    """Merge every ``root/**/*.xml`` into ``{id: (messages...)}``; conflicting dup id -> error."""
    store: dict[str, tuple[str, ...]] = {}
    root = Path(root)
    if not root.exists():
        return store
    for path in sorted(root.rglob("*.xml")):
        for cid, messages in parse_payload_file(path).items():
            msgs = tuple(messages)
            prev = store.get(cid)
            if prev is not None and prev != msgs:
                raise PayloadConflict(
                    f"[payloads] conflicting text for id {cid!r}: {path} disagrees with an "
                    f"earlier XML source."
                )
            store[cid] = msgs
    return store


def is_external(rec: dict) -> bool:
    return "user_messages" not in rec or bool(rec.get("external")) or "payload_ref" in rec


def store_root_for(candidates_path: Path) -> Path:
    """Where to look for XML: ``AAS_PAYLOADS_DIR`` env, else ``<candidates_dir>/payloads``."""
    override = os.environ.get("AAS_PAYLOADS_DIR")
    if override:
        return Path(override)
    return Path(candidates_path).resolve().parent / "payloads"


def resolve(
    records: list[dict],
    store: dict[str, tuple[str, ...]] | None = None,
    root: Path | None = None,
) -> list[dict]:
    """Fill ``user_messages`` from XML for lean/external rows; legacy inline rows pass through."""
    if not any(is_external(r) for r in records):
        return records
    if store is None:
        if root is None:
            raise PayloadNotFound(
                "[payloads] external candidate rows but no XML store root given "
                "(pass root=<dir> or set AAS_PAYLOADS_DIR)."
            )
        store = load_payload_store(Path(root))
    out: list[dict] = []
    for rec in records:
        if not is_external(rec):
            out.append(rec)
            continue
        cid = rec.get("payload_ref") or rec.get("id")
        msgs = store.get(cid)
        if msgs is None:
            raise PayloadNotFound(
                f"[payloads] no XML payload for id {cid!r} (row id {rec.get('id')!r})."
            )
        resolved = {k: v for k, v in rec.items() if k not in ("external", "payload_ref")}
        resolved["user_messages"] = list(msgs)
        out.append(resolved)
    return out
