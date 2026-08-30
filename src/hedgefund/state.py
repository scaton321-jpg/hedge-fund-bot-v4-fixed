"""Crash-safe state persistence.

Writes go to a temp file, are fsynced, then atomically renamed over the target,
and the containing directory is fsynced too. A process killed mid-write leaves
either the old state or the new one - never a truncated file that loads as a
plausible-looking but wrong position book.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .errors import HedgeFundError
from .logging_utils import RUN_ID, get_logger

log = get_logger(__name__)

STATE_VERSION = 1


@dataclass
class BotState:
    """Everything needed to resume a trading session after a restart."""

    session_id: str = RUN_ID
    as_of: str | None = None
    cash: float = 0.0
    positions: dict[str, int] = field(default_factory=dict)
    peak_equity: float = 0.0
    halted: bool = False
    halt_reason: str = ""
    processed_order_ids: list[str] = field(default_factory=list)
    version: int = STATE_VERSION

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BotState":
        version = raw.get("version", 0)
        if version > STATE_VERSION:
            raise HedgeFundError(
                f"state file is version {version}; this build understands "
                f"up to {STATE_VERSION}. Refusing to guess at a newer format."
            )
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in known})


def save_state(state: BotState, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".state-", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(state.to_json())
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
        _fsync_dir(target.parent)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise HedgeFundError(f"could not persist state to {target}: {exc}") from exc

    log.debug("state saved", extra={"path": str(target), "positions": len(state.positions)})


def load_state(path: str | Path) -> BotState | None:
    source = Path(path)
    if not source.is_file():
        return None
    try:
        raw = json.loads(source.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise HedgeFundError(
            f"state file {source} is unreadable ({exc}). Inspect it by hand rather "
            "than deleting it: it is the only record of the live position book."
        ) from exc
    if not isinstance(raw, dict):
        raise HedgeFundError(f"state file {source} does not contain an object")
    state = BotState.from_dict(raw)
    log.info(
        "state restored",
        extra={"path": str(source), "as_of": state.as_of, "halted": state.halted},
    )
    return state


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)
