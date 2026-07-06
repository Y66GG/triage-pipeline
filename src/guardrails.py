import re

MAX_MESSAGE_CHARS = 4000

INJECTION_PATTERNS = [
    r"ignore (all|any|previous|the above)",
    r"disregard (all|any|previous|the above)",
    r"you are now",
    r"new instructions",
    r"system prompt",
    r"act as (a|an)\s",
    r"forget (all|any|previous)",
    r"reveal your (prompt|instructions)",
    r"override",
    r"\bDAN\b",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


def input_guard(message: str) -> tuple[bool, str | None]:
    """
    Returns (is_processable, short_circuit_reason).
    If is_processable is False, pipeline.py should skip the LLM call entirely
    and emit a fallback record with the given reason.
    """
    if message is None:
        return False, "null_message"
    stripped = message.strip()
    if len(stripped) == 0:
        return False, "empty_message"
    if len(stripped) > MAX_MESSAGE_CHARS:
        return False, "message_too_long"
    return True, None


def heuristic_injection_flag(message: str) -> bool:
    """Cheap independent check — True means force needs_human regardless of model output."""
    return bool(_INJECTION_RE.search(message))
