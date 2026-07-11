"""Output parsing for the LLM-as-a-Verifier metric.

The verifier's core signal is the expectation over the scoring-token
logprob distribution: instead of reading off the single integer the model
committed to, we weight every plausible score token by its probability.
That yields a continuous, calibrated score in ``[0, 1]`` with finer
separation between positive and negative solutions than a discrete score.
"""

import logging
import math
import re
from typing import Any, Dict, Optional, Tuple

import opik.exceptions as exceptions

LOGGER = logging.getLogger(__name__)

LLM_VERIFIER_SCORE_PARSE_FAILED = (
    "Failed to parse LLM verifier score from the model output."
)

_LEADING_INT_RE = re.compile(r"\s*(\d+)")


def parse_text_output(content: str, max_score: int) -> Tuple[float, str]:
    """Fallback path: read a bare leading integer score from raw text.

    Used when the model/provider does not expose logprobs. The score is the
    first integer in the response; everything after it becomes the reason.
    """
    match = _LEADING_INT_RE.search(content or "")
    if match is None:
        raise exceptions.MetricComputationError(LLM_VERIFIER_SCORE_PARSE_FAILED)

    score = int(match.group(1))
    _assert_in_range(score, max_score)

    reason = content[match.end(1) :].strip()
    if not reason:
        reason = content.strip()
    return score / max_score, reason


def parse_provider_response(response: Any, max_score: int) -> Tuple[float, str, bool]:
    """Logprob path: expectation over the first scoring token's distribution.

    Returns ``(value, reason, used_logprobs)``. ``used_logprobs`` is False
    when no integer score token could be located in the logprob distribution
    and the parser fell back to the raw text content.
    """
    choice = _normalise_first_choice(response)
    value = _expectation_score(choice, max_score)

    content = _message_content(choice)
    reason = _strip_leading_score(content)

    if value is None:
        text_value, reason = parse_text_output(content, max_score)
        return text_value, reason, False
    return value, reason, True


def _expectation_score(choice: Dict[str, Any], max_score: int) -> Optional[float]:
    """Compute ``E[score] / max_score`` over the first scoring-token position.

    Scans the first few generated token positions for the score (tolerates a
    stray leading whitespace/newline token) and takes the expectation over
    that position's ``top_logprobs``. Probability mass on non-integer tokens
    is dropped, so the expectation is conditional on the score tokens.
    """
    log_probs = _to_dict(choice.get("logprobs"))
    entries = (log_probs or {}).get("content") or []

    for entry in entries[:4]:
        entry_dict = _to_dict(entry)
        top_logprobs = entry_dict.get("top_logprobs") or []
        primary_token = str(entry_dict.get("token", ""))
        value = _expectation_over(top_logprobs, primary_token, max_score)
        if value is not None:
            return value
    return None


def _expectation_over(
    top_logprobs: Any, primary_token: str, max_score: int
) -> Optional[float]:
    weighted_sum = 0.0
    total_mass = 0.0

    for candidate in top_logprobs:
        candidate_dict = _to_dict(candidate)
        score = _parse_score_token(str(candidate_dict.get("token", "")), max_score)
        if score is None:
            continue
        log_prob = candidate_dict.get("logprob")
        if log_prob is None:
            continue
        probability = math.exp(float(log_prob))
        weighted_sum += probability * score
        total_mass += probability

    if total_mass > 0.0:
        return weighted_sum / total_mass / max_score

    # No integer among the top alternatives — fall back to the committed token.
    primary_score = _parse_score_token(primary_token, max_score)
    if primary_score is not None:
        return primary_score / max_score
    return None


def _parse_score_token(token: str, max_score: int) -> Optional[int]:
    cleaned = token.strip()
    if cleaned.isdigit():
        score = int(cleaned)
        if 0 <= score <= max_score:
            return score
    return None


def _strip_leading_score(content: str) -> str:
    match = _LEADING_INT_RE.search(content or "")
    if match is None:
        return (content or "").strip()
    rest = content[match.end(1) :].strip()
    return rest or (content or "").strip()


def _assert_in_range(score: int, max_score: int) -> None:
    if not 0 <= score <= max_score:
        raise exceptions.MetricComputationError(LLM_VERIFIER_SCORE_PARSE_FAILED)


def _message_content(choice: Dict[str, Any]) -> str:
    message = choice.get("message")
    if isinstance(message, dict):
        content = message.get("content")
    else:
        content = getattr(message, "content", None)
    if not isinstance(content, str):
        raise exceptions.MetricComputationError(LLM_VERIFIER_SCORE_PARSE_FAILED)
    return content


def _normalise_first_choice(response: Any) -> Dict[str, Any]:
    choices = getattr(response, "choices", None)
    if not isinstance(choices, list) or not choices:
        raise exceptions.MetricComputationError(LLM_VERIFIER_SCORE_PARSE_FAILED)
    choice = choices[0]
    if isinstance(choice, dict):
        return choice
    if hasattr(choice, "model_dump") and callable(choice.model_dump):
        try:
            dict_choice = choice.model_dump()
            if dict_choice:
                return dict_choice
        except TypeError:
            pass
    return {
        "message": getattr(choice, "message", None),
        "logprobs": getattr(choice, "logprobs", None),
    }


def _to_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            return value.model_dump()
        except TypeError:
            pass
    if hasattr(value, "__dict__"):
        return dict(value.__dict__)
    return {}
