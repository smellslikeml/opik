from typing import List, Optional

from opik.evaluation.models import base_model

# The verifier is asked to emit a bare integer score as its FIRST generated
# token so the per-token logprob distribution over that position is a clean
# probability mass over the score values (the core signal the
# LLM-as-a-Verifier paper builds on). The justification follows the score,
# which keeps the scoring-token position stable regardless of tokenizer.
_SYSTEM_PROMPT = """You are a strict verifier judging a candidate solution.

*** VERIFICATION CRITERION:
{criterion}

Score the solution on an integer scale from 0 (completely wrong) to \
{max_score} (fully correct).

*** OUTPUT FORMAT:
Emit the score as your VERY FIRST token — a bare integer between 0 and \
{max_score} with no surrounding punctuation or whitespace. After the score, \
write a single concise sentence justifying the verdict.

*** TASK (optional context):
{task}
"""


def build_verification_messages(
    criterion: str,
    max_score: int,
    output: str,
    input: Optional[str] = None,
) -> List[base_model.ConversationDict]:
    """Build the chat messages for a single verification call.

    The system message pins the criterion, the integer scale, and the
    output-format contract; the user message carries the candidate solution
    being verified (plus an optional task/goal for grounding).
    """
    task = (
        input.strip() if isinstance(input, str) and input.strip() else "(none provided)"
    )
    system_content = _SYSTEM_PROMPT.format(
        criterion=criterion,
        max_score=max_score,
        task=task,
    )
    user_content = f"*** CANDIDATE SOLUTION:\n{output}"
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]
