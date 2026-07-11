import math
from unittest.mock import Mock

import pytest

# Imported from the EXISTING metrics package (not the new module) so the test
# exercises the public wiring added in src/opik/evaluation/metrics/__init__.py.
from opik.evaluation.metrics import LLMVerifier, score_result
from opik.evaluation.metrics.llm_judges.llm_verifier import parser
from opik.evaluation.models import base_model


class _TopLogprob:
    def __init__(self, token: str, logprob: float) -> None:
        self.token = token
        self.logprob = logprob


class _LogprobEntry:
    def __init__(self, token: str, logprob: float, top_logprobs) -> None:
        self.token = token
        self.logprob = logprob
        self.top_logprobs = top_logprobs


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content


class _Logprobs:
    def __init__(self, content) -> None:
        self.content = content


class _Choice:
    def __init__(self, message, logprobs) -> None:
        self.message = message
        self.logprobs = logprobs


class _Response:
    def __init__(self, choices) -> None:
        self.choices = choices


def _assistant(content: str) -> dict:
    return {"role": "assistant", "content": content}


@pytest.fixture
def mock_model():
    """A non-LiteLLM judge model: text-parse fallback path is used."""
    mock = Mock(spec=base_model.OpikBaseModel)
    mock.generate_chat_completion.return_value = _assistant(
        "8 The solution correctly adds two numbers."
    )
    mock.agenerate_chat_completion.return_value = _assistant("8 correct")
    return mock


class TestLLMVerifier:
    def test_public_export(self):
        """LLMVerifier is exposed from the existing metrics package."""
        from opik.evaluation import metrics

        assert metrics.LLMVerifier is LLMVerifier
        assert "LLMVerifier" in metrics.__all__

    def test_score_single_criterion(self, mock_model):
        verifier = LLMVerifier(
            evaluation_criteria="Is the spec implemented?",
            model=mock_model,
            track=False,
        )

        result = verifier.score(output="def add(a, b): return a + b")

        assert isinstance(result, score_result.ScoreResult)
        assert result.value == pytest.approx(0.8)
        assert result.name == verifier.name
        assert "adds" in result.reason
        assert result.metadata["max_score"] == 10
        assert result.metadata["used_logprobs"] is False
        assert result.metadata["criteria_scores"]["Is the spec implemented?"] == 0.8

    def test_criteria_decomposition_averages_criteria(self, mock_model):
        mock_model.generate_chat_completion.side_effect = [
            _assistant("8 strong criterion A"),
            _assistant("4 weak criterion B"),
        ]
        verifier = LLMVerifier(
            evaluation_criteria=["criterion A", "criterion B"],
            model=mock_model,
            track=False,
        )

        result = verifier.score(output="candidate")

        assert result.value == pytest.approx(0.6)  # (0.8 + 0.4) / 2
        scores = result.metadata["criteria_scores"]
        assert scores["criterion A"] == pytest.approx(0.8)
        assert scores["criterion B"] == pytest.approx(0.4)

    def test_repeated_evaluation_collects_n_samples(self, mock_model):
        verifier = LLMVerifier(
            evaluation_criteria="criterion",
            n_evals=3,
            model=mock_model,
            track=False,
        )

        result = verifier.score(output="candidate")

        samples = result.metadata["samples"]["criterion"]
        assert len(samples) == 3
        assert all(s == 0.8 for s in samples)
        assert result.metadata["n_evals"] == 3

    def test_score_candidates_ranks_best_first(self, mock_model):
        mock_model.generate_chat_completion.side_effect = [
            _assistant("8 medium"),
            _assistant("4 low"),
            _assistant("9 high"),
        ]
        verifier = LLMVerifier(
            evaluation_criteria="criterion", model=mock_model, track=False
        )

        ranked = verifier.score_candidates(candidates=["m", "l", "h"])

        values = [r.value for r in ranked]
        assert values == sorted(values, reverse=True)
        assert ranked[0].value == pytest.approx(0.9)
        assert ranked[-1].value == pytest.approx(0.4)
        assert len(ranked) == 3

    def test_score_ignores_extra_kwargs(self, mock_model):
        verifier = LLMVerifier(
            evaluation_criteria="criterion", model=mock_model, track=False
        )

        result = verifier.score(
            output="candidate", input="the task", extra_param="ignored"
        )

        assert isinstance(result, score_result.ScoreResult)

    def test_init_rejects_empty_criteria(self, mock_model):
        with pytest.raises(ValueError):
            LLMVerifier(evaluation_criteria=[], model=mock_model, track=False)

    def test_parse_provider_response_expectation_over_logprobs(self):
        # Score-token distribution: 8 is most likely, with mass on 9 and 7.
        top = [
            _TopLogprob("8", math.log(0.60)),
            _TopLogprob("9", math.log(0.25)),
            _TopLogprob("7", math.log(0.15)),
        ]
        entry = _LogprobEntry("8", math.log(0.60), top)
        response = _Response([_Choice(_Message("8 good"), _Logprobs([entry]))])

        value, reason, used_logprobs = parser.parse_provider_response(
            response, max_score=10
        )

        # E[score] = (8*0.6 + 9*0.25 + 7*0.15) / (0.6+0.25+0.15) = 8.10
        assert value == pytest.approx(0.81, abs=1e-6)
        assert used_logprobs is True
        assert reason == "good"

    def test_parse_provider_response_falls_back_to_text(self):
        # No integer among top alternatives -> fall back to the committed text.
        top = [_TopLogprob("??", math.log(0.9))]
        entry = _LogprobEntry("??", math.log(0.9), top)
        response = _Response(
            [_Choice(_Message("5 decent solution"), _Logprobs([entry]))]
        )

        value, reason, used_logprobs = parser.parse_provider_response(
            response, max_score=10
        )

        assert value == pytest.approx(0.5)
        assert used_logprobs is False
        assert reason.startswith("decent")
