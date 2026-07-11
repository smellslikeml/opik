from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

from opik.evaluation.metrics import base_metric, score_result
from opik.evaluation.models import base_model, models_factory
from opik.evaluation import models

from . import parser, template


class LLMVerifier(base_metric.BaseMetric):
    """LLM-as-a-Verifier metric producing calibrated continuous scores.

    Unlike a discrete LM judge, ``LLMVerifier`` computes the expectation over
    the full distribution of scoring-token logits to produce a continuous score
    in ``[0, 1]`` with finer separation between positive and negative
    solutions. Verification can additionally be scaled along two further axes
    introduced in the LLM-as-a-Verifier paper:

      * **Granularity** (``max_score``): the integer scale the judge emits. A
        larger scale exposes more score values and tighter separation.
      * **Repeated evaluation** (``n_evals``): sample the judge ``n_evals``
        times and average the continuous scores — variance reduction. This
        only adds signal when ``temperature > 0`` (deterministic decoding
        returns identical samples).
      * **Criteria decomposition** (``evaluation_criteria`` as a list): score
        each criterion independently and average — complexity reduction.

    ``score_candidates`` ranks a set of candidate solutions by the verifier's
    continuous scores. Ranking from a single calibrated score per candidate is
    O(N) verifier calls, cheaper than pairwise comparison (O(N^2)).

    Adapted from "LLM-as-a-Verifier: A General-Purpose Verification Framework"
    (arXiv:2607.05391). The core scoring mechanism — the expectation over
    scoring-token logprobs plus the repeated-evaluation and criteria-
    decomposition axes — is implemented at fidelity. The paper's standalone
    benchmark suite (Terminal-Bench, SWE-Bench, ...) and the RL dense-feedback
    extensions are intentionally out of scope: they belong in downstream
    evaluation work, not in a judge metric.

    Args:
        evaluation_criteria: A single criterion string or a list of criteria.
            When a list is given each criterion is scored independently and the
            scores are averaged (criteria decomposition).
        model: Optional model identifier or ``OpikBaseModel`` for the judge.
        max_score: Integer scale the judge emits (granularity). Defaults to 10.
        n_evals: Number of repeated verification samples per criterion.
            Defaults to 1.
        name: Display name for the metric result.
        track: Whether to automatically track metric results. Defaults to True.
        project_name: Optional tracking project name.
        temperature: Sampling temperature forwarded to the judge model.
        seed: Optional seed for reproducible generation (if supported).

    Example:
        >>> from opik.evaluation.metrics import LLMVerifier
        >>> verifier = LLMVerifier(
        ...     evaluation_criteria="Does the solution correctly implement the spec?",
        ...     model="gpt-4o",
        ... )
        >>> result = verifier.score(output="def add(a, b): return a + b")  # doctest: +SKIP
        >>> result.value  # doctest: +SKIP
        0.82
    """

    def __init__(
        self,
        evaluation_criteria: Union[str, Sequence[str]],
        model: Optional[Union[str, base_model.OpikBaseModel]] = None,
        max_score: int = 10,
        n_evals: int = 1,
        name: str = "llm_verifier_metric",
        track: bool = True,
        project_name: Optional[str] = None,
        temperature: float = 0.0,
        seed: Optional[int] = None,
    ):
        super().__init__(name=name, track=track, project_name=project_name)

        if isinstance(evaluation_criteria, str):
            criteria: List[str] = [evaluation_criteria]
        else:
            criteria = list(evaluation_criteria)
        if not criteria:
            raise ValueError("evaluation_criteria must contain at least one criterion")
        if max_score < 1:
            raise ValueError("max_score must be >= 1")
        if n_evals < 1:
            raise ValueError("n_evals must be >= 1")

        self.evaluation_criteria = criteria
        self.max_score = max_score
        self.n_evals = n_evals
        self._seed = seed
        self._log_probs_supported = False

        self._init_model(model, temperature=temperature)

    def _init_model(
        self, model: Optional[Union[str, base_model.OpikBaseModel]], temperature: float
    ) -> None:
        if isinstance(model, base_model.OpikBaseModel):
            self._model = model
        else:
            model_kwargs: Dict[str, Any] = {"temperature": temperature}
            if self._seed is not None:
                model_kwargs["seed"] = self._seed
            self._model = models_factory.get(
                model_name=model, track=self.track, **model_kwargs
            )

        if (
            hasattr(self._model, "supported_params")
            and "logprobs" in self._model.supported_params
            and "top_logprobs" in self._model.supported_params
        ):
            self._log_probs_supported = True

    def _score_once(
        self, output: str, input: Optional[str], criterion: str
    ) -> Tuple[float, str, bool]:
        messages = template.build_verification_messages(
            criterion=criterion,
            max_score=self.max_score,
            output=output,
            input=input,
        )

        if self._log_probs_supported and isinstance(
            self._model, models.LiteLLMChatModel
        ):
            provider_kwargs: Dict[str, Any] = {
                "logprobs": True,
                "top_logprobs": self.max_score + 1,
            }
            with base_model.get_provider_response(
                model_provider=self._model,
                messages=cast(List[Dict[str, Any]], list(messages)),
                **provider_kwargs,
            ) as response:
                value, reason, used_logprobs = parser.parse_provider_response(
                    response, self.max_score
                )
            return value, reason, used_logprobs

        message = self._model.generate_chat_completion(messages=messages)
        value, reason = parser.parse_text_output(message["content"], self.max_score)
        return value, reason, False

    def _aggregate(
        self, output: str, input: Optional[str]
    ) -> Tuple[float, str, Dict[str, Any]]:
        criteria_scores: Dict[str, float] = {}
        per_criterion_samples: Dict[str, List[float]] = {}
        last_reason = ""
        used_logprobs = False

        for criterion in self.evaluation_criteria:
            samples: List[float] = []
            for _ in range(self.n_evals):
                value, reason, logprobs = self._score_once(output, input, criterion)
                samples.append(value)
                last_reason = reason
                used_logprobs = used_logprobs or logprobs
            per_criterion_samples[criterion] = samples
            criteria_scores[criterion] = sum(samples) / len(samples)

        final_value = sum(criteria_scores.values()) / len(criteria_scores)
        metadata = {
            "criteria_scores": criteria_scores,
            "samples": per_criterion_samples,
            "n_evals": self.n_evals,
            "max_score": self.max_score,
            "used_logprobs": used_logprobs,
        }
        return final_value, last_reason, metadata

    def score(
        self,
        output: str,
        input: Optional[str] = None,
        **ignored_kwargs: Any,
    ) -> score_result.ScoreResult:
        """Verify ``output`` and return a continuous score in ``[0, 1]``.

        Args:
            output: The candidate solution to verify.
            input: Optional task/goal text grounding the verification.
            **ignored_kwargs: Additional keyword arguments that are ignored.

        Returns:
            ``score_result.ScoreResult`` whose ``value`` is the aggregated
            continuous score and whose ``metadata`` carries the per-criterion
            and per-sample breakdown.
        """
        value, reason, metadata = self._aggregate(output, input)
        return score_result.ScoreResult(
            name=self.name, value=value, reason=reason, metadata=metadata
        )

    async def ascore(
        self,
        output: str,
        input: Optional[str] = None,
        **ignored_kwargs: Any,
    ) -> score_result.ScoreResult:
        """Async variant of :meth:`score`."""
        criteria_scores: Dict[str, float] = {}
        per_criterion_samples: Dict[str, List[float]] = {}
        last_reason = ""
        used_logprobs = False

        for criterion in self.evaluation_criteria:
            samples: List[float] = []
            for _ in range(self.n_evals):
                messages = template.build_verification_messages(
                    criterion=criterion,
                    max_score=self.max_score,
                    output=output,
                    input=input,
                )
                if self._log_probs_supported and isinstance(
                    self._model, models.LiteLLMChatModel
                ):
                    provider_kwargs: Dict[str, Any] = {
                        "logprobs": True,
                        "top_logprobs": self.max_score + 1,
                    }
                    async with base_model.aget_provider_response(
                        model_provider=self._model,
                        messages=cast(List[Dict[str, Any]], list(messages)),
                        **provider_kwargs,
                    ) as response:
                        value, reason, logprobs = parser.parse_provider_response(
                            response, self.max_score
                        )
                else:
                    message = await self._model.agenerate_chat_completion(
                        messages=messages
                    )
                    value, reason = parser.parse_text_output(
                        message["content"], self.max_score
                    )
                    logprobs = False
                samples.append(value)
                last_reason = reason
                used_logprobs = used_logprobs or logprobs
            per_criterion_samples[criterion] = samples
            criteria_scores[criterion] = sum(samples) / len(samples)

        final_value = sum(criteria_scores.values()) / len(criteria_scores)
        return score_result.ScoreResult(
            name=self.name,
            value=final_value,
            reason=last_reason,
            metadata={
                "criteria_scores": criteria_scores,
                "samples": per_criterion_samples,
                "n_evals": self.n_evals,
                "max_score": self.max_score,
                "used_logprobs": used_logprobs,
            },
        )

    def score_candidates(
        self,
        candidates: Sequence[str],
        input: Optional[str] = None,
        **ignored_kwargs: Any,
    ) -> List[score_result.ScoreResult]:
        """Verify and rank ``candidates`` by their continuous verifier score.

        Each candidate is scored once with the calibrated continuous score and
        results are returned best-first (highest value first). Because the
        score is already a calibrated expectation over the scoring-token
        distribution, a single call per candidate is enough to rank them —
        cheaper than pairwise comparison.

        Args:
            candidates: Candidate solutions to rank.
            input: Optional task/goal text grounding the verification.
            **ignored_kwargs: Additional keyword arguments that are ignored.

        Returns:
            List of ``score_result.ScoreResult`` sorted by ``value`` descending.
        """
        results = [
            self.score(output=candidate, input=input) for candidate in candidates
        ]
        return sorted(results, key=lambda result: result.value, reverse=True)
