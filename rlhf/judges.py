"""Common judge interface and, later, ready-made/API judge implementations.

This follows the reference project's layout: external judges live together in
``rlhf/judges.py``. Trained scalar reward models will be loaded here too, so all
five experiments can be evaluated through the same ``score`` contract.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence


class Judge(ABC):
    """Assign one scalar score to every prompt-answer pair.

    A larger score must always mean that the answer is preferred.
    """

    @abstractmethod
    def score(self, prompts: Sequence[str], answers: Sequence[str]) -> list[float]:
        """Return one finite scalar score for each prompt-answer pair."""
        raise NotImplementedError

    def checked_score(self, prompts: Sequence[str], answers: Sequence[str]) -> list[float]:
        """Call ``score`` and validate the common interface contract."""
        if len(prompts) != len(answers):
            raise ValueError(
                f"prompts and answers must have equal lengths, got {len(prompts)} and {len(answers)}"
            )

        scores = self.score(prompts, answers)
        if len(scores) != len(prompts):
            raise ValueError(f"judge returned {len(scores)} scores for {len(prompts)} examples")

        checked = []
        for index, value in enumerate(scores):
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"score {index} is not numeric: {value!r}") from exc
            if number != number or number in (float("inf"), float("-inf")):
                raise ValueError(f"score {index} is not finite: {number}")
            checked.append(number)
        return checked
