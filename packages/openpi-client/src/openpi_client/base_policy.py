import abc
from typing import Dict, List


class BasePolicy(abc.ABC):
    @abc.abstractmethod
    def infer(self, obs: Dict) -> Dict:
        """Infer actions from observations."""

    def infer_batch(self, observations: List[Dict]) -> List[Dict]:
        """Infer one action chunk per observation, in input order."""
        raise NotImplementedError("This policy does not support batched inference")

    def reset(self) -> None:
        """Reset the policy to its initial state."""
        pass
