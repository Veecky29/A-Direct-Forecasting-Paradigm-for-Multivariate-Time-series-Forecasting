"""GRPO rewards for multivariate forecasts.

ms-swift calls each reward separately and sums them with weight 1 before the
group advantage. The three terms are defined in forecast_protocol.score_forecast.

Register with --external_plugins /path/to/plugin_MTRS.py and
--reward_funcs ts_format ts_length ts_mse.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Sequence

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from forecast_protocol import score_completions


def _as_completions(completions: Any) -> Sequence[Any]:
    if isinstance(completions, str) or isinstance(completions, dict):
        return [completions]
    return list(completions)


def _component(completions: Any, solution: Any, index: int) -> List[float]:
    if solution is None:
        raise ValueError('MTRS rewards require a solution column with the standardized target and RevIN statistics')
    rewards = score_completions(_as_completions(completions), solution)
    return [float(getattr(reward, ('format_reward', 'length_reward', 'mse_reward')[index])) for reward in rewards]


def register(orm_base, orms) -> None:
    class TSFormatORM(orm_base):
        def __call__(self, completions, solution=None, **kwargs) -> List[float]:
            if solution is None:
                solution = kwargs.get('solution')
            return _component(completions, solution, 0)

    class TSLengthORM(orm_base):
        def __call__(self, completions, solution=None, **kwargs) -> List[float]:
            if solution is None:
                solution = kwargs.get('solution')
            return _component(completions, solution, 1)

    class TSMSEORM(orm_base):
        def __call__(self, completions, solution=None, **kwargs) -> List[float]:
            if solution is None:
                solution = kwargs.get('solution')
            return _component(completions, solution, 2)

    orms['ts_format'] = TSFormatORM
    orms['ts_length'] = TSLengthORM
    orms['ts_mse'] = TSMSEORM


try:
    from swift.plugin import ORM, orms
except ImportError:
    ORM = None
    orms = None
else:
    register(ORM, orms)
