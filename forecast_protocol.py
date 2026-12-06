"""Forecast grammar, normalization, and reward used by training and evaluation.

A model forecast is text. After leading and trailing whitespace is removed, a
grammatical forecast of C variables is:

    Forecast = "[" Row ("\n" Row)* "]"
    Row      = Number (" " Number){C-1}
    Number   = -?(0 | [1-9][0-9]*).[0-9]{3}

There is no plus sign, no leading zero, and no space next to the brackets.
The row count is not part of this character grammar. The task asks for H rows.
Evaluation keeps a forecast only when it is grammatical and has H rows.
The format reward checks the character grammar. The length reward compares the
row count with H. A string that fails the character grammar has row count 0.

Rows are aligned from the start of the horizon. Row t (0-based) is forecast
step t. On a grammatical forecast the scored positions are

    Omega = {(t, c) : 0 <= t < min(L, H), 0 <= c < C}

so |Omega| = min(L, H) * C. Rows past H are not scored. A bad row, a bad
numeral, or any extra character rejects the whole string: Omega is then empty
and no partial row is scored. The MSE denominator is |Omega|, not H*C.

The parsed numbers are in the per-window RevIN space of the context. The
squared error is computed after that RevIN is inverted, in the training-set
standardized space:

    e_{t,c} = z_{t,c} * sigma_c + mu_c - y_{t,c}

y is the full-precision standardized target. mu and sigma are the lookback
RevIN statistics, broadcast across time. The global scaler is not inverted.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

DECIMAL_PLACES = 3
FORMAT_PENALTY = -5.0
EMPTY_MSE_REWARD = -5.0
ADVANTAGE_EPS = 1e-4
DEFAULT_REVIN_EPS = 1e-5

NUMBER_PATTERN = r'-?(?:0|[1-9]\d*)\.\d{' + str(DECIMAL_PLACES) + r'}'
NUMBER_RE = re.compile(NUMBER_PATTERN + r'\Z')

_MATRIX_RE: dict[int, re.Pattern[str]] = {}


def _matrix_re(n_variables: int) -> re.Pattern[str]:
    if n_variables <= 0:
        raise ValueError('num_variables must be a positive integer')
    cached = _MATRIX_RE.get(n_variables)
    if cached is not None:
        return cached
    if n_variables == 1:
        row = NUMBER_PATTERN
    else:
        row = NUMBER_PATTERN + r'(?: ' + NUMBER_PATTERN + r'){' + str(n_variables - 1) + r'}'
    compiled = re.compile(r'\[' + row + r'(?:\n' + row + r')*\]\Z')
    _MATRIX_RE[n_variables] = compiled
    return compiled


def format_number(value: float) -> str:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('cannot serialize a non-finite number')
    text = '%.*f' % (DECIMAL_PLACES, number)
    if NUMBER_RE.fullmatch(text) is None:
        raise ValueError('serialization %r is outside the number grammar' % (text,))
    return text


def format_forecast(matrix: np.ndarray | Sequence[Sequence[float]]) -> str:
    rows = []
    width = None
    for row in matrix:
        values = [format_number(v) for v in row]
        if width is None:
            width = len(values)
        elif len(values) != width:
            raise ValueError('forecast rows must share one width')
        rows.append(' '.join(values))
    if not rows or width is None or width <= 0:
        raise ValueError('forecast must contain at least one row and one column')
    return '[' + '\n'.join(rows) + ']'


@dataclass(frozen=True)
class ParsedForecast:
    """format_ok is the character grammar. rows is empty when format_ok is false."""

    format_ok: bool
    rows: tuple[tuple[float, ...], ...]

    @property
    def n_rows(self) -> int:
        return len(self.rows)


def parse_forecast(text: Any, n_variables: int) -> ParsedForecast:
    """Parse one forecast. Leading and trailing whitespace is ignored.

    Any other deviation from Forecast_C returns format_ok False and no rows.
    """
    if n_variables <= 0:
        raise ValueError('num_variables must be a positive integer')
    if not isinstance(text, str):
        return ParsedForecast(False, ())
    raw = text.strip()
    if _matrix_re(n_variables).fullmatch(raw) is None:
        return ParsedForecast(False, ())
    rows = []
    for line in raw[1:-1].split('\n'):
        values = tuple(float(token) for token in line.split(' '))
        if len(values) != n_variables or any(not math.isfinite(v) for v in values):
            return ParsedForecast(False, ())
        rows.append(values)
    if not rows:
        return ParsedForecast(False, ())
    return ParsedForecast(True, tuple(rows))


def rejection_reason(text: Any, n_variables: int, horizon: int) -> Optional[str]:
    """None when the forecast is grammatical and has exactly `horizon` rows."""
    if horizon <= 0:
        raise ValueError('horizon must be a positive integer')
    parsed = parse_forecast(text, n_variables)
    if not parsed.format_ok:
        return 'forecast is outside the bracketed decimal grammar'
    if parsed.n_rows != horizon:
        return 'expected %d rows, found %d' % (horizon, parsed.n_rows)
    return None


def system_prompt(horizon: int, features: Sequence[str]) -> str:
    if horizon <= 0:
        raise ValueError('horizon must be a positive integer')
    if not features:
        raise ValueError('at least one variable is required')
    names = ', '.join(features)
    c = len(features)
    return (
        'You are a time series forecasting assistant. '
        'Forecast the next %d time steps for %d variables, in this order: %s. '
        'Write the forecast in the same per-window normalized units as the context. '
        'Return only the forecast. '
        'The forecast is an opening square bracket, then exactly %d rows separated '
        'by a newline, then a closing square bracket. '
        'Each row contains exactly %d numbers separated by a single space. '
        'Each number has an optional leading minus sign, no plus sign, no leading zeros, '
        'and exactly three digits after the decimal point. '
        'The first number follows the opening bracket immediately, and the closing '
        'bracket follows the last number immediately. '
        'Do not output timestamps, commas, or any other characters.'
        % (horizon, c, names, horizon, c)
    )


def context_message(timestamps: Sequence[Any], z_history: np.ndarray) -> str:
    lines = []
    for time_value, row in zip(timestamps, z_history):
        lines.append(str(time_value) + ' ' + ' '.join(format_number(v) for v in row))
    return '[Context (per-window RevIN-normalized data):\n' + '\n'.join(lines) + ']'


def fit_train_channel_scaler(x: np.ndarray, train_end: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and population std on rows [0, train_end).

    The standard deviation divides by the row count (ddof=0), as in
    sklearn.preprocessing.StandardScaler. A channel whose training std is 0
    uses scale 1, so a constant channel becomes 0 after centering.
    Rows at or after train_end are not used.
    """
    if train_end <= 0 or train_end > len(x):
        raise ValueError('train_end is outside the series')
    train = np.asarray(x[:train_end], dtype=np.float64)
    mean = train.mean(axis=0)
    std = train.std(axis=0, ddof=0)
    scale = np.where(std > 0.0, std, 1.0)
    return mean, scale


def window_revin(u_history: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Non-affine RevIN of one lookback window, independently per channel.

    For window x_{l,c} with l = 1..L,

        mu_c = mean_l x_{l,c}
        sigma_c = sqrt(mean_l (x_{l,c} - mu_c)^2 + eps)
        z_{l,c} = (x_{l,c} - mu_c) / sigma_c

    The second moment is the population moment (ddof=0). eps is inside the
    square root, matching torch.sqrt(var + eps), so a constant channel has
    sigma_c = sqrt(eps) and a zero normalized window. mu_c and sigma_c have
    shape (C,) and broadcast across time. Statistics use the lookback only.
    """
    if eps <= 0.0:
        raise ValueError('eps must be > 0')
    history = np.asarray(u_history, dtype=np.float64)
    if history.ndim != 2 or history.shape[0] == 0:
        raise ValueError('RevIN window must have shape [L, C] with L > 0')
    mean = history.mean(axis=0)
    variance = np.mean((history - mean) ** 2, axis=0)
    stdev = np.sqrt(variance + eps)
    return (history - mean) / stdev, mean, stdev


def standardized_errors(
    z_rows: Sequence[Sequence[float]],
    y_standardized: Sequence[Sequence[float]],
    revin_mean: Sequence[float],
    revin_std: Sequence[float],
) -> tuple[float, float, int]:
    """Sum of squares, sum of absolute errors, and count, in standardized space.

    z_rows is an aligned prefix of the horizon. Each RevIN value is mapped by
    e = z * sigma + mu - y before the error is accumulated.
    """
    mu = [float(v) for v in revin_mean]
    sigma = [float(v) for v in revin_std]
    c = len(mu)
    if c == 0 or len(sigma) != c:
        raise ValueError('RevIN mean and std must have the same positive length')
    if any((not math.isfinite(s)) or s <= 0.0 for s in sigma):
        raise ValueError('RevIN std must be finite and strictly positive')
    if any(not math.isfinite(m) for m in mu):
        raise ValueError('RevIN mean must be finite')
    if len(z_rows) > len(y_standardized):
        raise ValueError('parsed forecast is longer than the aligned target prefix')
    squares = []
    absolutes = []
    for t, row in enumerate(z_rows):
        target = y_standardized[t]
        if len(row) != c or len(target) != c:
            raise ValueError('target, RevIN statistics, and forecast width differ')
        for j, z_value in enumerate(row):
            y_value = float(target[j])
            if not math.isfinite(y_value) or not math.isfinite(float(z_value)):
                raise ValueError('non-finite target or forecast value')
            err = float(z_value) * sigma[j] + mu[j] - y_value
            squares.append(err * err)
            absolutes.append(abs(err))
    if not squares:
        raise ValueError('no positions to score')
    return math.fsum(squares), math.fsum(absolutes), len(squares)


@dataclass(frozen=True)
class Reward:
    format_reward: float
    length_reward: float
    mse_reward: float
    n_rows: int
    n_valid: int


def score_forecast(
    text: Any,
    target_standardized: Sequence[Sequence[float]],
    revin_mean: Sequence[float],
    revin_std: Sequence[float],
) -> Reward:
    """Format, length, and MSE rewards for one completion.

    target_standardized has shape [H, C] in the training-standardized space.
    """
    if len(target_standardized) == 0 or len(target_standardized[0]) == 0:
        raise ValueError('target must have shape [H, C] with H > 0 and C > 0')
    horizon = len(target_standardized)
    n_variables = len(target_standardized[0])
    if any(len(row) != n_variables for row in target_standardized):
        raise ValueError('target rows must share one width')
    parsed = parse_forecast(text, n_variables)
    if parsed.format_ok:
        n_rows = parsed.n_rows
        format_reward = 0.0
        prefix = parsed.rows[:horizon]
        sse, _, n_valid = standardized_errors(prefix, target_standardized, revin_mean, revin_std)
        mse_reward = -sse / n_valid
    else:
        n_rows = 0
        n_valid = 0
        format_reward = FORMAT_PENALTY
        mse_reward = EMPTY_MSE_REWARD
    length_reward = -abs(n_rows - horizon) / horizon
    return Reward(format_reward, length_reward, mse_reward, n_rows, n_valid)


def load_solution(solution: Any) -> dict[str, Any]:
    """Ground truth passed to the reward as a `solution` object or JSON string.

    Keys: target_standardized [H, C], revin_mean [C], revin_std [C],
    horizon, num_variables. The prompt never contains this object.
    """
    if isinstance(solution, str):
        try:
            solution = json.loads(solution)
        except json.JSONDecodeError as exc:
            raise ValueError('solution string is not JSON') from exc
    if not isinstance(solution, Mapping):
        raise ValueError('solution must be an object with the standardized target and RevIN statistics')
    try:
        target = solution['target_standardized']
        mu = solution['revin_mean']
        sigma = solution['revin_std']
        horizon = int(solution['horizon'])
        n_variables = int(solution['num_variables'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('solution is missing target_standardized, revin_mean, revin_std, horizon, or num_variables') from exc
    if horizon <= 0 or n_variables <= 0:
        raise ValueError('solution horizon and num_variables must be positive')
    if len(target) != horizon or any(len(row) != n_variables for row in target):
        raise ValueError('solution target shape does not match horizon and num_variables')
    if len(mu) != n_variables or len(sigma) != n_variables:
        raise ValueError('solution RevIN statistics do not match num_variables')
    return {
        'target_standardized': target,
        'revin_mean': mu,
        'revin_std': sigma,
    }


def completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Mapping) and isinstance(completion.get('content'), str):
        return completion['content']
    raise TypeError('completion must be a string or a message with string content')


def align_field(value: Any, n: int, name: str) -> list[Any]:
    if isinstance(value, str) or isinstance(value, Mapping):
        if n == 1:
            return [value]
        raise ValueError('%s must contain one entry per completion (expected %d)' % (name, n))
    if isinstance(value, (list, tuple)) and len(value) == n:
        return list(value)
    raise ValueError('%s: expected %d entries, got %s' % (name, n, type(value).__name__))


def score_completions(completions: Sequence[Any], solution: Any) -> list[Reward]:
    if isinstance(completions, str) or isinstance(completions, Mapping):
        completions = [completions]
    n = len(completions)
    solutions = align_field(solution, n, 'solution')
    rewards = []
    for completion, one_solution in zip(completions, solutions):
        payload = load_solution(one_solution)
        rewards.append(score_forecast(completion_text(completion), **payload))
    return rewards


def make_solution(
    target_standardized: np.ndarray,
    revin_mean: np.ndarray,
    revin_std: np.ndarray,
) -> dict[str, Any]:
    target = np.asarray(target_standardized, dtype=np.float64)
    mu = np.asarray(revin_mean, dtype=np.float64)
    sigma = np.asarray(revin_std, dtype=np.float64)
    if target.ndim != 2 or mu.shape != (target.shape[1],) or sigma.shape != (target.shape[1],):
        raise ValueError('solution arrays must have shapes [H, C], [C], [C]')
    if not np.isfinite(target).all() or not np.isfinite(mu).all() or not np.isfinite(sigma).all():
        raise ValueError('solution arrays must be finite')
    if np.any(sigma <= 0.0):
        raise ValueError('RevIN std must be strictly positive')
    return {
        'target_standardized': target.tolist(),
        'revin_mean': mu.tolist(),
        'revin_std': sigma.tolist(),
        'horizon': int(target.shape[0]),
        'num_variables': int(target.shape[1]),
    }


def prompt_messages(system: str, user: str, assistant: Optional[str] = None) -> list[dict[str, str]]:
    messages = [
        {'role': 'system', 'content': system},
        {'role': 'user', 'content': user},
    ]
    if assistant is not None:
        messages.append({'role': 'assistant', 'content': assistant})
    return messages


def grpo_record(messages: Sequence[Mapping[str, str]], solution: Mapping[str, Any], sample_id: str) -> dict[str, Any]:
    """Prompt plus a solution column. The assistant target is not part of the prompt."""
    prompt = []
    for message in messages:
        if message.get('role') == 'assistant':
            continue
        if message.get('role') not in ('system', 'user') or not isinstance(message.get('content'), str):
            raise ValueError('GRPO prompt messages must be system and user strings')
        prompt.append({'role': message['role'], 'content': message['content']})
    if [m['role'] for m in prompt] != ['system', 'user']:
        raise ValueError('GRPO prompt must be one system turn followed by one user turn')
    return {
        'sample_id': sample_id,
        'messages': prompt,
        'solution': json.dumps(dict(solution), ensure_ascii=False, allow_nan=False),
    }


def per_sample_mse(
    text: Any,
    target_standardized: Sequence[Sequence[float]],
    revin_mean: Sequence[float],
    revin_std: Sequence[float],
) -> Optional[float]:
    """Standardized MSE of a complete H-by-C forecast, else None."""
    horizon = len(target_standardized)
    n_variables = len(revin_std)
    if rejection_reason(text, n_variables, horizon) is not None:
        return None
    parsed = parse_forecast(text, n_variables)
    sse, _, n_valid = standardized_errors(parsed.rows, target_standardized, revin_mean, revin_std)
    return sse / n_valid


def is_bad_case(mse: Optional[float], threshold: float) -> bool:
    """True when the forecast is not a complete matrix or its standardized MSE exceeds threshold."""
    if mse is None:
        return True
    return mse > threshold


def group_advantages(rewards: Sequence[float], eps: float = ADVANTAGE_EPS) -> list[float]:
    """Group-relative advantage used by ms-swift GRPO when scale_rewards is on.

    ms-swift 3.9 (swift/trainers/rlhf_trainer/grpo_trainer.py) forms one scalar
    reward per completion by summing the reward functions with weight 1, then
    computes, for a group of size G,

        A_i = (R_i - mean) / (s + 1e-4)

    when scale_rewards is true (the default). s is torch.std along the group,
    whose default correction is 1, i.e. the sample standard deviation
    (divide by G - 1). The mean divides by G.

    If s is 0, the numerator is 0 as well, so every advantage is 0. A group of
    size 1 has an undefined sample standard deviation; torch.std would return
    NaN, and the advantage is defined here to be 0. Training uses
    num_generations greater than 1.
    """
    if eps < 0.0:
        raise ValueError('eps must be >= 0')
    values = [float(r) for r in rewards]
    n = len(values)
    if n == 0:
        return []
    if any(not math.isfinite(r) for r in values):
        raise ValueError('rewards must be finite')
    if n == 1:
        return [0.0]
    mean = math.fsum(values) / n
    centered = [r - mean for r in values]
    variance = math.fsum(c * c for c in centered) / (n - 1)
    std = math.sqrt(variance)
    if std == 0.0:
        return [0.0] * n
    scale = std + eps
    return [c / scale for c in centered]
