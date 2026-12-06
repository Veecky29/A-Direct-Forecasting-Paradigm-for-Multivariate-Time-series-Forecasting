"""Build normalized forecasting jsonl files and score completed forecasts.

Two normalizations are applied in order. A per-channel StandardScaler is fit
on the training rows only (population standard deviation; a zero scale is
replaced by 1). Each window is then RevIN-normalized on that standardized
lookback. The model reads and writes the RevIN space. Metrics invert RevIN
and stay in the training-standardized space.

The assistant string and the evaluator share the grammar in forecast_protocol.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_protocol import (
    DECIMAL_PLACES,
    context_message,
    fit_train_channel_scaler,
    format_forecast,
    make_solution,
    parse_forecast,
    prompt_messages,
    rejection_reason,
    standardized_errors,
    system_prompt,
    window_revin,
)

DEFAULT_FEATURES = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']


def write_jsonl_line(handle, value: dict) -> None:
    handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def load_dataframe(path: str, sheet: str | int) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError('Input file not found: %s' % p)
    if p.suffix.lower() in ('.xlsx', '.xls'):
        return pd.read_excel(p, sheet_name=sheet)
    if p.suffix.lower() == '.csv':
        return pd.read_csv(p)
    raise ValueError('Input must be an .xlsx, .xls or .csv file')


def target_start_indices(segment_start: int, segment_end: int, lookback: int, horizon: int, stride: int):
    """Forecast origins whose target lies entirely inside one chronological split.

    The lookback may extend into the previous split. It does not extend into
    the target, and the target does not cross the end of the split.
    """
    first = max(lookback, segment_start)
    last = segment_end - horizon
    if first <= last:
        yield from range(first, last + 1, stride)


def make_record(
    split: str,
    t0: int,
    u: np.ndarray,
    timestamps: np.ndarray,
    features: list[str],
    lookback: int,
    horizon: int,
    eps: float,
    include_assistant: bool,
) -> tuple[dict, dict]:
    hist_idx = t0 - lookback
    z_hist, mu, sigma = window_revin(u[hist_idx:t0], eps)
    target_std = u[t0:t0 + horizon]
    # The assistant string is the canonical rounding of the window-RevIN target.
    z_target = (target_std - mu) / sigma
    assistant = format_forecast(z_target)
    parsed = parse_forecast(assistant, len(features))
    if not parsed.format_ok or parsed.n_rows != horizon:
        raise RuntimeError('serialized forecast is outside the evaluation grammar')
    sid = '%s_%08d_L%d_H%d' % (split, t0, lookback, horizon)
    system = system_prompt(horizon, features)
    user = context_message(timestamps[hist_idx:t0], z_hist)
    record = {
        'sample_id': sid,
        'messages': prompt_messages(system, user, assistant if include_assistant else None),
    }
    ref = {
        'sample_id': sid,
        'split': split,
        'target_row_start': int(t0),
        'target_row_end_exclusive': int(t0 + horizon),
        'window_mean_in_standardized_space': mu.tolist(),
        'window_std_in_standardized_space': sigma.tolist(),
        'horizon': horizon,
        'num_variables': len(features),
    }
    # Private reference. Not written into the prompt.
    ref['solution'] = make_solution(target_std, mu, sigma)
    return record, ref


def run_prepare(args: argparse.Namespace) -> None:
    if args.lookback <= 0 or args.horizon <= 0 or args.stride <= 0:
        raise ValueError('lookback, horizon and stride must be positive')
    if args.eps <= 0:
        raise ValueError('eps must be > 0')
    if args.decimals != DECIMAL_PLACES:
        raise ValueError('the forecast grammar uses exactly %d decimal places' % DECIMAL_PLACES)
    if not (0 < args.train_ratio < 1 and 0 <= args.val_ratio < 1):
        raise ValueError('Invalid train_ratio or val_ratio')
    if args.train_ratio + args.val_ratio >= 1:
        raise ValueError('train_ratio + val_ratio must be below 1')

    df = load_dataframe(args.data_path, args.sheet)
    required = [args.time_col, *args.feature_cols]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError('Missing columns: %s; found: %s' % (missing, list(df.columns)))
    timestamps = df[args.time_col].astype(str).to_numpy()
    x = df[args.feature_cols].apply(pd.to_numeric, errors='raise').to_numpy(dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError('NaN or infinity in input values; handle missing data first')
    n, c = x.shape
    # floor(n * ratio) after a tiny offset so binary fractions such as 0.7+0.1 land on the intended row.
    train_end = int(math.floor(n * args.train_ratio + 1e-9))
    val_end = int(math.floor(n * (args.train_ratio + args.val_ratio) + 1e-9))
    if args.val_ratio == 0:
        val_end = train_end
    if train_end <= args.lookback + args.horizon:
        raise ValueError('Training section too short for lookback + horizon')
    if n - val_end < args.horizon:
        raise ValueError('Test section too short for forecast horizon')
    if args.val_ratio > 0 and val_end - train_end < args.horizon:
        raise ValueError('Validation section too short for forecast horizon')

    train_mean, train_scale = fit_train_channel_scaler(x, train_end)
    u = (x - train_mean) / train_scale
    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        '%s_standardized_data.npz' % prefix,
        data_std=u.astype(np.float64),
        train_mean=train_mean,
        train_scale=train_scale,
        train_end=np.int64(train_end),
        val_end=np.int64(val_end),
        feature_cols=np.array(args.feature_cols),
    )

    boundaries = {
        'train': (0, train_end),
        'val': (train_end, val_end),
        'test': (val_end, n),
    }
    counts = {}
    for split, (seg_start, seg_end) in boundaries.items():
        if seg_start == seg_end:
            continue
        input_path = '%s_%s_inputs.jsonl' % (prefix, split)
        ref_path = '%s_%s_references.jsonl' % (prefix, split)
        sft_path = '%s_%s_sft.jsonl' % (prefix, split)
        counts[split] = 0
        emit_sft = split != 'test'
        with open(input_path, 'w', encoding='utf-8') as fout, \
             open(ref_path, 'w', encoding='utf-8') as fre:
            sf = open(sft_path, 'w', encoding='utf-8') if emit_sft else None
            try:
                for t0 in target_start_indices(seg_start, seg_end, args.lookback, args.horizon, args.stride):
                    if not (seg_start <= t0 and t0 + args.horizon <= seg_end and 0 <= t0 - args.lookback < t0):
                        raise RuntimeError('window crosses its target split: %s t0=%d' % (split, t0))
                    rec, ref = make_record(
                        split, t0, u, timestamps, args.feature_cols,
                        args.lookback, args.horizon, args.eps, emit_sft,
                    )
                    if sf is not None:
                        write_jsonl_line(sf, {
                            'sample_id': rec['sample_id'],
                            'messages': rec['messages'],
                        })
                    roles = [m['role'] for m in rec['messages']]
                    if emit_sft and roles != ['system', 'user', 'assistant']:
                        raise RuntimeError('SFT record is missing the assistant turn')
                    # Inference prompts do not carry the assistant target.
                    prompt_messages_only = [m for m in rec['messages'] if m['role'] != 'assistant']
                    write_jsonl_line(fout, {
                        'sample_id': rec['sample_id'],
                        'messages': prompt_messages_only,
                    })
                    write_jsonl_line(fre, ref)
                    counts[split] += 1
            finally:
                if sf is not None:
                    sf.close()

    summary = {
        'original_data_path': str(Path(args.data_path).resolve()),
        'n_rows': n,
        'num_features': c,
        'feature_order': args.feature_cols,
        'lookback': args.lookback,
        'horizon': args.horizon,
        'stride': args.stride,
        'fit_scaler_rows': [0, train_end],
        'splits_target_rows_half_open': {key: list(value) for key, value in boundaries.items()},
        'split_row_date_ranges': {
            key: [str(timestamps[start]), str(timestamps[end - 1])] if start < end else []
            for key, (start, end) in boundaries.items()
        },
        'sample_counts': counts,
        'train_standardizer_mean': train_mean.tolist(),
        'train_standardizer_scale': train_scale.tolist(),
        'scaler': 'population std (ddof=0) on training rows; zero std is replaced by 1',
        'revin_eps_inside_sqrt': args.eps,
        'revin_statistics': 'per sample, per channel, along the lookback axis only; population second moment',
        'revin_zero_variance': 'sigma = sqrt(eps)',
        'prompt_numeric_scale': 'window RevIN of training-standardized values',
        'sft_assistant_scale': 'window RevIN, rounded to the 3-decimal forecast grammar',
        'evaluation_scale': 'training-set standardized values after inverse window RevIN',
        'forecast_grammar': '[row(\\n row)*] with an optional minus and exactly 3 decimal places',
        'test_predictions_are_excluded_from_prompts': True,
    }
    with open('%s_protocol.json' % prefix, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({
        'prefix': str(prefix),
        'row_boundaries': summary['splits_target_rows_half_open'],
        'counts': counts,
        'scoring_scale': summary['evaluation_scale'],
    }, ensure_ascii=False, indent=2))


def iter_jsonl(path: Path):
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError('Invalid JSON at %s:%d' % (path, line_no)) from exc


def prediction_text(record: dict) -> str:
    for key in ('output', 'response', 'prediction'):
        if isinstance(record.get(key), str):
            return record[key]
    messages = record.get('messages')
    if isinstance(messages, list) and messages:
        last = messages[-1]
        if isinstance(last, dict) and last.get('role') == 'assistant' and isinstance(last.get('content'), str):
            return last['content']
    raise ValueError('prediction record has no output string')


def run_evaluate(args: argparse.Namespace) -> None:
    prefix = Path(args.out_prefix)
    with np.load('%s_standardized_data.npz' % prefix, allow_pickle=False) as npz:
        u = np.array(npz['data_std'], dtype=np.float64)
    refpath = Path('%s_%s_references.jsonl' % (prefix, args.split))
    refs = {r['sample_id']: r for r in iter_jsonl(refpath)}
    if not refs:
        raise ValueError('No reference samples in %s' % refpath)
    preds = {}
    pred_rows = list(iter_jsonl(Path(args.predictions)))
    if pred_rows and all(p.get('sample_id') for p in pred_rows):
        for record in pred_rows:
            sid = record['sample_id']
            if sid in preds:
                raise ValueError('Duplicate prediction sample_id: %s' % sid)
            preds[sid] = prediction_text(record)
    elif len(pred_rows) == len(refs):
        for ref, record in zip(refs.values(), pred_rows):
            preds[ref['sample_id']] = prediction_text(record)
    else:
        raise ValueError('Predictions need sample_id, or one row per reference in the same order')
    missing = set(refs) - set(preds)
    extra = set(preds) - set(refs)
    if missing or extra:
        raise ValueError(
            'Prediction/reference ID mismatch: missing=%d, extra=%d' % (len(missing), len(extra))
        )

    sum_sq = 0.0
    sum_abs = 0.0
    n_elements = 0
    invalid = []
    per_sample = []
    for sid, ref in refs.items():
        reason = rejection_reason(preds[sid], ref['num_variables'], ref['horizon'])
        if reason is not None:
            invalid.append((sid, reason))
            if args.invalid_policy == 'error':
                raise ValueError('Invalid prediction sample %s: %s' % (sid, reason))
            continue
        parsed = parse_forecast(preds[sid], ref['num_variables'])
        start, end = ref['target_row_start'], ref['target_row_end_exclusive']
        true_std = u[start:end]
        # Invert window RevIN only. Metrics stay on the training-standardized scale.
        sse, sae, n = standardized_errors(
            parsed.rows,
            true_std,
            ref['window_mean_in_standardized_space'],
            ref['window_std_in_standardized_space'],
        )
        sum_sq += sse
        sum_abs += sae
        n_elements += n
        per_sample.append({'sample_id': sid, 'mse': sse / n, 'mae': sae / n})
    if not n_elements:
        raise ValueError('No valid predictions to score')
    metrics = {
        'split': args.split,
        'total_samples': len(refs),
        'scored_samples': len(per_sample),
        'invalid_samples': len(invalid),
        'valid_rate': len(per_sample) / len(refs),
        'mse_standardized': sum_sq / n_elements,
        'mae_standardized': sum_abs / n_elements,
        'evaluation_definition': (
            'parse the canonical H-by-C forecast; invert window RevIN; '
            'compare with the full-precision training-standardized target; '
            'mean over scored scalar positions'
        ),
        'invalid_policy': args.invalid_policy,
    }
    with open('%s_%s_scores.json' % (prefix, args.split), 'w', encoding='utf-8') as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    with open('%s_%s_per_sample_scores.csv' % (prefix, args.split), 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['sample_id', 'mse', 'mae'])
        writer.writeheader()
        writer.writerows(per_sample)
    if invalid:
        with open('%s_%s_invalid_predictions.jsonl' % (prefix, args.split), 'w', encoding='utf-8') as handle:
            for sid, reason in invalid:
                write_jsonl_line(handle, {'sample_id': sid, 'reason': reason})
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if invalid:
        print(
            'WARNING: invalid outputs were omitted from the averages. '
            'The invalid count is part of the result; the averages cover the grammatical forecasts only.'
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare', help='Create normalized SFT and inference files')
    prep.add_argument('--data-path', required=True, help='Original .xlsx / .csv in physical units')
    prep.add_argument('--sheet', default=0, help='Excel sheet name or index (default 0)')
    prep.add_argument('--time-col', default='date')
    prep.add_argument('--feature-cols', nargs='+', default=DEFAULT_FEATURES)
    prep.add_argument('--lookback', type=int, default=96)
    prep.add_argument('--horizon', type=int, default=96)
    prep.add_argument('--stride', type=int, default=1)
    prep.add_argument('--out-prefix', required=True)
    prep.add_argument('--train-ratio', type=float, default=0.7)
    prep.add_argument('--val-ratio', type=float, default=0.1)
    prep.add_argument('--eps', type=float, default=1e-5)
    prep.add_argument('--decimals', type=int, default=DECIMAL_PLACES)
    eva = sub.add_parser('evaluate', help='Score outputs after inverse window RevIN')
    eva.add_argument('--out-prefix', required=True, help='Same path prefix used in prepare')
    eva.add_argument('--predictions', required=True, help='JSONL with sample_id and output, or one row per reference')
    eva.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    eva.add_argument(
        '--invalid-policy',
        choices=['error', 'skip'],
        default='error',
        help='error rejects a split that contains a non-canonical forecast; skip drops those rows from the mean',
    )
    return parser


def main():
    args = build_parser().parse_args()
    if args.command == 'prepare':
        if isinstance(args.sheet, str) and args.sheet.isdecimal():
            args.sheet = int(args.sheet)
        run_prepare(args)
    else:
        run_evaluate(args)


if __name__ == '__main__':
    main()
