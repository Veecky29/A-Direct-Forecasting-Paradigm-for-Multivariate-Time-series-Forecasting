"""Checks for the forecast grammar, the rewards, and the standardized metric."""

from __future__ import annotations

import argparse
import importlib.machinery
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import forecast_protocol as fp
import preprocessing

filtering = importlib.machinery.SourceFileLoader(
    'filtering_script', str(Path(__file__).with_name('filtering'))
).load_module()
filter_run = filtering.run


class GrammarTests(unittest.TestCase):
    def test_round_trip_accepts_minus_and_three_decimals(self):
        matrix = [[0.1, -1.2, 10.0], [-0.0004, 0.0, 12.3454]]
        text = fp.format_forecast(matrix)
        self.assertEqual(text, '[0.100 -1.200 10.000\n-0.000 0.000 12.345]')
        parsed = fp.parse_forecast(' \n' + text + '\n', 3)
        self.assertTrue(parsed.format_ok)
        self.assertEqual(parsed.n_rows, 2)
        self.assertIsNone(fp.rejection_reason(text, 3, 2))

    def test_rejects_characters_outside_the_grammar(self):
        good = '[0.500 -2.000\n0.000 1.000]'
        rejected = [
            '0.500 -2.000\n0.000 1.000',
            '[00.500 -2.000\n0.000 1.000]',
            '[+0.500 -2.000\n0.000 1.000]',
            '[0.50 -2.000\n0.000 1.000]',
            '[0.500  -2.000\n0.000 1.000]',
            '[ 0.500 -2.000\n0.000 1.000]',
            '[0.500 -2.000\n0.000 1.000 ]',
            '[0.500 -2.000\n]',
            'The forecast is ' + good,
            good + ' done',
            '[0.500, -2.000\n0.000, 1.000]',
            '[0.500]',
            '[]',
            '',
            12,
        ]
        for text in rejected:
            parsed = fp.parse_forecast(text, 2)
            self.assertFalse(parsed.format_ok, text)
            self.assertEqual(parsed.rows, ())

    def test_prompt_states_the_same_constraints(self):
        prompt = fp.system_prompt(4, ['HUFL', 'OT'])
        for fragment in (
            'exactly 4 rows',
            'exactly 2 numbers',
            'square bracket',
            'minus',
            'three digits',
            'single space',
            'same per-window normalized units',
            'Do not output timestamps',
        ):
            self.assertIn(fragment, prompt)
        self.assertNotIn('+', prompt)


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.mu = [0.0, 0.0]
        self.sigma = [2.0, 0.5]
        self.y = [[1.0, -1.0], [0.0, 0.5]]

    def test_exact_prefix_uses_omega_not_full_horizon(self):
        # z = (y - mu) / sigma. One perfect row of a two-row target.
        text = '[0.500 -2.000]'
        reward = fp.score_forecast(text, self.y, self.mu, self.sigma)
        self.assertEqual(reward.format_reward, 0.0)
        self.assertEqual(reward.length_reward, -0.5)
        self.assertEqual(reward.n_valid, 2)
        self.assertEqual(reward.mse_reward, 0.0)

    def test_error_is_in_standardized_space_and_denominator_is_omega(self):
        text = '[0.600 -2.000]'
        reward = fp.score_forecast(text, self.y, self.mu, self.sigma)
        # pred = 0.6 * 2 + 0 = 1.2; error 0.2; square 0.04; |Omega| = 2.
        self.assertAlmostEqual(reward.mse_reward, -0.04 / 2)
        self.assertEqual(reward.n_valid, 2)

    def test_long_forecast_truncates_and_keeps_alignment(self):
        text = '[0.500 -2.000\n0.000 1.000\n9.000 9.000]'
        reward = fp.score_forecast(text, self.y, self.mu, self.sigma)
        self.assertEqual(reward.n_rows, 3)
        self.assertEqual(reward.n_valid, 4)
        self.assertEqual(reward.length_reward, -0.5)
        self.assertEqual(reward.mse_reward, 0.0)

    def test_swapped_rows_are_not_realigned(self):
        aligned = '[0.500 -2.000\n0.000 1.000]'
        swapped = '[0.000 1.000\n0.500 -2.000]'
        good = fp.score_forecast(aligned, self.y, self.mu, self.sigma)
        bad = fp.score_forecast(swapped, self.y, self.mu, self.sigma)
        self.assertEqual(good.mse_reward, 0.0)
        self.assertLess(bad.mse_reward, 0.0)

    def test_empty_and_partial_rows_have_empty_omega(self):
        for text in ('', '[]', '[0.500]', 'not a forecast', '[0.500 -2.000\n0.000]'):
            reward = fp.score_forecast(text, self.y, self.mu, self.sigma)
            self.assertEqual(reward.format_reward, fp.FORMAT_PENALTY)
            self.assertEqual(reward.length_reward, -1.0)
            self.assertEqual(reward.mse_reward, fp.EMPTY_MSE_REWARD)
            self.assertEqual(reward.n_rows, 0)
            self.assertEqual(reward.n_valid, 0)

    def test_complete_reward_matches_evaluation_mse(self):
        text = fp.format_forecast([[0.5, -2.0], [0.25, 1.0]])
        reward = fp.score_forecast(text, self.y, self.mu, self.sigma)
        mse = fp.per_sample_mse(text, self.y, self.mu, self.sigma)
        self.assertIsNotNone(mse)
        self.assertAlmostEqual(reward.mse_reward, -mse)
        self.assertIsNone(fp.per_sample_mse('[0.500 -2.000]', self.y, self.mu, self.sigma))

    def test_quantized_assistant_string_matches_inverse_revin_error(self):
        mu = np.array([1.5, -0.25])
        sigma = np.array([2.0, 0.5])
        y = np.array([[1.0, -1.0], [0.2, 0.4], [-0.3, 0.1]])
        z = (y - mu) / sigma
        text = fp.format_forecast(z)
        parsed = fp.parse_forecast(text, 2)
        sse, sae, n = fp.standardized_errors(parsed.rows, y, mu, sigma)
        manual = 0.0
        count = 0
        for t in range(3):
            for c in range(2):
                z_hat = float(fp.format_number(z[t, c]))
                err = z_hat * sigma[c] + mu[c] - y[t, c]
                manual += err * err
                count += 1
        self.assertEqual(n, count)
        self.assertAlmostEqual(sse, manual)
        self.assertGreaterEqual(sae, 0.0)


class NormalizationTests(unittest.TestCase):
    def test_scaler_uses_training_rows_and_unit_scale_for_zero_variance(self):
        x = np.array([
            [1.0, 5.0],
            [1.0, 7.0],
            [1.0, 9.0],
            [1000.0, -1000.0],
        ])
        mean, scale = fp.fit_train_channel_scaler(x, 3)
        self.assertTrue(np.allclose(mean, [1.0, 7.0]))
        self.assertEqual(scale[0], 1.0)
        self.assertAlmostEqual(scale[1], np.std([5.0, 7.0, 9.0], ddof=0))

    def test_revin_eps_inside_sqrt_and_time_broadcast(self):
        eps = 1e-5
        history = np.array([[1.0, 2.0], [1.0, 4.0], [1.0, 6.0]])
        z, mu, sigma = fp.window_revin(history, eps)
        self.assertTrue(np.allclose(mu, [1.0, 4.0]))
        self.assertAlmostEqual(sigma[0], math.sqrt(eps))
        self.assertTrue(np.allclose(z[:, 0], 0.0))
        centered = history[:, 1] - 4.0
        expected = math.sqrt(np.mean(centered ** 2) + eps)
        self.assertAlmostEqual(sigma[1], expected)
        self.assertTrue(np.allclose(z[:, 1], centered / expected))

    def test_group_advantage_uses_sample_std_and_zero_variance(self):
        rewards = [1.0, 2.0, 3.0]
        mean = 2.0
        std = math.sqrt((1.0 + 0.0 + 1.0) / 2.0)
        expected = [(r - mean) / (std + fp.ADVANTAGE_EPS) for r in rewards]
        self.assertTrue(np.allclose(fp.group_advantages(rewards), expected))
        # Population std is smaller; this locks the sample convention.
        population = math.sqrt((1.0 + 0.0 + 1.0) / 3.0)
        self.assertNotAlmostEqual(std, population)
        self.assertEqual(fp.group_advantages([4.0, 4.0, 4.0, 4.0]), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(fp.group_advantages([5.0]), [0.0])
        higher = fp.group_advantages([0.0, 1.0])
        self.assertLess(higher[0], 0.0)
        self.assertGreater(higher[1], 0.0)


class PipelineTests(unittest.TestCase):
    def _write_csv(self, path: Path):
        # Train rows are constant on column b. A later spike must not enter the scaler.
        lines = ['date,a,b']
        for i in range(40):
            b = 3.0 if i < 28 else 1000.0 + i
            lines.append('2020-01-%02d,%s,%s' % (i + 1, 10.0 + i, b))
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    def test_prepare_keeps_targets_out_of_prompts_and_scores_canonical_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / 'series.csv'
            self._write_csv(csv_path)
            prefix = root / 'ett'
            preprocessing.run_prepare(argparse.Namespace(
                data_path=str(csv_path),
                sheet=0,
                time_col='date',
                feature_cols=['a', 'b'],
                lookback=4,
                horizon=3,
                stride=5,
                out_prefix=str(prefix),
                train_ratio=0.7,
                val_ratio=0.1,
                eps=1e-5,
                decimals=3,
            ))
            self.assertFalse((root / 'ett_test_sft.jsonl').exists())
            train_sft = (root / 'ett_train_sft.jsonl').read_text(encoding='utf-8')
            train_inputs = (root / 'ett_train_inputs.jsonl').read_text(encoding='utf-8')
            self.assertNotIn('"assistant"', train_inputs)
            for line in train_sft.splitlines():
                record = json.loads(line)
                roles = [m['role'] for m in record['messages']]
                self.assertEqual(roles, ['system', 'user', 'assistant'])
                assistant = record['messages'][-1]['content']
                self.assertNotIn(assistant, train_inputs)
                self.assertIsNone(fp.rejection_reason(assistant, 2, 3))
                blob = json.dumps(record['messages'][:2])
                self.assertNotIn(assistant, blob)

            with np.load(str(prefix) + '_standardized_data.npz') as npz:
                scale = np.array(npz['train_scale'])
                train_end = int(npz['train_end'])
            self.assertEqual(train_end, 28)
            self.assertEqual(scale[1], 1.0)

            refs = [json.loads(line) for line in (root / 'ett_test_references.jsonl').read_text().splitlines()]
            inputs = [json.loads(line) for line in (root / 'ett_test_inputs.jsonl').read_text().splitlines()]
            preds = []
            for ref, src in zip(refs, inputs):
                self.assertEqual([m['role'] for m in src['messages']], ['system', 'user'])
                self.assertNotIn('solution', src)
                sol = ref['solution']
                z = (np.array(sol['target_standardized']) - np.array(sol['revin_mean'])) / np.array(sol['revin_std'])
                preds.append({'sample_id': ref['sample_id'], 'output': fp.format_forecast(z)})
            pred_path = root / 'preds.jsonl'
            pred_path.write_text(''.join(json.dumps(p) + '\n' for p in preds), encoding='utf-8')
            preprocessing.run_evaluate(argparse.Namespace(
                out_prefix=str(prefix),
                predictions=str(pred_path),
                split='test',
                invalid_policy='error',
            ))
            metrics = json.loads((root / 'ett_test_scores.json').read_text())
            self.assertEqual(metrics['invalid_samples'], 0)
            self.assertGreaterEqual(metrics['mse_standardized'], 0.0)
            # Three-decimal RevIN numerals leave a small standardized residual.
            # A missing inverse transform on this series is orders of magnitude larger.
            self.assertLess(metrics['mse_standardized'], 0.05)
            protocol = json.loads((root / 'ett_protocol.json').read_text())
            self.assertEqual(protocol['splits_target_rows_half_open']['train'], [0, 28])
            self.assertEqual(protocol['splits_target_rows_half_open']['val'], [28, 32])
            self.assertEqual(protocol['splits_target_rows_half_open']['test'], [32, 40])

            # One malformed test forecast is rejected under the default policy.
            preds[0]['output'] = '0.100 0.200\n0.100 0.200\n0.100 0.200'
            pred_path.write_text(''.join(json.dumps(p) + '\n' for p in preds), encoding='utf-8')
            with self.assertRaises(ValueError):
                preprocessing.run_evaluate(argparse.Namespace(
                    out_prefix=str(prefix),
                    predictions=str(pred_path),
                    split='test',
                    invalid_policy='error',
                ))

    def test_filtering_keeps_bad_train_cases_without_the_answer_in_the_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / 'series.csv'
            self._write_csv(csv_path)
            prefix = root / 'ett'
            preprocessing.run_prepare(argparse.Namespace(
                data_path=str(csv_path),
                sheet=0,
                time_col='date',
                feature_cols=['a', 'b'],
                lookback=4,
                horizon=3,
                stride=5,
                out_prefix=str(prefix),
                train_ratio=0.7,
                val_ratio=0.1,
                eps=1e-5,
                decimals=3,
            ))
            refs = [json.loads(line) for line in Path(str(prefix) + '_train_references.jsonl').read_text().splitlines()]
            inputs = [json.loads(line) for line in Path(str(prefix) + '_train_inputs.jsonl').read_text().splitlines()]
            sft = [json.loads(line) for line in Path(str(prefix) + '_train_sft.jsonl').read_text().splitlines()]
            preds = []
            for i, (ref, row) in enumerate(zip(refs, sft)):
                if i == 0:
                    text = 'maybe 1.000, 2.000'
                elif i == 1:
                    text = row['messages'][-1]['content']
                else:
                    width = ref['num_variables']
                    text = fp.format_forecast(np.full((ref['horizon'], width), 50.0))
                preds.append({'sample_id': ref['sample_id'], 'response': text})
            pred_path = root / 'train_preds.jsonl'
            pred_path.write_text(''.join(json.dumps(p) + '\n' for p in preds), encoding='utf-8')
            out_path = root / 'grpo.jsonl'
            filter_run(argparse.Namespace(
                inputs=str(prefix) + '_train_inputs.jsonl',
                references=str(prefix) + '_train_references.jsonl',
                standardized=str(prefix) + '_standardized_data.npz',
                predictions=str(pred_path),
                output=str(out_path),
                threshold=0.2,
            ))
            kept = [json.loads(line) for line in out_path.read_text().splitlines()]
            kept_ids = {row['sample_id'] for row in kept}
            self.assertIn(refs[0]['sample_id'], kept_ids)
            self.assertNotIn(refs[1]['sample_id'], kept_ids)
            self.assertIn(refs[2]['sample_id'], kept_ids)
            for row in kept:
                self.assertEqual([m['role'] for m in row['messages']], ['system', 'user'])
                blob = json.dumps(row['messages'])
                self.assertNotIn('target_standardized', blob)
                rewards = fp.score_completions([row['messages'][0]], row['solution'])
                # Scoring the prompt itself is not the point; the solution must load.
                self.assertEqual(len(rewards), 1)
                loaded = fp.load_solution(row['solution'])
                self.assertEqual(len(loaded['target_standardized']), refs[0]['horizon'])
            self.assertEqual(inputs[0]['sample_id'], refs[0]['sample_id'])

            test_refs = str(prefix) + '_test_references.jsonl'
            with self.assertRaises(SystemExit):
                filter_run(argparse.Namespace(
                    inputs=str(prefix) + '_test_inputs.jsonl',
                    references=test_refs,
                    standardized=str(prefix) + '_standardized_data.npz',
                    predictions=str(pred_path),
                    output=str(root / 'nope.jsonl'),
                    threshold=0.2,
                ))


class PluginTests(unittest.TestCase):
    def test_components_follow_the_shared_score(self):
        solution = fp.make_solution(
            np.array([[0.0, 0.0], [1.0, -1.0]]),
            np.array([0.0, 0.0]),
            np.array([1.0, 2.0]),
        )
        text = '[0.000 0.000\n1.000 -0.500]'
        import plugin_MTRS
        self.assertIs(plugin_MTRS.ORM, None)
        batch = plugin_MTRS._component([text, 'nope'], [solution, json.dumps(solution)], 2)
        direct = fp.score_completions([text, 'nope'], [solution, solution])
        self.assertEqual(batch, [reward.mse_reward for reward in direct])
        self.assertEqual(plugin_MTRS._component([{'content': text}], solution, 0), [0.0])


if __name__ == '__main__':
    unittest.main()
