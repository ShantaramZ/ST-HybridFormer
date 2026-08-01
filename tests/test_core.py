import unittest
from dataclasses import FrozenInstanceError

import numpy as np
import torch

from st_hybridformer import (
    ModelConfig,
    STHybridFormer,
    causal_prefix_mean,
    causal_vote,
    fuse_dual_gain,
    predict_probabilities,
    window_signals,
)


class ConfigAndModelTests(unittest.TestCase):
    def test_default_model_parameter_count(self) -> None:
        model = STHybridFormer(ModelConfig())
        self.assertEqual(
            sum(parameter.numel() for parameter in model.parameters()),
            4_085_458,
        )

    def test_configuration_is_frozen(self) -> None:
        config = ModelConfig()
        with self.assertRaises(FrozenInstanceError):
            config.sequence_length = 1_024


class PreprocessingTests(unittest.TestCase):
    def test_dual_gain_fusion_switches_persistently(self) -> None:
        high_output = np.array([2.0, 10.0, 2.0], dtype=np.float32)
        low_output = np.array([0.2, 0.4, 0.6], dtype=np.float32)
        fused, switched = fuse_dual_gain(high_output, low_output)
        np.testing.assert_allclose(fused, [0.1, 0.2, 0.3])
        self.assertTrue(switched)

        next_chunk, switched = fuse_dual_gain(
            np.array([1.0, 1.0], dtype=np.float32),
            np.array([0.8, 1.0], dtype=np.float32),
            already_switched=switched,
        )
        np.testing.assert_allclose(next_chunk, [0.4, 0.5])
        self.assertTrue(switched)

    def test_windowing_returns_complete_windows_only(self) -> None:
        signals = np.arange(12, dtype=np.float32).reshape(2, 6)
        windows = window_signals(signals, window_size=4, hop_size=2)
        self.assertEqual(windows.shape, (2, 2, 4))
        np.testing.assert_array_equal(windows[1], signals[:, 2:6])


class VotingTests(unittest.TestCase):
    def test_history_resets_at_segment_and_index_boundaries(self) -> None:
        scores = np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.2, 0.8],
                [0.6, 0.4],
                [0.9, 0.1],
            ]
        )
        smoothed = causal_prefix_mean(
            scores,
            segment_ids=["a", "a", "a", "a", "b"],
            sample_indices=[0, 1_024, 3_072, 4_096, 0],
            window=2,
        )
        np.testing.assert_allclose(smoothed[1], [0.5, 0.5])
        np.testing.assert_allclose(smoothed[2], scores[2])
        np.testing.assert_allclose(smoothed[3], [0.4, 0.6])
        np.testing.assert_allclose(smoothed[4], scores[4])

    def test_future_scores_do_not_change_earlier_outputs(self) -> None:
        prefix = np.array([[0.8, 0.2], [0.6, 0.4], [0.4, 0.6]])
        first = causal_prefix_mean(
            prefix,
            segment_ids=[0, 0, 0],
            sample_indices=[0, 1_024, 2_048],
            window=2,
        )
        extended = np.vstack((prefix, [[0.0, 100.0]]))
        second = causal_prefix_mean(
            extended,
            segment_ids=[0, 0, 0, 0],
            sample_indices=[0, 1_024, 2_048, 3_072],
            window=2,
        )
        np.testing.assert_allclose(first, second[: len(prefix)])
        np.testing.assert_array_equal(
            causal_vote(
                prefix,
                segment_ids=[0, 0, 0],
                sample_indices=[0, 1_024, 2_048],
                window=2,
            ),
            [0, 0, 0],
        )


class InferenceTests(unittest.TestCase):
    def test_probability_inference_preserves_training_state(self) -> None:
        torch.manual_seed(0)
        model = STHybridFormer(ModelConfig()).train()
        probabilities = predict_probabilities(
            model,
            np.zeros((1, 5, 2_048), dtype=np.float32),
            np.zeros((1, 1, 2_048), dtype=np.float32),
            batch_size=1,
        )
        self.assertTrue(model.training)
        self.assertEqual(probabilities.shape, (1, 4))
        np.testing.assert_allclose(probabilities.sum(axis=1), [1.0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
