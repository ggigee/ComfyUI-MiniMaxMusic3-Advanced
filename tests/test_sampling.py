import unittest
from unittest import mock

import torch

from load_package import load_package


_, advanced = load_package()


def captured_probabilities(logits, top_k, temperature, top_p):
    captured = []

    def multinomial(probabilities, count, generator=None):
        captured.append(probabilities.detach().clone())
        return probabilities.argmax(dim=-1, keepdim=True)

    with mock.patch.object(torch, "multinomial", multinomial):
        advanced._sample_logits(logits, top_k, temperature, top_p, None)
    return captured[0]


class SamplingTests(unittest.TestCase):
    def test_stock_defaults_match_native_sampler(self):
        logits = torch.tensor([[0.5, -1.0, 3.0, 1.5, 0.2]], dtype=torch.float32)
        native_generator = torch.Generator().manual_seed(1234)
        advanced_generator = torch.Generator().manual_seed(1234)

        expected = advanced._ar.sample_topk(logits, 3, native_generator)
        actual = advanced._sample_logits(logits, 3, 1.0, 1.0, advanced_generator)

        self.assertTrue(torch.equal(actual, expected))

    def test_sampling_is_seeded(self):
        logits = torch.tensor([[1.0, 0.9, 0.8, 0.7]], dtype=torch.float32)
        first = advanced._sample_logits(logits, 0, 1.4, 0.95, torch.Generator().manual_seed(42))
        second = advanced._sample_logits(logits, 0, 1.4, 0.95, torch.Generator().manual_seed(42))

        self.assertTrue(torch.equal(first, second))

    def test_zero_top_k_keeps_full_vocabulary(self):
        probabilities = captured_probabilities(torch.tensor([[4.0, 3.0, 2.0, 1.0]]), 0, 1.0, 1.0)

        self.assertTrue(torch.all(probabilities > 0))

    def test_top_k_masks_lower_candidates(self):
        probabilities = captured_probabilities(torch.tensor([[4.0, 3.0, 2.0, 1.0]]), 2, 1.0, 1.0)

        self.assertTrue(torch.all(probabilities[..., :2] > 0))
        self.assertEqual(torch.count_nonzero(probabilities[..., 2:]).item(), 0)

    def test_temperature_flattens_distribution(self):
        logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
        baseline = captured_probabilities(logits, 0, 1.0, 1.0)
        flatter = captured_probabilities(logits, 0, 2.0, 1.0)

        self.assertLess(flatter.max().item(), baseline.max().item())

    def test_top_p_keeps_crossing_token(self):
        probabilities = captured_probabilities(torch.tensor([[4.0, 3.0, 2.0, 1.0]]), 0, 1.0, 0.7)

        self.assertTrue(torch.all(probabilities[..., :2] > 0))
        self.assertEqual(torch.count_nonzero(probabilities[..., 2:]).item(), 0)

    def test_semantic_sampler_uses_semantic_controls(self):
        calls = []

        class LanguageModel:
            pruned_lm_head = True

            @staticmethod
            def lm_head_pruned(hidden):
                return torch.tensor([[3.0, 2.0, 1.0]])

        class Model:
            model = LanguageModel()

            @staticmethod
            def _guided_c0(logits, cfg_scale, top_k):
                return logits

        def sample(logits, top_k, temperature, top_p, generator):
            calls.append((top_k, temperature, top_p))
            return torch.tensor([1])

        with mock.patch.object(advanced, "_sample_logits", sample):
            advanced._make_sample_c0(0.65, 0.87)(Model(), torch.empty(1), 1.5, 31, None, None)

        self.assertEqual(calls, [(31, 0.65, 0.87)])

    def test_acoustic_sampler_uses_graph_state(self):
        calls = []

        class Decoder:
            audio_heads = [lambda out: torch.tensor([[3.0, 2.0], [1.0, 0.0]])]

            @staticmethod
            def projection(value):
                return value

            def __call__(self, sequence):
                return sequence

        class InnerModel:
            audio_decoder = Decoder()
            audio_extra_embedding = None

        class Model:
            model = InnerModel()
            num_codebooks = 2
            audio_vocab_size = 2

        model = Model()
        setattr(model, advanced._GRAPH_STATE_ATTRIBUTE, (19, 1.25, 0.91))

        def sample(logits, top_k, temperature, top_p, generator):
            calls.append((top_k, temperature, top_p))
            return torch.tensor([1])

        with mock.patch.object(advanced, "_sample_logits", sample):
            advanced._depth_codes(
                model,
                torch.ones((2, 2)),
                torch.tensor([0, 0]),
                torch.ones((2, 2)),
                None,
                torch.float32,
                1.5,
                50,
            )

        self.assertEqual(calls, [(19, 1.25, 0.91)])


if __name__ == "__main__":
    unittest.main()
