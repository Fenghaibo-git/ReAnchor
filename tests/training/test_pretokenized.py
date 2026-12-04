import unittest

from reanchor.training.pretokenized import transform_pretokenized


class PretokenizedTests(unittest.TestCase):
    def test_ar_without_diffusion_mask_token(self):
        result = transform_pretokenized(
            {"input_ids": [2, 3, 4], "loss_mask": [0, 1, 1]},
            max_seq_len=3,
            vocab_size=20,
            mask_token_id=None,
        )[0]
        self.assertEqual(result["labels"].tolist(), [-100, 3, 4])

    def test_preserves_supervision_at_the_same_positions(self):
        result = transform_pretokenized(
            {"input_ids": [2, 3, 4, 5], "loss_mask": [0, 0, 1, 1]}, max_seq_len=4, vocab_size=20, mask_token_id=19
        )[0]
        self.assertEqual(result["input_ids"].tolist(), [2, 3, 4, 5])
        self.assertEqual(result["labels"].tolist(), [-100, -100, 4, 5])

    def test_rejects_truncation_and_invalid_targets(self):
        for row in (
            {"input_ids": [2, 3, 4], "loss_mask": [0, 1, 1]},
            {"input_ids": [2, 3], "loss_mask": [0, 0.5]},
            {"input_ids": [2, 19], "loss_mask": [0, 1]},
        ):
            with self.assertRaises(ValueError):
                transform_pretokenized(row, max_seq_len=2, vocab_size=20, mask_token_id=19)


if __name__ == "__main__":
    unittest.main()
