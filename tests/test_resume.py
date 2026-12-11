"""Resuming from last.pt must match an uninterrupted run exactly."""

import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from modules.attention.GroupedQueryAttention import GroupedQueryAttention
from modules.training import train_transformer
from modules.training.train_transformer import TransformerTrainer


class Interrupt(Exception):
    pass


class ResumeTests(unittest.TestCase):
    def make_run(self):
        torch.manual_seed(0)
        trainer = TransformerTrainer(32, 48, 6, 2, GroupedQueryAttention, 2, "cpu")
        data = TensorDataset(torch.randint(32, (24, 16)), torch.randint(32, (24, 16)))
        return trainer, DataLoader(data, batch_size=4, shuffle=True)

    def test_resumed_run_matches_uninterrupted_run(self):
        with patch.object(train_transformer.wandb, "log"), tempfile.TemporaryDirectory() as tmp:
            full, loader = self.make_run()
            full.train(loader, epochs=3, save_every=10, checkpoint_dir=f"{tmp}/full")

            # killed during epoch 2, so last.pt holds the state after epoch 1
            interrupted, loader = self.make_run()
            real_train_step, epochs_started = interrupted.train_step, []

            def train_step(dataloader):
                epochs_started.append(1)
                if len(epochs_started) == 2:
                    raise Interrupt
                return real_train_step(dataloader)

            interrupted.train_step = train_step
            with self.assertRaises(Interrupt):
                interrupted.train(loader, epochs=3, save_every=10, checkpoint_dir=f"{tmp}/run")

            resumed, loader = self.make_run()
            resumed.train(
                loader, epochs=3, save_every=10, checkpoint_dir=f"{tmp}/run",
                resume_from=f"{tmp}/run/last.pt",
            )

        for (name, expected), actual in zip(
            full.model.state_dict().items(), resumed.model.state_dict().values()
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=name)
        self.assertEqual(
            resumed.lr_scheduler.state_dict()["last_epoch"],
            full.lr_scheduler.state_dict()["last_epoch"],
        )
        self.assertEqual(
            resumed.optimizer.param_groups[0]["lr"], full.optimizer.param_groups[0]["lr"],
        )


if __name__ == "__main__":
    unittest.main()
