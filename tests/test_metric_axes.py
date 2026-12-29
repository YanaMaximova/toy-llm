import logging
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
from omegaconf import OmegaConf

from src.logger import CometMLWriter, WandBWriter
from src.trainer import Trainer


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))

    def forward(self, input_ids, **kwargs):
        if input_ids.numel() == 1:
            raise torch.cuda.OutOfMemoryError()
        return {"pred": self.weight * input_ids}


class MetricAxesTest(unittest.TestCase):
    def test_comet(self):
        with patch.dict("sys.modules", {"comet_ml": Mock()}):
            writer = CometMLWriter(Mock(), {"trainer": {}}, "test")
        writer.set_step(5, "val", tokens_seen=42)
        writer.add_scalar("loss", 1.5)
        writer.exp.log_metrics.assert_any_call(
            {"loss_val": 1.5, "tokens_seen": 42}, step=5
        )
        writer.exp.log_metrics.assert_any_call({"by_tokens/loss_val": 1.5}, step=42)

    def test_training_and_resume(self):
        wandb = Mock()
        with patch.dict("sys.modules", {"wandb": wandb}):
            writer = WandBWriter(Mock(), {}, "test")
        wandb.define_metric.assert_called_once_with(
            "by_tokens/*", step_metric="tokens_seen"
        )
        with tempfile.TemporaryDirectory() as root:
            config = OmegaConf.create(
                dict(
                    model={},
                    optimizer={},
                    lr_scheduler={},
                    trainer=dict(
                        log_step=2,
                        device_tensors=["input_ids"],
                        n_epochs=2,
                        save_period=1,
                        save_dir=root,
                    ),
                    writer=dict(
                        loss_names=["loss"], run_name="", log_checkpoints=False
                    ),
                )
            )

            def make_trainer():
                model = ToyModel()
                opt = torch.optim.SGD(model.parameters(), lr=0.01)
                return Trainer(
                    model,
                    lambda pred, **kw: {"loss": pred.mean()},
                    {"train": [], "inference": []},
                    opt,
                    torch.optim.lr_scheduler.StepLR(opt, 10),
                    config,
                    "cpu",
                    {
                        "train": [
                            {"input_ids": torch.ones(1, n)} for n in (6, 1, 4, 3)
                        ],
                        "val": [{"input_ids": torch.ones(1, 90)}],
                    },
                    logging.getLogger(__name__),
                    writer,
                    batch_transforms={},
                )

            trainer = make_trainer()
            trainer._train_epoch(1)
            trainer._save_checkpoint(1)
            config.trainer.resume_from = "checkpoint-epoch1.pth"
            resumed = make_trainer()
            self.assertEqual((resumed.global_step, resumed.tokens_seen), (3, 13))
            resumed._train_epoch(2)
            records = []
            for call in wandb.log.call_args_list:
                data = call.args[0]
                for key in ("loss_train", "loss_val"):
                    if key in data:
                        self.assertEqual(data[key], data["by_tokens/" + key])
                        records.append((key, call.kwargs["step"], data["tokens_seen"]))
            self.assertEqual(
                records,
                [
                    ("loss_train", 2, 10),
                    ("loss_train", 3, 13),
                    ("loss_val", 3, 13),
                    ("loss_train", 4, 19),
                    ("loss_train", 6, 26),
                    ("loss_val", 6, 26),
                ],
            )
