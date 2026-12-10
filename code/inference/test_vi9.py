#!/usr/bin/env python3
"""Test Script (copy of greenearthnet/test.py with an explicit, checked checkpoint load;
greenearthnet is MIT-licensed, Copyright (c) 2024 Vitus Benson, see LICENSE-greenearthnet)
"""
from argparse import ArgumentParser

import pytorch_lightning as pl
import sys
import timm
import timm.layers.activations as _act

# Contextformer needs timm>=0.9 (pvt_v2_b0.in1k with features_only); other modules of earthnet-models-pytorch
# v0.1.0 import the timm 0.6 path timm.models.layers.activations, so alias it. Weights come from the checkpoint
# (strict key check below), so ImageNet pretraining is not downloaded.
sys.modules.setdefault("timm.models.layers.activations", _act)
_create = timm.create_model
def _create_compat(name, *a, **k):
    k["pretrained"] = False
    return _create(name, *a, **k)
timm.create_model = _create_compat
from earthnet_models_pytorch.data import DATASETS
from earthnet_models_pytorch.model import MODELS
from earthnet_models_pytorch.task import SpatioTemporalTask
from earthnet_models_pytorch.utils import parse_setting
from pytorch_lightning.callbacks import TQDMProgressBar


def test_model(setting_dict: dict, checkpoint: str):
    # Data
    data_args = [
        "--{}={}".format(key, value) for key, value in setting_dict["Data"].items()
    ]
    data_parser = ArgumentParser()
    data_parser = DATASETS[setting_dict["Setting"]].add_data_specific_args(data_parser)
    data_params = data_parser.parse_args(data_args)
    dm = DATASETS[setting_dict["Setting"]](data_params)

    # Model
    model_args = [
        "--{}={}".format(key, value) for key, value in setting_dict["Model"].items()
    ]
    model_parser = ArgumentParser()
    model_parser = MODELS[setting_dict["Architecture"]].add_model_specific_args(
        model_parser
    )
    model_params = model_parser.parse_args(model_args)
    model = MODELS[setting_dict["Architecture"]](model_params)

    # Task
    task_args = [
        "--{}={}".format(key, value) for key, value in setting_dict["Task"].items()
    ]
    task_parser = ArgumentParser()
    task_parser = SpatioTemporalTask.add_task_specific_args(task_parser)
    task_params = task_parser.parse_args(task_args)
    task = SpatioTemporalTask(model=model, hparams=task_params)

    if checkpoint != "None":
        # Explicit load: LightningModule.load_from_checkpoint is a classmethod and returns a new object,
        # so the original call (result discarded) would leave the task untrained.
        import torch
        sd = torch.load(checkpoint, map_location="cpu")["state_dict"]
        missing, unexpected = task.load_state_dict(sd, strict=False)
        print("LOAD", checkpoint, "missing", len(missing), list(missing)[:5], "unexpected", len(unexpected),
              list(unexpected)[:5], flush=True)
        assert len(missing) == 0, "checkpoint does not cover the model"

    # Trainer

    trainer_dict = setting_dict["Trainer"]
    trainer_dict["logger"] = False
    trainer = pl.Trainer(callbacks=TQDMProgressBar(refresh_rate=10), **trainer_dict)

    dm.setup("test")

    trainer.test(model=task, datamodule=dm, ckpt_path=None)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "setting",
        type=str,
        metavar="path/to/setting.yaml",
        help="yaml with all settings",
    )
    parser.add_argument(
        "checkpoint", type=str, metavar="path/to/checkpoint", help="checkpoint file"
    )
    parser.add_argument(
        "--track",
        type=str,
        metavar="iid|ood|ex|sea",
        default="ood-t_chopped",
        help="which track to test: either iid, ood, ex or sea",
    )
    parser.add_argument(
        "--pred_dir",
        type=str,
        default="preds/",
        metavar="path/to/prediction/dir",
        help="Path where to save predictions",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/greenearthnet/",
        metavar="path/to/dataset",
        help="Path where dataset is located",
    )
    parser.add_argument(
        "--gpus",
        type=int,
        metavar="n gpus",
        default=1,
        help="how many gpus to use",
    )
    args = parser.parse_args()

    import os

    for k, v in os.environ.items():
        if k.startswith("SLURM"):
            del os.environ[k]

    setting_dict = parse_setting(args.setting, track=args.track)

    if args.pred_dir is not None:
        setting_dict["Task"]["pred_dir"] = args.pred_dir

    if args.data_dir is not None:
        setting_dict["Data"]["base_dir"] = args.data_dir

    if "gpus" in setting_dict["Trainer"]:
        setting_dict["Trainer"]["gpus"] = args.gpus

    test_model(setting_dict, args.checkpoint)
