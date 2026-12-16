"""Fixed-episode evaluation for RMR-SAM2.

Example:
    python -m rmr_sam2.evaluate \
        --config configs/isaid_dinov3_small_1shot.yaml \
        --checkpoint runs/isaid_dinov3_small_1shot/split0_1shot/best.pth \
        --set data.root=/data/iSAID --output results/isaid_fold0.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from rmr_sam2.checkpoint import load_checkpoint
from rmr_sam2.config import ConfigError, load_config, validate_config
from rmr_sam2.data import FixedEpisodeDataset, get_dataset_spec
from rmr_sam2.metrics import BinaryIoUAccumulator, masked_bce_with_logits, resize_logits
from rmr_sam2.models import RMR_SAM2
from rmr_sam2.utils import (
    AMP_DTYPES,
    autocast_context,
    build_eval_transform,
    configure_logging,
    git_revision,
    resolve_device,
    resolve_runtime_config,
    seed_everything,
)


def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
    limit: int | None = None,
    logger: logging.Logger | None = None,
) -> dict:
    """Evaluate deterministic episodes and return category mIoU, FBIoU, and pIoU."""
    model.eval()
    dataset = loader.dataset
    novel_classes = len(dataset.split.novel)
    accumulator = BinaryIoUAccumulator(novel_classes)
    loss_sum = 0.0
    started = time.perf_counter()
    max_episodes = None if limit is None else min(int(limit), len(dataset))

    with torch.no_grad():
        for batch in loader:
            query = batch["query"].to(device, non_blocking=True)
            support = batch["support"].to(device, non_blocking=True)
            support_mask = batch["support_mask"].to(device, non_blocking=True)
            query_mask = batch["query_mask"].to(device, non_blocking=True)
            query_gt = batch["query_gt"].to(device, non_blocking=True)
            novel_index = batch["novel_index"].to(device, non_blocking=True)

            with autocast_context(device, dtype):
                logits = model(query, support, support_mask)

            for index in range(logits.shape[0]):
                resized = resize_logits(logits[index], tuple(query_gt[index].shape[-2:]))
                loss_sum += float(masked_bce_with_logits(resized, query_gt[index]))
                accumulator.update(resized >= 0, query_gt[index], novel_index[index])

            if max_episodes is not None and accumulator.episodes >= max_episodes:
                break
            if logger is not None and accumulator.episodes % 100 == 0:
                logger.info(
                    "Evaluation %d/%d", accumulator.episodes, len(dataset)
                )

    metrics = accumulator.compute()
    metrics.update(
        {
            "episodes_total": len(dataset),
            "complete": accumulator.episodes == len(dataset),
            "loss": loss_sum / max(accumulator.episodes, 1),
            "duration_sec": time.perf_counter() - started,
            "class_ids": list(dataset.split.novel),
        }
    )
    return metrics


def _add_asset_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--set", dest="overrides", nargs="+", action="extend", default=[],
        metavar="KEY=VALUE",
        help="override one or more config leaves (repeatable)",
    )
    parser.add_argument(
        "--device", default=None,
        help="cuda, cuda:1, or auto (default); the full model requires CUDA",
    )
    parser.add_argument("--data-root")
    parser.add_argument("--lists-root")
    parser.add_argument("--split", type=int)
    parser.add_argument("--shot", type=int)
    parser.add_argument("--prior-weights")
    parser.add_argument("--prior-repo")
    parser.add_argument("--sam2-checkpoint")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--output-dir")


def _overrides_from_args(args: argparse.Namespace) -> list[str]:
    overrides = list(args.overrides)
    mapping = {
        "data.root": args.data_root,
        "data.lists_root": args.lists_root,
        "data.split": args.split,
        "data.shot": args.shot,
        "data.workers": args.workers,
        "prior.weights": args.prior_weights,
        "prior.repo": args.prior_repo,
        "sam2.checkpoint": args.sam2_checkpoint,
        "experiment.output_dir": args.output_dir,
    }
    for key, value in mapping.items():
        if value is not None:
            overrides.append(f"{key}={value}")
    return overrides


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate RMR-SAM2 on fixed episodes")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default=None, help="Path for the JSON result")
    parser.add_argument("--limit", type=int, default=None, help="Debug-only episode limit")
    _add_asset_arguments(parser)
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config, _overrides_from_args(args))
        validate_config(config)
        config = resolve_runtime_config(config)
    except ConfigError as exc:
        parser.error(str(exc))

    try:
        spec = get_dataset_spec(config.data.name)
        spec.split(config.data.split)
    except ValueError as exc:
        parser.error(str(exc))

    device = resolve_device(args.device)
    seed_everything(config.experiment.seed)
    output_path = Path(args.output) if args.output else None
    log_path = output_path.with_suffix(".log") if output_path else None
    logger = configure_logging(log_path)
    logger.info("Device: %s", device)
    logger.info("Dataset: %s fold=%d shot=%d", config.data.name, config.data.split, config.data.shot)
    logger.info("Checkpoint: %s", args.checkpoint)

    dataset = FixedEpisodeDataset(
        spec=spec,
        root=Path(config.data.root),
        lists_root=Path(config.data.lists_root),
        fold=config.data.split,
        shot=config.data.shot,
        transform=build_eval_transform(config),
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config.data.eval_workers,
        pin_memory=device.type == "cuda",
    )

    try:
        model = RMR_SAM2(
            config.prior,
            config.sam2,
            config.memory,
            device=str(device),
        )
        metadata = load_checkpoint(model, args.checkpoint, map_location="cpu")
        model.to(device)
        model.eval()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        logger.error("Could not load model: %s", exc)
        return 2

    dtype = AMP_DTYPES[config.training.amp_dtype]
    try:
        metrics = evaluate_loader(
            model,
            loader,
            device,
            dtype,
            limit=args.limit if args.limit is not None else config.evaluation.limit,
            logger=logger,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.exception("Evaluation failed: %s", exc)
        return 2

    result = {
        "format_version": 1,
        "protocol": "fixed_episodes",
        "dataset": spec.name,
        "split": config.data.split,
        "shot": config.data.shot,
        "checkpoint": str(Path(args.checkpoint)),
        "checkpoint_epoch": metadata.get("epoch"),
        "creation_time_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_revision(),
        "torch_version": torch.__version__,
        "device": str(device),
        "config": asdict(config),
        **metrics,
    }
    logger.info(
        "Category mIoU %.4f | FBIoU %.4f | pIoU %.4f | episodes %d/%d",
        metrics["category_miou"],
        metrics["fbiou"],
        metrics["piou"],
        metrics["episodes"],
        metrics["episodes_total"],
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        logger.info("Wrote %s", output_path)
    else:
        print(json.dumps(result, indent=2))
    return 0 if metrics["complete"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
