"""Meta-training for RMR-SAM2.

Example:
    python -m rmr_sam2.train --config configs/isaid_dinov3_small_1shot.yaml \
        --set data.root=/data/iSAID --set prior.weights=/weights/dinov3.pth \
        --set sam2.checkpoint=/weights/sam2_hiera_small.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from rmr_sam2.checkpoint import load_checkpoint, save_checkpoint
from rmr_sam2.config import ConfigError, load_config, validate_config
from rmr_sam2.data import FixedEpisodeDataset, RandomEpisodeDataset, get_dataset_spec
from rmr_sam2.evaluate import _overrides_from_args, evaluate_loader
from rmr_sam2.losses import WeightedDiceLoss
from rmr_sam2.models import RMR_SAM2
from rmr_sam2.utils import (
    AMP_DTYPES,
    autocast_context,
    build_eval_transform,
    build_train_transform,
    configure_logging,
    count_parameters,
    freeze_batchnorm,
    git_revision,
    make_scaler,
    poly_learning_rate,
    resolve_device,
    resolve_runtime_config,
    seed_everything,
)


def _make_optimizer(model, config, train_refiner_gates: bool):
    groups = model.trainable_parameters(train_refiner_gates=train_refiner_gates)
    if not groups:
        raise RuntimeError("No trainable parameter groups were configured")
    return torch.optim.AdamW(
        groups,
        lr=config.training.lr,
        weight_decay=config.training.weight_decay,
    )


def _write_progress(path: Path, history: list, best_metrics: dict | None) -> None:
    payload = {"history": history, "best": best_metrics}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train RMR-SAM2 on base-class episodes")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None, help="Checkpoint to resume from")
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
    parser.add_argument(
        "--set", dest="overrides", nargs="+", action="extend", default=[],
        metavar="KEY=VALUE",
        help="override one or more config leaves (repeatable)",
    )
    args = parser.parse_args(argv)

    overrides = _overrides_from_args(args)
    if args.resume:
        overrides.append(f"training.resume={args.resume}")
    try:
        config = load_config(args.config, overrides)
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
    run_dir = (
        Path(config.experiment.output_dir)
        / config.experiment.name
        / f"split{config.data.split}_{config.data.shot}shot"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(run_dir / "train.log")
    logger.info("Run directory: %s", run_dir)
    logger.info("Device: %s", device)

    (run_dir / "config.json").write_text(
        json.dumps(asdict(config), indent=2), encoding="utf-8"
    )

    train_dataset = RandomEpisodeDataset(
        spec=spec,
        root=Path(config.data.root),
        lists_root=Path(config.data.lists_root),
        fold=config.data.split,
        shot=config.data.shot,
        transform=build_train_transform(config, spec),
    )
    validation_dataset = FixedEpisodeDataset(
        spec=spec,
        root=Path(config.data.root),
        lists_root=Path(config.data.lists_root),
        fold=config.data.split,
        shot=config.data.shot,
        transform=build_eval_transform(config),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.data.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config.data.eval_workers,
        pin_memory=device.type == "cuda",
    )
    logger.info("Train images: %d | validation episodes: %d", len(train_dataset), len(validation_dataset))

    try:
        model = RMR_SAM2(
            config.prior,
            config.sam2,
            config.memory,
            device=str(device),
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        logger.error("Could not build model: %s", exc)
        return 2
    model.configure_trainable(config.training.train_refiner_gates)
    model.to(device)

    optimizer = _make_optimizer(model, config, config.training.train_refiner_gates)
    scheduler = None
    if config.training.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.training.epochs,
            eta_min=config.training.lr * 0.01,
        )
    poly_max_iter = config.training.epochs * len(train_loader)
    criterion = WeightedDiceLoss(ignore_index=config.training.loss_ignore_index)
    dtype = AMP_DTYPES[config.training.amp_dtype]
    scaler = make_scaler(device, dtype)
    logger.info("Trainable parameters: %d", count_parameters(model, trainable_only=True))

    start_epoch = 0
    best_metrics = None
    history: list[dict] = []
    if config.training.resume:
        try:
            metadata = load_checkpoint(model, config.training.resume, map_location="cpu")
            model.to(device)
            if metadata.get("optimizer") is not None:
                optimizer.load_state_dict(metadata["optimizer"])
            if scheduler is not None and metadata.get("scheduler") is not None:
                scheduler.load_state_dict(metadata["scheduler"])
            if metadata.get("epoch") is not None:
                start_epoch = int(metadata["epoch"]) + 1
            progress_path = run_dir / "progress.json"
            if progress_path.is_file():
                progress = json.loads(progress_path.read_text())
                history = progress.get("history", [])
                best_metrics = progress.get("best")
            if best_metrics is None and metadata.get("metrics"):
                best_metrics = metadata["metrics"]
            logger.info(
                "Resumed from %s at epoch %d", config.training.resume, start_epoch
            )
        except (FileNotFoundError, RuntimeError, ValueError, KeyError) as exc:
            logger.error("Could not resume: %s", exc)
            return 2

    progress_path = run_dir / "progress.json"
    last_checkpoint = run_dir / "last.pth"
    best_checkpoint = run_dir / "best.pth"
    no_improvement = 0
    max_steps = config.training.max_steps
    last_saved_epoch = -1
    total_steps = start_epoch * len(train_loader)
    if max_steps is not None and total_steps >= max_steps:
        logger.warning(
            "Configured max_steps=%d is already reached at %d steps; nothing to train",
            max_steps,
            total_steps,
        )
        return 0
    max_steps_reached = False

    for epoch in range(start_epoch, config.training.epochs):
        model.train()
        if config.training.fix_bn:
            freeze_batchnorm(model)
        running_loss = 0.0
        steps = 0
        for step, batch in enumerate(train_loader, start=1):
            query = batch["query"].to(device, non_blocking=True)
            support = batch["support"].to(device, non_blocking=True)
            support_mask = batch["support_mask"].to(device, non_blocking=True)
            target = batch["query_mask"].to(device, non_blocking=True)
            if config.training.lr_scheduler == "poly":
                poly_learning_rate(
                    optimizer,
                    config.training.lr,
                    epoch * len(train_loader) + step,
                    poly_max_iter,
                    config.training.lr_power,
                )
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, dtype):
                logits = model(query, support, support_mask)
                loss = criterion(logits, target)
            scaler.scale(loss).backward()
            if config.training.gradient_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.training.gradient_clip_norm
                )
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.detach())
            steps += 1
            total_steps += 1
            if steps % config.training.log_every == 0:
                logger.info(
                    "Epoch %d step %d/%d loss %.4f",
                    epoch,
                    step,
                    len(train_loader),
                    running_loss / steps,
                )
            if max_steps is not None and total_steps >= max_steps:
                logger.info(
                    "Reached max_steps=%d at epoch %d step %d",
                    max_steps,
                    epoch,
                    step,
                )
                max_steps_reached = True
                break
        if steps == 0:
            logger.error("Training loader yielded no batches")
            return 2
        logger.info("Epoch %d train loss %.4f", epoch, running_loss / steps)
        if scheduler is not None:
            scheduler.step()

        should_evaluate = (
            max_steps_reached
            or (epoch + 1) % config.training.evaluate_every == 0
            or epoch == config.training.epochs - 1
        )
        if should_evaluate:
            validation_metrics = evaluate_loader(
                model,
                validation_loader,
                device,
                dtype,
                limit=config.evaluation.limit,
                logger=logger,
            )
            validation_metrics["epoch"] = epoch
            validation_metrics["train_loss"] = running_loss / steps
            history.append(validation_metrics)
            _write_progress(progress_path, history, best_metrics)

            if best_metrics is None or validation_metrics["category_miou"] > best_metrics["category_miou"]:
                best_metrics = validation_metrics
                no_improvement = 0
                save_checkpoint(
                    best_checkpoint,
                    model,
                    epoch=epoch,
                    metrics=validation_metrics,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=config,
                    extra={"git_commit": git_revision()},
                )
                logger.info("New best category mIoU %.4f", validation_metrics["category_miou"])
            else:
                no_improvement += 1
            _write_progress(progress_path, history, best_metrics)
            logger.info(
                "Epoch %d validation: category mIoU %.4f | FBIoU %.4f | pIoU %.4f",
                epoch,
                validation_metrics["category_miou"],
                validation_metrics["fbiou"],
                validation_metrics["piou"],
            )
            model.train()
            if no_improvement >= config.training.early_stop_patience:
                logger.info(
                    "Early stopping after %d evaluations without improvement",
                    config.training.early_stop_patience,
                )
                break

        is_last_epoch = epoch == config.training.epochs - 1
        is_save_epoch = (epoch + 1) % config.training.save_every == 0
        if is_last_epoch or is_save_epoch:
            save_checkpoint(
                last_checkpoint,
                model,
                epoch=epoch,
                metrics=history[-1] if history else None,
                optimizer=optimizer,
                scheduler=scheduler,
                config=config,
                extra={"git_commit": git_revision()},
            )
            last_saved_epoch = epoch
            logger.info("Saved %s", last_checkpoint)

        if max_steps_reached:
            logger.info("Stopping after %d total optimizer steps", max_steps)
            break

    # Guarantee a final checkpoint when training ended via early stop or max_steps.
    final_epoch = history[-1]["epoch"] if history else start_epoch - 1
    if last_saved_epoch != final_epoch:
        save_checkpoint(
            last_checkpoint,
            model,
            epoch=final_epoch,
            metrics=history[-1] if history else None,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            extra={"git_commit": git_revision()},
        )
        logger.info("Saved %s", last_checkpoint)
    if best_metrics is not None:
        progress_path.write_text(
            json.dumps({"history": history, "best": best_metrics}, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
