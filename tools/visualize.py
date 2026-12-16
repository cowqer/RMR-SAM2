"""Visualize one fixed evaluation episode.

Example:
    python tools/visualize.py \
      --config configs/isaid_dinov3_small_1shot.yaml \
      --checkpoint checkpoints/rmr_sam2_isaid_fold0.pth \
      --split 0 --index 0 --output visualizations/isaid_fold0_000.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

# Allow ``python tools/visualize.py`` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rmr_sam2.checkpoint import load_checkpoint  # noqa: E402
from rmr_sam2.config import ConfigError, load_config, validate_config  # noqa: E402
from rmr_sam2.data import FixedEpisodeDataset, get_dataset_spec  # noqa: E402
from rmr_sam2.models import RMR_SAM2  # noqa: E402
from rmr_sam2.utils import (  # noqa: E402
    AMP_DTYPES,
    autocast_context,
    build_eval_transform,
    resolve_device,
    resolve_runtime_config,
    seed_everything,
)


def _overrides(args: argparse.Namespace) -> list[str]:
    values = {
        "data.root": args.data_root,
        "data.lists_root": args.lists_root,
        "data.split": args.split,
        "data.shot": args.shot,
        "prior.weights": args.prior_weights,
        "prior.repo": args.prior_repo,
        "sam2.checkpoint": args.sam2_checkpoint,
    }
    overrides = list(args.overrides)
    for key, value in values.items():
        if value is not None:
            overrides.append(f"{key}={value}")
    return overrides


def _image(value: torch.Tensor):
    array = value.detach().float().cpu().permute(1, 2, 0).numpy()
    return array.clip(0, 255).astype("uint8")


def _mask(value: torch.Tensor):
    array = value.detach().cpu().numpy()
    display = (array == 1).astype("float32")
    display[array == 255] = 0.5
    return display


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--device", default=None,
        help="cuda, cuda:1, or auto; the full model requires CUDA",
    )
    parser.add_argument("--data-root")
    parser.add_argument("--lists-root")
    parser.add_argument("--split", type=int)
    parser.add_argument("--shot", type=int)
    parser.add_argument("--prior-weights")
    parser.add_argument("--prior-repo")
    parser.add_argument("--sam2-checkpoint")
    parser.add_argument(
        "--set", dest="overrides", nargs="+", action="extend", default=[],
        metavar="KEY=VALUE",
        help="override one or more config leaves (repeatable)",
    )
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config, _overrides(args))
        validate_config(config)
        config = resolve_runtime_config(config)
    except ConfigError as exc:
        parser.error(str(exc))

    seed_everything(config.experiment.seed)
    device = resolve_device(args.device)
    spec = get_dataset_spec(config.data.name)
    dataset = FixedEpisodeDataset(
        spec,
        Path(config.data.root),
        Path(config.data.lists_root),
        config.data.split,
        config.data.shot,
        build_eval_transform(config),
    )
    if not 0 <= args.index < len(dataset):
        parser.error(f"index {args.index} is outside [0, {len(dataset)})")
    item = dataset[args.index]

    model = RMR_SAM2(
        config.prior,
        config.sam2,
        config.memory,
        device=str(device),
    )
    model.eval()
    load_checkpoint(model, args.checkpoint, map_location="cpu")

    query = item["query"].unsqueeze(0).to(device)
    support = item["support"].unsqueeze(0).to(device)
    support_mask = item["support_mask"].unsqueeze(0).to(device)
    dtype = AMP_DTYPES[config.training.amp_dtype]
    with torch.inference_mode(), autocast_context(device, dtype):
        logits, priors = model(query, support, support_mask, return_prior=True)
    probability = torch.sigmoid(logits.float())[0]

    figure, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes[0, 0].imshow(_image(item["query"]))
    axes[0, 0].set_title("query")
    axes[0, 1].imshow(_mask(item["query_gt"]), cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title("query ground truth")
    axes[0, 2].imshow(priors[0, 0].float().cpu(), cmap="magma", vmin=0, vmax=1)
    axes[0, 2].set_title("DINO foreground prior")
    axes[1, 0].imshow(probability.cpu(), cmap="magma", vmin=0, vmax=1)
    axes[1, 0].set_title(f"prediction (class {int(item['class_id'])})")
    axes[1, 1].imshow(_image(item["support"][0]))
    axes[1, 1].set_title("support[0]")
    axes[1, 2].imshow(_mask(item["support_mask"][0]), cmap="gray", vmin=0, vmax=1)
    axes[1, 2].set_title("support mask[0]")
    for axis in axes.flat:
        axis.axis("off")
    figure.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
