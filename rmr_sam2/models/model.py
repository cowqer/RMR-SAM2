"""The RMR-SAM2 model: DINO prior, SAM 2 memory engine, and refinement."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from rmr_sam2.config import MemoryConfig, PriorConfig, SAM2Config

from sam2.build_sam import build_sam2_video_predictor
from sam2.utils.misc import load_video_frames_from_data

from .memory import MemoryRefiner, cosine_similarity, weighted_gap


DINOV2_BACKBONES = {
    "dinov2_vits14",
    "dinov2_vitb14",
    "dinov2_vitl14",
    "dinov2_vitg14",
}
DINOV3_BACKBONES = {
    "dinov3_vits16",
    "dinov3_vitb16",
    "dinov3_vitl16",
}


def _build_dinov2(backbone: str, weights: str | None, repo: str | None) -> nn.Module:
    kwargs = {}
    if weights:
        kwargs["weights"] = weights
    else:
        kwargs["pretrained"] = True
    if repo:
        return torch.hub.load(repo, backbone, source="local", verbose=False, **kwargs)
    return torch.hub.load("facebookresearch/dinov2", backbone, verbose=False, **kwargs)


def _build_dinov3(backbone: str, weights: str | None) -> nn.Module:
    try:
        from dinov3.hub import backbones
    except ImportError as exc:
        raise ImportError(
            "The vendored DINOv3 package was not importable.  Run from the repository "
            "root (the 'dinov3' package is bundled) or install DINOv3."
        ) from exc
    if weights is None:
        raise ValueError(
            "DINOv3 requires prior.weights; set RMR_DINOV3_WEIGHTS to the pretrained checkpoint"
        )
    builder = getattr(backbones, backbone, None)
    if builder is None:
        raise ValueError(f"Unknown DINOv3 backbone: {backbone}")
    return builder(pretrained=True, weights=str(weights))


def build_prior_backbone(backbone: str, weights: str | None, repo: str | None) -> nn.Module:
    if backbone in DINOV2_BACKBONES:
        return _build_dinov2(backbone, weights, repo)
    if backbone in DINOV3_BACKBONES:
        return _build_dinov3(backbone, weights)
    raise ValueError(
        f"Unsupported prior backbone '{backbone}'.  Supported: "
        f"{sorted(DINOV2_BACKBONES | DINOV3_BACKBONES)}"
    )


class RMR_SAM2(nn.Module):
    """Remote-sensing memory-refined SAM 2 for few-shot segmentation.

    The image encoders (SAM 2 Hiera and DINO) stay frozen.  Trainable parameters
    are the SAM 2 mask decoder, memory encoder, memory attention, and optionally
    the two refinement gates.  Attribute names mirror the released checkpoints,
    so legacy state dictionaries can be loaded strictly.
    """

    def __init__(
        self,
        prior: PriorConfig,
        sam2: SAM2Config,
        memory: MemoryConfig,
        device: str = "cuda",
    ):
        super().__init__()
        self.prior_config = prior
        self.sam2_config = sam2
        self.memory_config = memory
        self.shot = 1

        self.sam2 = build_sam2_video_predictor(
            config_file=sam2.config,
            ckpt_path=sam2.checkpoint,
            device=device,
            mode=None,
        )
        self.dino = build_prior_backbone(prior.backbone, prior.weights, prior.repo)
        self.memory_refiner = MemoryRefiner(
            hbm_top_k=memory.hbm_top_k,
            camg_top_k=memory.camg_top_k,
            num_refine=memory.num_iterations,
            refine_mode=memory.refine_mode,
            use_hbm=memory.use_hbm,
            use_camg=memory.use_camg,
            early_stop_eps=memory.early_stop_eps,
        )

        scale = 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * scale
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * scale
        self.image_mean = mean
        self.image_std = std
        self._configure_trainable(train_refiner_gates=False)
        # build_sam2_video_predictor only moves SAM 2.  Keep the public
        # constructor contract that the returned model is fully on `device`.
        self.to(device)

    # ------------------------------------------------------------------
    # Trainability
    # ------------------------------------------------------------------
    def _devices(self):
        return (self.sam2.sam_mask_decoder, self.sam2.memory_encoder, self.sam2.memory_attention)

    def trainable_parameters(self, train_refiner_gates: bool = False):
        groups = [
            {"params": list(module.parameters())}
            for module in self._devices()
        ]
        if train_refiner_gates:
            gates = [
                self.memory_refiner.hard_bg.mining_scale,
                self.memory_refiner.conf_gate.anchor_scale,
            ]
            groups.append({"params": gates})
        return groups

    def _configure_trainable(self, train_refiner_gates: bool) -> None:
        for parameter in self.sam2.parameters():
            parameter.requires_grad = False
        for parameter in self.dino.parameters():
            parameter.requires_grad = False
        for module in self._devices():
            for parameter in module.parameters():
                parameter.requires_grad = True
        for gate in (
            self.memory_refiner.hard_bg.mining_scale,
            self.memory_refiner.conf_gate.anchor_scale,
        ):
            gate.requires_grad = bool(train_refiner_gates)

    def configure_trainable(self, train_refiner_gates: bool = False) -> None:
        self._configure_trainable(train_refiner_gates)

    # ------------------------------------------------------------------
    # Prior stage
    # ------------------------------------------------------------------
    def train(self, mode: bool = True):
        super().train(mode)
        # DINO uses RoPE augmentations in train mode; the frozen encoder must
        # always operate deterministically.
        self.dino.eval()
        return self

    def _dino_features(self, image: torch.Tensor) -> torch.Tensor:
        mean = self.image_mean.to(device=image.device)
        std = self.image_std.to(device=image.device)
        dino_input = F.interpolate(
            image, size=(self.prior_config.input_size, self.prior_config.input_size),
            mode="bilinear", align_corners=True,
        )
        dino_input = (dino_input - mean) / std
        layers = self.dino.get_intermediate_layers(dino_input, n=1, reshape=True)
        return layers[-1]

    def generate_prior_proto(
        self,
        query_feat: torch.Tensor,
        support_feat: torch.Tensor,
        support_mask: torch.Tensor,
        size: tuple[int, int],
        normalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate the foreground prior and the appearance-consistency prior."""
        batch, _, spatial_h, spatial_w = query_feat.shape
        eps = 1e-7
        foreground_proto = weighted_gap(support_feat, support_mask)
        foreground_similarity = cosine_similarity(query_feat, foreground_proto, eps)
        background_proto = self.memory_refiner.build_background_proto(
            support_feat, support_mask, foreground_proto
        )
        background_similarity = cosine_similarity(query_feat, background_proto, eps)

        foreground_similarity = foreground_similarity.max(1)[0].view(batch, spatial_h * spatial_w)
        background_similarity = background_similarity.max(1)[0].view(batch, spatial_h * spatial_w)
        foreground_similarity = self._minmax(foreground_similarity, eps).view(batch, 1, spatial_h, spatial_w)
        background_similarity = self._minmax(background_similarity, eps).view(batch, 1, spatial_h, spatial_w)
        foreground_similarity = F.interpolate(
            foreground_similarity, size=size, mode="bilinear", align_corners=True
        )
        background_similarity = F.interpolate(
            background_similarity, size=size, mode="bilinear", align_corners=True
        )
        consistency = torch.clamp(foreground_similarity - background_similarity, min=0.0)
        if normalize:
            consistency = self._minmax(
                consistency.view(batch, size[0] * size[1]), eps
            ).view(batch, 1, size[0], size[1])
        return foreground_similarity, consistency

    @staticmethod
    def _minmax(tensor: torch.Tensor, eps: float) -> torch.Tensor:
        return (tensor - tensor.min(1, keepdim=True).values) / (
            tensor.max(1, keepdim=True).values - tensor.min(1, keepdim=True).values + eps
        )

    def _dino_prior(self, query: torch.Tensor, support: torch.Tensor, support_mask: torch.Tensor):
        batch, shot, channels, height, width = support.shape
        query_feat = self._dino_features(query)
        support_feats = self._dino_features(support.reshape(batch * shot, channels, height, width))
        grid = query_feat.size(-1)
        flat_masks = F.interpolate(
            support_mask.reshape(batch * shot, 1, height, width).float(),
            size=(grid, grid), mode="bilinear", align_corners=True,
        )
        support_feats = support_feats.view(batch, shot, -1, grid, grid)
        flat_masks = flat_masks.view(batch, shot, 1, grid, grid)

        foreground_priors, consistency_priors = [], []
        for index in range(shot):
            foreground, consistency = self.generate_prior_proto(
                query_feat,
                support_feats[:, index],
                flat_masks[:, index],
                (height, width),
                normalize=True,
            )
            foreground_priors.append(foreground)
            consistency_priors.append(consistency)
        foreground = torch.stack(foreground_priors, dim=0).mean(dim=0)
        consistency = torch.stack(consistency_priors, dim=0).mean(dim=0)
        return foreground, consistency

    # ------------------------------------------------------------------
    # SAM 2 stage
    # ------------------------------------------------------------------
    def forward(
        self,
        query: torch.Tensor,
        support: torch.Tensor,
        support_mask: torch.Tensor,
        priors: torch.Tensor | None = None,
        return_prior: bool = False,
    ):
        """Run the full pipeline and return query logits (and optional priors)."""
        if query.ndim != 4 or support.ndim != 5:
            raise ValueError(
                f"Expected query [B,3,H,W] and support [B,S,3,H,W], got "
                f"{tuple(query.shape)} and {tuple(support.shape)}"
            )
        batch, shot, channels, height, width = support.shape
        self.shot = shot

        support = support.reshape(batch * shot, channels, height, width)
        flat_mask = support_mask.reshape(batch * shot, 1, height, width).clone().float()
        flat_mask[flat_mask == 255] = 0.0
        flat_support = support

        # Stage 1: DINO prior, frozen and gradient-free.
        with torch.no_grad():
            if priors is None:
                prior_foreground, prior_consistency = self._dino_prior(
                    query, support_mask=flat_mask.view(batch, shot, 1, height, width),
                    support=support.view(batch, shot, channels, height, width),
                )
            else:
                if priors.ndim != 4 or priors.shape[0] != batch or priors.shape[1] != 2:
                    raise ValueError(
                        "priors must have shape [B,2,H,W]; got "
                        f"{tuple(priors.shape)}"
                    )
                prior_foreground = priors[:, 0:1]
                prior_consistency = priors[:, 1:2]
                prior_foreground = F.interpolate(
                    prior_foreground, size=(height, width), mode="bilinear", align_corners=True
                )
                prior_consistency = F.interpolate(
                    prior_consistency, size=(height, width), mode="bilinear", align_corners=True
                )

        # Stage 2: SAM 2 image features and memory tokens.
        query_frames = load_video_frames_from_data(query, offload_video_to_cpu=False)
        support_frames = load_video_frames_from_data(flat_support, offload_video_to_cpu=False)
        with torch.no_grad():
            _, _, query_features, query_positions, query_sizes = self.sam2.get_image_feature_batch(query_frames)
            _, _, support_features, support_positions, support_sizes = self.sam2.get_image_feature_batch(support_frames)

        query_fg = self.sam2.add_new_mask_batch(
            query_features, query_sizes, prior_foreground
        )
        query_ae = self.sam2.add_new_mask_batch(
            query_features, query_sizes, prior_consistency
        )
        support_memory = self.sam2.add_new_mask_batch(
            support_features, support_sizes, flat_mask
        )
        query_fg_preds, query_fg_obj_ptrs, query_fg_mem_feats, query_fg_mem_poss = query_fg
        query_ae_preds, query_ae_obj_ptrs, query_ae_mem_feats, query_ae_mem_poss = query_ae
        support_fg_preds, support_fg_obj_ptrs, support_fg_mem_feats, support_fg_mem_poss = support_memory

        # Stage 3: iterative memory refinement.
        refinement_size = query_sizes[-1]
        support_mask_for_refiner = F.interpolate(
            flat_mask, size=refinement_size, mode="bilinear", align_corners=True
        )
        prior_foreground_refine = F.interpolate(
            prior_foreground, size=refinement_size, mode="bilinear", align_corners=True
        )
        prior_consistency_refine = F.interpolate(
            prior_consistency, size=refinement_size, mode="bilinear", align_corners=True
        )
        query_ae_mem_feats, prior_consistency_refine = self.memory_refiner(
            sup_fg_mem_feats=support_fg_mem_feats,
            qry_fg_mem_feats=query_fg_mem_feats,
            qry_ae_mem_feats=query_ae_mem_feats,
            sup_fg=support_mask_for_refiner,
            prior_fg=prior_foreground_refine,
            prior_ae=prior_consistency_refine,
            size=refinement_size,
        )

        # Stage 4: SAM 2 decoder with support, query, and refined query memories.
        decoder_support_mask = F.interpolate(
            flat_mask, size=refinement_size, mode="nearest"
        )
        output_query, _ = self.sam2.propagate_in_video_batch_final(
            query_features,
            query_positions,
            query_sizes,
            support_fg_mem_feats,
            support_fg_mem_poss,
            decoder_support_mask,
            support_fg_preds,
            support_fg_obj_ptrs,
            query_ae_mem_feats,
            query_ae_mem_poss,
            query_ae_preds,
            query_ae_obj_ptrs,
        )
        logits = output_query.squeeze(1)
        if return_prior:
            return logits, torch.cat((prior_foreground, prior_consistency), dim=1)
        return logits