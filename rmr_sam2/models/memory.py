"""Memory-refinement modules used by RMR-SAM2.

The modules preserve the parameter names and forward equations of the released
checkpoints.  Hard Background Mining (HBM) builds a background prototype from
the background pixels most similar to the support foreground.  Confidence-Aware
Memory Gating (CAMG) uses reliable high-prior pixels as anchors before fused
query memory is fed back into the SAM 2 decoder.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def weighted_gap(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked global average pooling with a small denominator stabilizer."""
    selected = features * mask
    h, w = selected.shape[-2:]
    area = F.avg_pool2d(mask, (h, w)) * h * w + 0.0005
    return F.avg_pool2d(selected, (h, w)) * h * w / area


def cosine_similarity(query_feat: torch.Tensor, support_feat: torch.Tensor, eps: float = 1e-7):
    """Per-pixel cosine similarity for two B-C-H-W tensors.

    Query positions are the last dimension of the result and support positions
    are the middle dimension.  A singleton support feature (a prototype) gives
    the common B x 1 x (H*W) shape.
    """
    q = query_feat.flatten(2)
    s = support_feat.flatten(2)
    q_norm = torch.norm(q, 2, 1, True)
    s_norm = torch.norm(s, 2, 1, True)
    return (s.transpose(1, 2) @ q) / (s_norm.transpose(1, 2) @ q_norm + eps)


class HardBackgroundMining(nn.Module):
    """Mine hard background pixels for a cleaner background prototype.

    ``mining_scale`` starts at zero and is mixed through a sigmoid.  The
    released checkpoints were trained with this scalar frozen; training code can
    opt into optimizing it while keeping the same state-dict layout.
    """

    def __init__(self, top_k_ratio: float = 0.3):
        super().__init__()
        self.top_k_ratio = float(top_k_ratio)
        self.mining_scale = nn.Parameter(torch.zeros(1))

    def forward(
        self, support_feat: torch.Tensor, foreground_mask: torch.Tensor, foreground_proto: torch.Tensor
    ) -> torch.Tensor:
        batch, channels, height, width = support_feat.shape
        background_mask = 1.0 - foreground_mask
        background_proto = weighted_gap(support_feat, background_mask)

        feature_flat = support_feat.view(batch, channels, -1)
        foreground_vector = foreground_proto.view(batch, channels)
        # This is the original implementation: features are normalized but the
        # foreground prototype is not.  Changing it would change released
        # checkpoint outputs despite the "cosine" naming.
        similarity = torch.bmm(
            foreground_vector.unsqueeze(1), F.normalize(feature_flat, dim=1)
        ).squeeze(1).view(batch, 1, height, width)

        similarity_in_background = similarity * background_mask + (-1e9) * (1 - background_mask)
        k = max(1, int(background_mask.sum().item() * self.top_k_ratio / batch))
        topk_index = similarity_in_background.view(batch, -1).topk(k, dim=-1).indices

        hard_mask = torch.zeros_like(similarity_in_background).view(batch, -1)
        hard_mask.scatter_(1, topk_index, 1.0)
        hard_mask = hard_mask.view(batch, 1, height, width) * background_mask
        hard_proto = weighted_gap(support_feat, hard_mask)

        scale = torch.sigmoid(self.mining_scale)
        return (1 - scale) * background_proto + scale * hard_proto


class ConfidenceAwareMemoryGating(nn.Module):
    """Gate a query memory prior with an anchor prototype from high-prior pixels."""

    def __init__(self, top_k_ratio: float = 0.2):
        super().__init__()
        self.top_k_ratio = float(top_k_ratio)
        self.anchor_scale = nn.Parameter(torch.zeros(1))

    def forward(self, memory_feat: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = memory_feat.shape
        prior_flat = prior.view(batch, -1)
        k = max(1, int(height * width * self.top_k_ratio))
        topk_index = prior_flat.topk(k, dim=-1).indices

        anchor_mask = torch.zeros_like(prior_flat)
        anchor_mask.scatter_(1, topk_index, 1.0)
        anchor_mask = anchor_mask.view(batch, 1, height, width)
        anchor_proto = weighted_gap(memory_feat, anchor_mask)

        feature_flat = memory_feat.view(batch, channels, -1)
        anchor_vector = anchor_proto.view(batch, channels)
        eps = 1e-7
        similarity = torch.bmm(
            F.normalize(anchor_vector, dim=1).unsqueeze(1),
            F.normalize(feature_flat, dim=1),
        ).squeeze(1).view(batch, 1, height, width)

        sim_flat = similarity.view(batch, -1)
        sim_min, sim_max = sim_flat.min(1, keepdim=True).values, sim_flat.max(1, keepdim=True).values
        similarity_norm = ((sim_flat - sim_min) / (sim_max - sim_min + eps)).view(batch, 1, height, width)

        scale = torch.sigmoid(self.anchor_scale)
        return (1 - scale) * prior + scale * similarity_norm


class MemoryRefiner(nn.Module):
    """Iteratively refine query auxiliary memory using support memory.

    ``supervision`` and ``gates`` are intentionally small: the module only has
    two scalar gates and otherwise transforms memory tensors deterministically.
    """

    def __init__(
        self,
        hbm_top_k: float = 0.3,
        camg_top_k: float = 0.2,
        num_refine: int = 3,
        refine_mode: str = "v1",
        use_hbm: bool = True,
        use_camg: bool = True,
        early_stop_eps: float = 1e-4,
        cosine_eps: float = 1e-7,
    ):
        super().__init__()
        if int(num_refine) < 1:
            raise ValueError("num_refine must be at least 1")
        if refine_mode not in {"v1", "v2"}:
            raise ValueError("refine_mode must be 'v1' or 'v2'")
        self.num_refine = int(num_refine)
        self.refine_mode = refine_mode
        self.use_hbm = bool(use_hbm)
        self.use_camg = bool(use_camg)
        self.early_stop_eps = float(early_stop_eps)
        self.cosine_eps = float(cosine_eps)

        # Attribute names are part of the released checkpoint layout.
        self.hard_bg = HardBackgroundMining(top_k_ratio=hbm_top_k)
        self.conf_gate = ConfidenceAwareMemoryGating(top_k_ratio=camg_top_k)

    def build_background_proto(self, support_feat, foreground_mask, foreground_proto):
        if self.use_hbm:
            return self.hard_bg(support_feat, foreground_mask, foreground_proto)
        return weighted_gap(support_feat, 1.0 - foreground_mask)

    def _prior_from_one_support(
        self,
        query_feat: torch.Tensor,
        support_feat: torch.Tensor,
        support_mask: torch.Tensor,
        size: tuple[int, int],
    ) -> torch.Tensor:
        batch, _, spatial_h, spatial_w = query_feat.shape
        eps = self.cosine_eps
        support_proto = weighted_gap(support_feat, support_mask)
        similarity = cosine_similarity(query_feat, support_proto, eps)
        similarity = similarity.max(1)[0].view(batch, spatial_h * spatial_w)
        sim_min = similarity.min(1)[0].unsqueeze(1)
        sim_max = similarity.max(1)[0].unsqueeze(1)
        similarity = (similarity - sim_min) / (sim_max - sim_min + eps)
        similarity = similarity.view(batch, 1, spatial_h, spatial_w)
        return F.interpolate(similarity, size=size, mode="bilinear", align_corners=True)

    def generate_prior_mem(
        self,
        qry_feat: torch.Tensor,
        supp_fg: torch.Tensor,
        supp_mask: torch.Tensor,
        fts_size: tuple[int, int],
        cos_sim_fn=None,
    ) -> torch.Tensor:
        """Build a query-vs-support memory prior, averaging over shots when needed."""
        del cos_sim_fn  # retained in the signature for checkpoint/API parity
        batch = qry_feat.shape[0]
        support_count = supp_fg.shape[0]
        if support_count == batch:
            return self._prior_from_one_support(qry_feat, supp_fg, supp_mask, fts_size)
        if support_count % batch != 0:
            raise ValueError(
                f"Support batch {support_count} is not divisible by query batch {batch}"
            )
        shot = support_count // batch
        priors = []
        for index in range(shot):
            selection = torch.arange(batch, device=qry_feat.device) * shot + index
            priors.append(
                self._prior_from_one_support(
                    qry_feat, supp_fg[selection], supp_mask[selection], fts_size
                )
            )
        return torch.stack(priors, dim=0).mean(dim=0)

    def _refine_once(
        self,
        support_mem_feat,
        query_fg_mem_feat,
        query_ae_mem_feat,
        support_mask,
        prior_fg,
        prior_ae,
        size,
        support_prior=None,
    ):
        if support_prior is None:
            support_prior = self.generate_prior_mem(
                qry_feat=query_fg_mem_feat,
                supp_fg=support_mem_feat,
                supp_mask=support_mask,
                fts_size=size,
            )

        query_prior = self.generate_prior_mem(
            qry_feat=query_fg_mem_feat,
            supp_fg=query_ae_mem_feat,
            supp_mask=prior_ae,
            fts_size=size,
        )

        prior_mem_fg = query_prior + (support_prior - 1.0)
        prior_mem_fg = torch.clamp(prior_mem_fg, min=0.0)

        if self.use_camg:
            prior_mem_fg = self.conf_gate(query_fg_mem_feat, prior_mem_fg)

        if self.refine_mode == "v2":
            prior_mem_fg = self._minmax_per_sample(prior_mem_fg)

        query_ae_mem_feat = (
            query_fg_mem_feat * prior_mem_fg + query_ae_mem_feat * (1.0 - prior_mem_fg)
        )

        prior_ae = prior_fg * prior_mem_fg + prior_ae * (1.0 - prior_mem_fg)
        prior_ae = self._minmax_per_sample(prior_ae)
        return query_ae_mem_feat, prior_ae, support_prior

    def _minmax_per_sample(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = tensor.shape
        flat = tensor.reshape(batch, 1, height * width)
        flat_min = flat.min(-1, keepdim=True).values
        flat_max = flat.max(-1, keepdim=True).values
        flat = (flat - flat_min) / (flat_max - flat_min + self.cosine_eps)
        return flat.reshape(batch, 1, height, width)

    def forward(
        self,
        sup_fg_mem_feats,
        qry_fg_mem_feats,
        qry_ae_mem_feats,
        sup_fg,
        prior_fg,
        prior_ae,
        size,
        cos_sim_fn=None,
        support_prior=None,
    ):
        del cos_sim_fn
        previous_feat = None
        previous_prior = None

        for _ in range(self.num_refine):
            qry_ae_mem_feats, prior_ae, support_prior = self._refine_once(
                support_mem_feat=sup_fg_mem_feats,
                query_fg_mem_feat=qry_fg_mem_feats,
                query_ae_mem_feat=qry_ae_mem_feats,
                support_mask=sup_fg,
                prior_fg=prior_fg,
                prior_ae=prior_ae,
                size=size,
                support_prior=support_prior,
            )

            if previous_feat is not None and previous_prior is not None:
                feat_scale = previous_feat.abs().mean().clamp_min(1e-6)
                prior_scale = previous_prior.abs().mean().clamp_min(1e-6)
                feat_delta = (
                    (qry_ae_mem_feats.detach() - previous_feat).abs().mean() / feat_scale
                )
                prior_delta = (
                    (prior_ae.detach() - previous_prior).abs().mean() / prior_scale
                )
                if feat_delta < self.early_stop_eps and prior_delta < self.early_stop_eps:
                    break

            previous_feat = qry_ae_mem_feats.detach()
            previous_prior = prior_ae.detach()

        return qry_ae_mem_feats, prior_ae
