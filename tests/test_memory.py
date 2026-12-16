import torch

from rmr_sam2.models.memory import (
    ConfidenceAwareMemoryGating,
    HardBackgroundMining,
    MemoryRefiner,
    cosine_similarity,
    weighted_gap,
)


def test_weighted_gap_returns_prototypes():
    features = torch.randn(2, 4, 8, 8)
    mask = torch.zeros(2, 1, 8, 8)
    mask[:, :, :4] = 1
    proto = weighted_gap(features, mask)
    assert proto.shape == (2, 4, 1, 1)
    assert torch.isfinite(proto).all()


def test_cosine_similarity_shape():
    query = torch.randn(2, 4, 8, 8)
    proto = torch.randn(2, 4, 1, 1)
    similarity = cosine_similarity(query, proto)
    assert similarity.shape == (2, 1, 64)


def test_hard_background_mining_gate_initialization():
    module = HardBackgroundMining(top_k_ratio=0.3)
    assert module.mining_scale.requires_grad
    assert module.mining_scale.item() == 0.0
    features = torch.randn(2, 4, 8, 8)
    mask = torch.zeros(2, 1, 8, 8)
    mask[:, :, 2:6, 2:6] = 1
    proto = weighted_gap(features, mask)
    background = module(features, mask, proto)
    assert background.shape == (2, 4, 1, 1)
    assert torch.isfinite(background).all()


def test_confidence_gating_keeps_shape():
    module = ConfidenceAwareMemoryGating(top_k_ratio=0.2)
    memory = torch.randn(2, 4, 4, 4)
    prior = torch.rand(2, 1, 4, 4)
    out = module(memory, prior)
    assert out.shape == prior.shape
    assert torch.isfinite(out).all()


def test_memory_refiner_supports_multiple_shots():
    refiner = MemoryRefiner(
        num_refine=2,
        hbm_top_k=0.3,
        camg_top_k=0.2,
        use_hbm=True,
        use_camg=True,
    )
    batch, shot, channels, size = 1, 2, 8, 4
    query_feature = torch.randn(batch, channels, size, size)
    query_feature.requires_grad_(True)
    query_ae = torch.randn(batch, channels, size, size)
    support_feature = torch.randn(batch * shot, channels, size, size)
    support_mask = torch.zeros(batch * shot, 1, size, size)
    support_mask[:] = 0.25
    prior = torch.rand(batch, 1, size, size)
    refined, prior_out = refiner(
        sup_fg_mem_feats=support_feature,
        qry_fg_mem_feats=query_feature,
        qry_ae_mem_feats=query_ae,
        sup_fg=support_mask,
        prior_fg=prior,
        prior_ae=prior,
        size=(size, size),
    )
    assert refined.shape == query_ae.shape
    assert prior_out.shape == prior.shape
    assert torch.isfinite(refined).all()
    (refined.sum() + prior_out.sum()).backward()
    assert query_feature.grad is not None
