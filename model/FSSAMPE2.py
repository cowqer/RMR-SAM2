import sys
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from torch.cuda.amp import autocast # 用于混合精度训练，节省显存并加速
from einops import rearrange # 极其强大的张量维度重排工具
from sam2.build_sam import build_sam2_video_predictor
from sam2.utils.misc import load_video_frames_from_data
from timm.models.layers import trunc_normal_
from .utils import (
    save_heatmap,
    save_binary,
    save_refine_vis,
    save_refine_map,
    save_prior_vis
)
import os

# ==========================================================
# 🎯 新模块：置信度感知记忆门控 (Confidence-Aware Memory Gating)
# ==========================================================
class ConfidenceAwareMemoryGating(nn.Module):
    """
    设计哲学：
    与 HardBackgroundMining 互为对称。
    HardBackgroundMining 问的是："背景里最危险的像素在哪？"（难负挖掘）
    本模块问的是：            "前景里最置信的像素在哪？"（易正锚定）

    核心逻辑：
    当 prior_mem_fg（精炼后的置信图）生成后，并非每个像素的置信度都相同。
    取其中置信度 top-k 的像素，用这批"干净锚点"生成一个纯化的前景 prototype，
    再让整张 prior_mem_fg 向这个 prototype 的空间分布靠拢 —— 
    效果类似于"让最清醒的记忆去校正模糊的记忆"。

    参数只有 2 个，与 HardBackgroundMining 完全对称：
    - top_k_ratio  : 取置信度最高的前 k% 区域作为锚点，默认 0.2（比背景挖掘更严格）
    - anchor_scale : 控制锚点校正强度，init=0 → sigmoid=0.5 → 可学习，保底退化为原始 prior
    """
    def __init__(self, top_k_ratio: float = 0.2):
        super().__init__()
        self.top_k_ratio = top_k_ratio
        # 与 HardBackgroundMining.mining_scale 完全对称的可学习门控
        # 初始化为 0 → sigmoid(0) = 0.5，训练初期贡献适中，逐渐学习最优强度
        self.anchor_scale = nn.Parameter(torch.zeros(1))

    def forward(self, mem_feat: torch.Tensor, prior_mem_fg: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mem_feat     : [B, C, h, w]  Query 的记忆特征（qry_fg_mem_feats 或 qry_ae_mem_feats）
            prior_mem_fg : [B, 1, h, w]  当前轮次合并后的前景置信图（值域 0~1）

        Returns:
            gated_prior  : [B, 1, h, w]  经锚点校正后的前景置信图，形状不变，即插即用
        """
        B, C, h, w = mem_feat.shape

        # ── Step 1: 找置信度最高的 top-k 像素作为"干净锚点" ──────
        prior_flat = prior_mem_fg.view(B, -1)              # [B, h*w]
        k = max(1, int(h * w * self.top_k_ratio))
        _, topk_idx = prior_flat.topk(k, dim=-1)           # 取前 k 个置信最高的位置

        anchor_mask = torch.zeros_like(prior_flat)
        anchor_mask.scatter_(1, topk_idx, 1.0)
        anchor_mask = anchor_mask.view(B, 1, h, w)         # [B, 1, h, w]

        # ── Step 2: 用锚点区域生成纯化的"锚点 prototype" ──────────
        # 直接复用 Weighted_GAP，与 HardBackgroundMining 保持相同的计算范式
        anchor_proto = Weighted_GAP(mem_feat, anchor_mask)  # [B, C, 1, 1]

        # ── Step 3: 计算全图每像素与锚点 prototype 的余弦相似度 ───
        feat_flat    = mem_feat.view(B, C, -1)             # [B, C, h*w]
        anchor_vec   = anchor_proto.view(B, C)             # [B, C]
        cosine_eps   = 1e-7

        sim = torch.bmm(
            F.normalize(anchor_vec, dim=1).unsqueeze(1),   # [B, 1, C]
            F.normalize(feat_flat, dim=1)                  # [B, C, h*w]
        ).squeeze(1).view(B, 1, h, w)                      # [B, 1, h, w]，值域 [-1, 1]

        # 映射到 [0, 1]（Min-Max，与 generate_prior_proto 保持相同归一化风格）
        sim_flat = sim.view(B, -1)
        sim_norm = (sim_flat - sim_flat.min(1)[0].unsqueeze(1)) / \
                   (sim_flat.max(1)[0].unsqueeze(1) - sim_flat.min(1)[0].unsqueeze(1) + cosine_eps)
        sim_norm = sim_norm.view(B, 1, h, w)               # [B, 1, h, w]

        # ── Step 4: 门控融合，anchor_scale=0 时退化为原始 prior ───
        # 完全对称于 HardBackgroundMining 最后一步的加权混合
        scale       = torch.sigmoid(self.anchor_scale)
        gated_prior = (1 - scale) * prior_mem_fg + scale * sim_norm

        return gated_prior
    
# ==========================================================
# 🧠 核心工具 1：加权全局平均池化 (获取特征原型 Prototype)
# ==========================================================
class HardBackgroundMining(nn.Module):
    """
    难负样本背景挖掘。
    从复杂背景中提取与前景最相似的区域作为对比原型。
    保底：mining_scale=0 时退化为原始全背景 prototype。
    """
    def __init__(self, top_k_ratio=0.3):
        super().__init__()
        self.top_k_ratio = top_k_ratio   # 取背景中前 30% 相似的像素
        # 混合权重：控制"原始背景"和"难负样本背景"的比例
        # 初始 0 → sigmoid(0)=0.5，但乘以 mining_scale=0 后贡献为零
        self.mining_scale = nn.Parameter(torch.zeros(1))

    def forward(self, supp_feat, fg_mask, fg_proto):
        """
        supp_feat : [B, C, h, w]  Support 特征
        fg_mask   : [B, 1, h, w]  前景掩码
        fg_proto  : [B, C, 1, 1]  已计算好的前景 prototype

        返回：纯化后的背景 prototype [B, C, 1, 1]
        """
        bg_mask = 1.0 - fg_mask                              # [B, 1, h, w]

        # ── 原始背景 prototype（baseline）────────────────────────
        bg_proto_orig = Weighted_GAP(supp_feat, bg_mask)     # [B, C, 1, 1]

        # ── 难负样本挖掘 ──────────────────────────────────────────
        # 计算背景每个像素与前景 prototype 的相似度
        B, C, h, w = supp_feat.shape
        feat_flat  = supp_feat.view(B, C, -1)                # [B, C, h*w]
        fg_vec     = fg_proto.view(B, C)                     # [B, C]

        # 余弦相似度
        sim = torch.bmm(
            fg_vec.unsqueeze(1),                             # [B, 1, C]
            F.normalize(feat_flat, dim=1)                    # [B, C, h*w]
        ).squeeze(1).view(B, 1, h, w)                        # [B, 1, h, w]

        # 只在背景区域内找难负样本
        sim_bg = sim * bg_mask + (-1e9) * (1 - bg_mask)

        # 取背景中相似度最高的 top-k 像素
        k = max(1, int(bg_mask.sum().item() * self.top_k_ratio / B))
        sim_flat   = sim_bg.view(B, -1)
        topk_vals, topk_idx = sim_flat.topk(k, dim=-1)

        # 构建难负样本 mask
        hard_mask  = torch.zeros_like(sim_flat)
        hard_mask.scatter_(1, topk_idx, 1.0)
        hard_mask  = hard_mask.view(B, 1, h, w) * bg_mask   # [B, 1, h, w]

        # 难负样本 prototype
        bg_proto_hard = Weighted_GAP(supp_feat, hard_mask)  # [B, C, 1, 1]

        # ── 加权混合：scale=0 时退化为原始背景 prototype ─────────
        scale = torch.sigmoid(self.mining_scale)
        bg_proto_final = (1 - scale) * bg_proto_orig + scale * bg_proto_hard

        return bg_proto_final

def Weighted_GAP(supp_feat, mask):
    """
    【注释】
    作用：利用掩码 (Mask)，将特征图上属于目标的像素提取出来，求平均值，得到一个代表该目标的“特征向量(Prototype)”。
    数学原理：Prototype = Sum(Feature * Mask) / Area(Mask)
    """
    supp_feat = supp_feat * mask # 只保留掩码为 1 的区域的特征
    feat_h, feat_w = supp_feat.shape[-2:][0], supp_feat.shape[-2:][1]
    
    # 计算 mask 的实际有效面积。+ 0.0005 是为了防止除以 0 导致 Nan (这就是为什么如果 mask 全是 0，网络会崩的原因)
    area = F.avg_pool2d(mask, (supp_feat.size()[2], supp_feat.size()[3])) * feat_h * feat_w + 0.0005
    
    # 对过滤后的特征进行全局平均池化，然后除以有效面积，得到归一化的 Prototype
    supp_feat = F.avg_pool2d(input=supp_feat, kernel_size=supp_feat.shape[-2:]) * feat_h * feat_w / area
    return supp_feat

# ==========================================================
# ⚙️ 核心工具 2：加权 Dice 损失函数
# ==========================================================
def weighted_dice_loss(prediction, target_seg, weighted_val: float = 1.0, reduction: str = "sum", eps: float = 1e-8):
    """
    【注释】
    作用：医学和遥感分割中最常用的 Dice Loss。
    为什么要用 Dice 而不是交叉熵 (CE)？因为遥感图像中，矿区（前景）可能只占全图的 5%，背景占 95%。
    Dice Loss 专门解决这种严重的正负样本不平衡问题，它直接优化预测区域和真实区域的交并比。
    """
    target_seg = (target_seg == 1).float()  # B, H, W (提取前景)
    n, h, w = target_seg.shape

    # 将张量展平为一维，方便计算
    prediction = prediction.reshape(-1, h, w)  
    target_seg = target_seg.reshape(-1, h, w)
    prediction = torch.sigmoid(prediction) # 将 Logits 映射到 0~1 的概率值
    prediction = prediction.reshape(-1, h * w)  
    target_seg = target_seg.reshape(-1, h * w)

    # Dice 公式: 1 - (2 * 交集) / (预测集 + 真实集)
    loss_part = (prediction ** 2).sum(dim=-1) + (target_seg ** 2).sum(dim=-1)
    loss = 1 - 2 * (target_seg * prediction).sum(dim=-1) / torch.clamp(loss_part, min=eps)
    
    loss = loss * weighted_val
    if reduction == "sum":
        loss = loss.sum() / n
    elif reduction == "mean":
        loss = loss.mean()
    return loss

class WeightedDiceLoss(nn.Module):
    def __init__(self, weighted_val: float = 1.0, reduction: str = "sum"):
        super(WeightedDiceLoss, self).__init__()
        self.weighted_val = weighted_val
        self.reduction = reduction

    def forward(self, prediction, target_seg):
        return weighted_dice_loss(prediction, target_seg, self.weighted_val, self.reduction)

# ==========================================================
# 🌟 主网络架构 (The Master Model)
# ==========================================================
class OneModel(nn.Module):
    def __init__(self, args):
        super(OneModel, self).__init__()
        self.zoom_factor = args.zoom_factor
        self.shot = args.shot
        self.dataset = args.data_set
        self.criterion = WeightedDiceLoss()
        self.print_freq = args.print_freq / 2
        self.pretrained = True
        self.classes = 1 # 二分类任务：前景(矿区)为1，背景为0
        
        # ----------------------------------------
        # 构建 SAM 2 (作为精细分割和记忆引擎)
        # ----------------------------------------
        self.sam2_weight = args.sam2_weight
        self.sam2_config = args.sam2_config
        self.sam2 = build_sam2_video_predictor(config_file=self.sam2_config, ckpt_path=self.sam2_weight, mode=None)

        # ----------------------------------------
        # 构建 DINOv2 (作为寻找初始语义对应关系的引擎)
        # ----------------------------------------
        try:
            ver_dino = args.ver_dino
        except:
            ver_dino = "dinov2_vitb14"
        if ver_dino == "dinov2_vitb14":
            self.num_layers = 12 # ViT-Base 有 12 层 Transformer
        else:
            self.num_layers = 24 # ViT-Large 有 24 层
        self.dino = torch.hub.load('facebookresearch/dinov2', ver_dino, verbose=False)
        
        # ----------------------------------------
        # ImageNet 标准归一化参数 (DINOv2 需要)
        # ----------------------------------------
        value_scale = 255
        mean = [0.485, 0.456, 0.406]
        mean = [item * value_scale for item in mean]
        std = [0.229, 0.224, 0.225]
        std = [item * value_scale for item in std]
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)

        self.num_refine = args.num_refine
        self.ver_refine = args.ver_refine
        self.early_stop_eps = getattr(args, "early_stop_eps", 1e-4)

        self.hard_bg = HardBackgroundMining(top_k_ratio=args.k1)
        self.conf_gate = ConfidenceAwareMemoryGating(top_k_ratio=args.k2)
        
    def get_optim(self, model, args, LR):
        """
        【注释】定义优化器。注意这里只传入了 SAM 2 的 Decoder 和 Memory 相关的参数。
        这是一种 Parameter-Efficient Fine-Tuning (PEFT，参数高效微调) 策略，防止小样本过拟合。
        """
        optimizer = torch.optim.AdamW(
            [
                {'params': model.sam2.sam_mask_decoder.parameters()},
                {'params': model.sam2.memory_encoder.parameters()},
                {'params': model.sam2.memory_attention.parameters()},
            ], lr=LR, weight_decay=args.weight_decay
        )
        return optimizer

    def freeze_modules(self, model):
        """
        【注释】绝对不能去微调 SAM 2 和 DINOv2 的图像编码器 (Image Encoder)！
        它们包含了在海量数据上学习到的极品视觉特征，在几千张遥感图上微调会直接破坏（灾难性遗忘）这些特征。
        """
        for param in model.sam2.image_encoder.parameters(): param.requires_grad = False
        for param in model.sam2.sam_prompt_encoder.parameters(): param.requires_grad = False
        for param in model.sam2.obj_ptr_proj.parameters(): param.requires_grad = False
        for param in model.sam2.mask_downsample.parameters(): param.requires_grad = False
        for param in model.dino.parameters(): param.requires_grad = False

    def cos_sim(self, query_feat_high, tmp_supp_feat, cosine_eps=1e-7):
        """
        【注释】计算 Query 图片每一个像素 与 Support 特征原型 之间的余弦相似度。
        余弦相似度公式：(A dot B) / (|A| * |B|)
        """
        # 展平特征 [bs, c, h, w] -> [bs, c, h*w] -> 转置
        q = query_feat_high.flatten(2).transpose(-2, -1)
        s = tmp_supp_feat.flatten(2).transpose(-2, -1)

        tmp_query = q.contiguous().permute(0, 2, 1)  # [bs, c, h*w]
        tmp_query_norm = torch.norm(tmp_query, 2, 1, True) # 计算 L2 范数 (分母)

        tmp_supp = s.contiguous()
        tmp_supp_norm = torch.norm(tmp_supp, 2, 2, True)

        # 矩阵乘法计算相似度
        similarity = (tmp_supp @ tmp_query) / (tmp_supp_norm @ tmp_query_norm + cosine_eps)
        return similarity

    def generate_prior_proto(self, query_feat_high, final_supp_list, mask_list, fts_size, normalize=False):
        """
        【注释】这是 DINOv2 生成先验图 (Prior Mask) 的核心函数。
        """
        bsize, ch_sz, sp_sz, _ = query_feat_high.size()[:]
        fg_list, bg_list, fg_sim_maxs = [], [], []
        cosine_eps = 1e-7
        
        for i, tmp_supp_feat in enumerate(final_supp_list):
            resize_size = tmp_supp_feat.size(2)
            # 这里就是上一次我们讨论过的危险代码！如果这里是 bilinear，极小目标会消失，导致 prior 全为 0
            tmp_mask = F.interpolate(mask_list[i], size=(resize_size, resize_size), mode='bilinear', align_corners=True)

            # fg_supp_feat = Weighted_GAP(tmp_supp_feat, tmp_mask)
            # bg_supp_feat = Weighted_GAP(tmp_supp_feat, 1 - tmp_mask)
            
            fg_supp_feat = Weighted_GAP(tmp_supp_feat, tmp_mask)   # 这行不变
            bg_supp_feat = self.hard_bg(tmp_supp_feat, tmp_mask, fg_supp_feat)

            # 计算 Query 与前景/背景的相似度图
            fg_sim = self.cos_sim(query_feat_high, fg_supp_feat, cosine_eps)
            bg_sim = self.cos_sim(query_feat_high, bg_supp_feat, cosine_eps)

            # --- 下面是一系列 Min-Max 归一化操作，把相似度映射到 0~1 之间 ---
            fg_sim = fg_sim.max(1)[0].view(bsize, sp_sz * sp_sz)
            bg_sim = bg_sim.max(1)[0].view(bsize, sp_sz * sp_sz)
            
            fg_sim_max = fg_sim.max(1)[0]  
            fg_sim_maxs.append(fg_sim_max.unsqueeze(-1))  

            fg_sim = (fg_sim - fg_sim.min(1)[0].unsqueeze(1)) / (fg_sim.max(1)[0].unsqueeze(1) - fg_sim.min(1)[0].unsqueeze(1) + cosine_eps)
            bg_sim = (bg_sim - bg_sim.min(1)[0].unsqueeze(1)) / (bg_sim.max(1)[0].unsqueeze(1) - bg_sim.min(1)[0].unsqueeze(1) + cosine_eps)

            fg_sim = fg_sim.view(bsize, 1, sp_sz, sp_sz)
            bg_sim = bg_sim.view(bsize, 1, sp_sz, sp_sz)

            # 恢复到指定的输出尺寸
            fg_sim = F.interpolate(fg_sim, size=fts_size, mode='bilinear', align_corners=True)
            bg_sim = F.interpolate(bg_sim, size=fts_size, mode='bilinear', align_corners=True)
            
            fg_list.append(fg_sim)
            bg_list.append(bg_sim)
            
        fg_corr = torch.cat(fg_list, 1)  
        bg_corr = torch.cat(bg_list, 1)
        
        # 核心逻辑：用前景相似度 减去 背景相似度。这样能有效抑制背景噪声。小于0的截断为0。
        corr = (fg_corr - bg_corr)
        corr[corr < 0] = 0
        corr_max = corr.view(bsize, len(final_supp_list), -1).max(-1)[0]  

        if normalize:
            corr = corr.view(bsize, len(final_supp_list) * fts_size[0] * fts_size[1])
            corr = (corr - corr.min(1)[0].unsqueeze(1)) / (corr.max(1)[0].unsqueeze(1) - corr.min(1)[0].unsqueeze(1) + cosine_eps)
            corr = corr.view(bsize, len(final_supp_list), *fts_size)
        
        fg_sim_maxs = torch.cat(fg_sim_maxs, dim=-1)  
        return fg_corr, bg_corr, corr, fg_sim_maxs, corr_max

    def generate_prior_mem(self, qry_feat, supp_fg, supp_mask, fts_size):
        """生成 Memory 阶段的先验 (用于 Refine)"""
        bsize, ch_sz, sp_sz, _ = qry_feat.size()[:]
        cosine_eps = 1e-7

        fg_supp_feat = Weighted_GAP(supp_fg, supp_mask)  
        
        fg_sim = self.cos_sim(qry_feat, fg_supp_feat, cosine_eps)
        fg_sim = fg_sim.max(1)[0].view(bsize, sp_sz * sp_sz)
        fg_sim = (fg_sim - fg_sim.min(1)[0].unsqueeze(1)) / (fg_sim.max(1)[0].unsqueeze(1) - fg_sim.min(1)[0].unsqueeze(1) + cosine_eps)
        fg_sim = fg_sim.view(bsize, 1, sp_sz, sp_sz)

        fg_sim = F.interpolate(fg_sim, size=fts_size, mode='bilinear', align_corners=True)
        return fg_sim

    def mem_refine(self, sup_fg_mem_feats, qry_fg_mem_feats, qry_ae_mem_feats, sup_fg, prior_fg, prior_ae, size, prior_mem_qry_sup_fg=None, cos_eps=1e-7):
        """
        【注释】迭代记忆提纯。
        利用绝对干净的 Support Memory 去反复校对 Query Memory，清洗掉 Query 里的杂质。
        """
        # 计算 query 与 support 记忆特征的相似度
        prior_mem_qry_sup_fg = prior_mem_qry_sup_fg if prior_mem_qry_sup_fg is not None else self.generate_prior_mem(qry_fg_mem_feats, sup_fg_mem_feats, sup_fg, size)
        # 计算 query 内部前景与背景记忆特征的相似度
        prior_mem_qry_qry_fg = self.generate_prior_mem(qry_fg_mem_feats, qry_ae_mem_feats, prior_ae, size)
        
        prior_mem_fg = prior_mem_qry_qry_fg + (prior_mem_qry_sup_fg - 1.)
        prior_mem_fg[prior_mem_fg < 0] = 0
        
        prior_mem_fg = self.conf_gate(qry_fg_mem_feats, prior_mem_fg)
        
        if self.ver_refine == "v2":
            prior_mem_fg = rearrange(prior_mem_fg, 'b 1 h w -> b 1 (h w)')
            prior_mem_fg = (prior_mem_fg - prior_mem_fg.min(-1)[0].unsqueeze(-1)) / (prior_mem_fg.max(-1)[0].unsqueeze(-1) - prior_mem_fg.min(-1)[0].unsqueeze(-1) + cos_eps)
            prior_mem_fg = rearrange(prior_mem_fg, 'b 1 (h w) -> b 1 h w', h=size[0])
        
        # 动态更新背景记忆 (ae: all edges/background)
        qry_ae_mem_feats = qry_fg_mem_feats * prior_mem_fg + qry_ae_mem_feats * (1. - prior_mem_fg)

        prior_ae = prior_fg * prior_mem_fg + prior_ae * (1. - prior_mem_fg)
        prior_ae = rearrange(prior_ae, 'b 1 h w -> b 1 (h w)')
        prior_ae = (prior_ae - prior_ae.min(-1)[0].unsqueeze(-1)) / (prior_ae.max(-1)[0].unsqueeze(-1) - prior_ae.min(-1)[0].unsqueeze(-1) + cos_eps)
        prior_ae = rearrange(prior_ae, 'b 1 (h w) -> b 1 h w', h=size[0])

        return qry_ae_mem_feats, prior_ae, prior_mem_qry_sup_fg

    # ==========================================================
    # 🏃‍♂️ 主前向传播逻辑 (The Pipeline)
    # ==========================================================
    @autocast()
    def forward(self, x, s_x, s_y, y_m, cat_idx=None, priors=None, query_id=None, save_vis=False): 
        # x: Query Image, s_x: Support Image, s_y: Support Mask, y_m: Query Mask (用于计算损失)
        b, _, h, w = x.size()  # b=1, 3, H, W
        
        
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s_x = s_x.view(-1, 3, h, w)  # Support image
            # 【重要】去除遥感数据集特有的 255 ignore label，将其变为 0 (背景)
            s_mask = s_y.clone().float()
            s_mask[s_mask == 255] = 0  

            # ========================================
            # Stage 1: DinoV2 生成先验 (The "Rough Guess")
            # ========================================
            if priors is None:
                with torch.no_grad():
                    dino_x = x
                    dino_s_x = s_x.view(-1, 3, h, w)
                    
                    # DINOv2 的 Patch size 是 14，所以图片必须 resize 到 14 的整数倍 (560)
                    size = (560, 560)
                    dino_x = F.interpolate(dino_x, size=size, mode='bilinear', align_corners=True)
                    dino_s_x = F.interpolate(dino_s_x, size=size, mode='bilinear', align_corners=True)
                    
                    dino_x = (dino_x - self.mean.to(x.device)) / self.std.to(x.device)
                    dino_s_x = (dino_s_x - self.mean.to(x.device)) / self.std.to(x.device)
                    
                    # 提取 DINOv2 特征 (12 或 24 层)
                    qry_feats = self.dino.get_intermediate_layers(x=dino_x, n=range(0, self.num_layers), reshape=True) 
                    sup_feats = self.dino.get_intermediate_layers(x=dino_s_x, n=range(0, self.num_layers), reshape=True)
                    
                    # 只取最后一层的特征 [b, c, 40, 40] (因为 560/14 = 40)
                    qry_feat = qry_feats[-1]
                    sup_feat = sup_feats[-1]

                    size = qry_feat.size()[-2:]  # 40x40
                    sup_mask = F.interpolate(s_mask.float(), size=size, mode='bilinear', align_corners=True) 
                    
                    # 生成初版先验
                    prior_fg, prior_bg, prior_ae, _, _ = self.generate_prior_proto(qry_feat, [sup_feat], [sup_mask], (h, w), normalize=True)

                    # 恢复回 512x512
                    prior_fg = F.interpolate(prior_fg, size=(h, w), mode='bilinear', align_corners=True)  
                    prior_ae = F.interpolate(prior_ae, size=(h, w), mode='bilinear', align_corners=True)  
                    if (
                        not self.training
                        and query_id is not None
                    ):
                        import os
                        q_name = os.path.basename(str(query_id[0])).split('.')[0]
                        specific_save_dir = os.path.join("vis-prior-ours", q_name)
                        os.makedirs(specific_save_dir, exist_ok=True)
                        # 2. 获取当前类别 ID
                        c_idx = cat_idx[0].item() if cat_idx is not None else "NA"

                        # 3. 为了防止“同类+同Query+不同Support”导致覆盖
                        # 我们可以对支持图像 s_x 取一个简单的哈希值，或者使用一个随机后缀
                        # 这里推荐使用支持图像的一部分数据做哈希，能保证同一组输入永远得到同一个文件名
                        import hashlib
                        # 取第一张支持图的前 1000 个像素生成一个简短的 hash
                        support_tag = hashlib.md5(s_x[0].detach().cpu().numpy().tobytes()).hexdigest()[:6]

                        # 4. 组合成唯一文件名
                        # 格式：class[类别ID]_[Query名]_s[支持图摘要码]
                        unique_filename = f"class{c_idx}_{q_name}_s{support_tag}"

                        save_prior_vis(
                            prior_fg[0],
                            prior_ae[0],
                            prior_bg[0],
                            x[0],
                            unique_filename,
                            save_root=specific_save_dir
                        )
                    priors = torch.cat([prior_fg, prior_ae], dim=1) 
            else:
                priors = priors  
                prior_fg = priors[:, 0, ...].unsqueeze(1)  
                prior_ae = priors[:, 1, ...].unsqueeze(1)  
                
            # ========================================
            # Stage 2: SAM2 视频模式 (The "Memory Engine")
            # ========================================
            # 将离散的两张图，伪装成视频帧交给 SAM 2
            x = load_video_frames_from_data(x, offload_video_to_cpu=False)  
            s_x = load_video_frames_from_data(s_x, offload_video_to_cpu=False)
            
            with torch.no_grad():
                _, _, qry_feats, qry_poss, qry_sizes = self.sam2.get_image_feature_batch(x)
                _, _, sup_feats, sup_poss, sup_sizes = self.sam2.get_image_feature_batch(s_x)

            sup_fg = s_mask[:, 0, ...].unsqueeze(1)  
            
            # 【关键】把真实的 Support Mask 压入记忆库
            (sup_fg_preds, sup_fg_obj_ptrs, sup_fg_mem_feats, sup_fg_mem_poss) = self.sam2.add_new_mask_batch(sup_feats, sup_sizes, sup_fg)  
            (qry_fg_preds, qry_fg_obj_ptrs, qry_fg_mem_feats, qry_fg_mem_poss) = self.sam2.add_new_mask_batch(qry_feats, qry_sizes, prior_fg)  
            (qry_ae_preds, qry_ae_obj_ptrs, qry_ae_mem_feats, qry_ae_mem_poss) = self.sam2.add_new_mask_batch(qry_feats, qry_sizes, prior_ae)  

            # ========================================
            # Stage 3: 迭代记忆提纯 (Self-Correction)
            # ========================================
            sup_fg = F.interpolate(sup_fg, size=qry_sizes[-1], mode='bilinear', align_corners=True)
            prior_ae = F.interpolate(prior_ae, size=qry_sizes[-1], mode='bilinear', align_corners=True)
            prior_fg = F.interpolate(prior_fg, size=qry_sizes[-1], mode='bilinear', align_corners=True)

            
            prior_mem_qry_sup_fg = None
            save_dir = None
            if (
                not self.training
                and query_id is not None
            ):
                c_idx = cat_idx[0].item() if cat_idx is not None else "NA"

                # 2. 处理 query_id，只取文件名（防止路径冲突）
                import os
                q_name = os.path.basename(str(query_id[0])).split('.')[0]

                # 3. 组合成带有 class 标识的文件夹名
                # 结果示例: "vis-ours/class6_harbor_001"
                save_dir = os.path.join(
                    "vis-ours",
                    f"class{c_idx}_{q_name}" 
                )

                # 4. 创建文件夹
                os.makedirs(save_dir, exist_ok=True)

            prev_qry_ae_mem_feats = None
            prev_prior_ae = None

            num_refine = self.num_refine
            for i in range(10):
                before_prior = prior_ae.clone()
                qry_ae_mem_feats, prior_ae, prior_mem_qry_sup_fg = self.mem_refine(
                    sup_fg_mem_feats, qry_fg_mem_feats, qry_ae_mem_feats,
                    sup_fg, prior_fg, prior_ae,
                    size=qry_sizes[-1],
                    prior_mem_qry_sup_fg=prior_mem_qry_sup_fg
                )
                after_prior = prior_ae.clone()

                if prev_qry_ae_mem_feats is not None and prev_prior_ae is not None:
                    feat_scale = prev_qry_ae_mem_feats.abs().mean().clamp_min(1e-6)
                    prior_scale = prev_prior_ae.abs().mean().clamp_min(1e-6)
                    feat_delta = (qry_ae_mem_feats.detach() - prev_qry_ae_mem_feats).abs().mean() / feat_scale
                    prior_delta = (prior_ae.detach() - prev_prior_ae).abs().mean() / prior_scale
                    if feat_delta < self.early_stop_eps and prior_delta < self.early_stop_eps:
                        break

                prev_qry_ae_mem_feats = qry_ae_mem_feats.detach()
                prev_prior_ae = prior_ae.detach()

                if save_dir is not None:
                    save_refine_map(
                        before_prior[0],
                        x[0],
                        os.path.join(
                            save_dir,
                            f"iter{i}_before.png"
                        )
                    )

                    save_refine_map(
                        after_prior[0],
                        x[0],
                        os.path.join(
                            save_dir,
                            f"iter{i}_after.png"
                        )
                    )
            # ========================================
            # Stage 4: 解码输出 (Final Decoding)
            # ========================================

            sup_mask = F.interpolate(s_mask[:, 0, ...].unsqueeze(1).float(), size=qry_sizes[-1], mode='nearest')
            output_query, weights = self.sam2.propagate_in_video_batch_final(
                qry_feats, qry_poss, qry_sizes,
                sup_fg_mem_feats, sup_fg_mem_poss, sup_mask, sup_fg_preds, sup_fg_obj_ptrs,
                qry_ae_mem_feats, qry_ae_mem_poss, qry_ae_preds, qry_ae_obj_ptrs
            )
            output_query = output_query.squeeze(1)
            output_query = output_query.squeeze(1)
            pred = torch.sigmoid(
                output_query
            ).unsqueeze(1)
            
            if save_dir is not None:
                save_refine_map(
                    pred[0],
                    x[0],
                    os.path.join(
                        save_dir,
                        "final_pred.png"
                    )
                )
            if self.training:
                main_loss = self.criterion(output_query, y_m.float())
                aux_loss1 = torch.zeros_like(main_loss) # 预留辅助损失接口
                aux_loss2 = torch.zeros_like(main_loss)
                return output_query, main_loss, aux_loss1, aux_loss2
            else:
                return output_query, priors
