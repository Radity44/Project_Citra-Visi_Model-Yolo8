"""Object-Detection Knowledge Distillation losses (Feature Alignment + Logit Distillation)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureAlignmentProjector(nn.Module):
    """1x1 Conv + BN adapters aligning Student P3/P4/P5 channels to Teacher channels."""

    def __init__(self, student_channels: list[int], teacher_channels: list[int]) -> None:
        super().__init__()
        self.adapters = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(s_ch, t_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(t_ch),
            )
            for s_ch, t_ch in zip(student_channels, teacher_channels)
        ])

    def forward(self, student_feats: list[torch.Tensor]) -> list[torch.Tensor]:
        return [adapter(feat) for adapter, feat in zip(self.adapters, student_feats)]


class DetectionKDLoss(nn.Module):
    """Combined Feature-based + Logit-based Knowledge Distillation loss for YOLOv8."""

    def __init__(
        self,
        student_channels: list[int],
        teacher_channels: list[int],
        nc: int = 4,
        reg_max: int = 16,
        temperature: float = 2.0,
        beta_feat: float = 0.5,
        gamma_logit: float = 0.5,
    ) -> None:
        super().__init__()
        self.projector = FeatureAlignmentProjector(student_channels, teacher_channels)
        self.nc = nc
        self.reg_max = reg_max
        self.temperature = temperature
        self.beta_feat = beta_feat
        self.gamma_logit = gamma_logit

    def compute_feature_loss(
        self, student_feats: list[torch.Tensor], teacher_feats: list[torch.Tensor]
    ) -> torch.Tensor:
        proj_feats = self.projector(student_feats)
        loss = torch.tensor(0.0, device=proj_feats[0].device, dtype=torch.float32)
        for sf, tf in zip(proj_feats, teacher_feats):
            sf_n = F.normalize(sf.float(), p=2, dim=1)
            tf_n = F.normalize(tf.detach().float(), p=2, dim=1)
            loss = loss + F.mse_loss(sf_n, tf_n)
        return loss / max(1, len(proj_feats))

    def compute_logit_loss(
        self, student_preds: list[torch.Tensor], teacher_preds: list[torch.Tensor]
    ) -> torch.Tensor:
        """Distill classification logits (KL-Div) and box DFL logits (Smooth-L1) across scales."""
        box_ch = 4 * self.reg_max
        cls_loss = torch.tensor(0.0, device=student_preds[0].device, dtype=torch.float32)
        box_loss = torch.tensor(0.0, device=student_preds[0].device, dtype=torch.float32)
        T = self.temperature

        for sp, tp in zip(student_preds, teacher_preds):
            s_box, s_cls = sp[:, :box_ch, :, :].float(), sp[:, box_ch:, :, :].float()
            t_box, t_cls = tp[:, :box_ch, :, :].detach().float(), tp[:, box_ch:, :, :].detach().float()

            # Classification KL-divergence over class dimension
            s_log_prob = F.log_softmax(s_cls / T, dim=1)
            t_prob = F.softmax(t_cls / T, dim=1)
            cls_loss = cls_loss + F.kl_div(s_log_prob, t_prob, reduction="batchmean") * (T * T) / (
                sp.shape[2] * sp.shape[3]
            )

            # Box distribution distillation
            box_loss = box_loss + F.smooth_l1_loss(s_box, t_box)

        n_scales = max(1, len(student_preds))
        return (cls_loss + 0.1 * box_loss) / n_scales

    def forward(
        self,
        det_loss: torch.Tensor,
        student_feats: list[torch.Tensor],
        teacher_feats: list[torch.Tensor],
        student_preds: list[torch.Tensor],
        teacher_preds: list[torch.Tensor],
        alpha_det: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l_feat = self.compute_feature_loss(student_feats, teacher_feats)
        l_logit = self.compute_logit_loss(student_preds, teacher_preds)
        total = alpha_det * det_loss + self.beta_feat * l_feat + self.gamma_logit * l_logit
        breakdown = {
            "det_loss": float(det_loss.detach().item()),
            "feat_loss": float(l_feat.detach().item()),
            "logit_loss": float(l_logit.detach().item()),
            "total_loss": float(total.detach().item()),
        }
        return total, breakdown
