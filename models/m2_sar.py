from pathlib import Path
import sys

import torch
import torch.nn as nn


# ============================================================
# VMAMBA IMPORT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VMAMBA_ROOT = PROJECT_ROOT / "external" / "VMamba"

if str(VMAMBA_ROOT) not in sys.path:
    sys.path.insert(0, str(VMAMBA_ROOT))

from vmamba import Backbone_VSSM


# ============================================================
# M2 — SIAMESE VMAMBA-TINY SAR STUDENT
# ============================================================

class M2SARSiameseVMamba(nn.Module):

    def __init__(self, num_classes=4):
        super().__init__()

        self.feature_dim = 768
        self.fusion_dim = self.feature_dim * 3

        # Shared encoder for pre- and post-disaster SAR.
        self.encoder = Backbone_VSSM(
            out_indices=(3,),
            pretrained=None,
            norm_layer="ln2d",

            depths=[2, 2, 5, 2],
            dims=96,
            drop_path_rate=0.2,

            patch_size=4,
            in_chans=2,
            num_classes=1000,

            ssm_d_state=1,
            ssm_ratio=2.0,
            ssm_dt_rank="auto",
            ssm_act_layer="silu",
            ssm_conv=3,
            ssm_conv_bias=False,
            ssm_drop_rate=0.0,
            ssm_init="v0",
            forward_type="v05_noz",

            mlp_ratio=4.0,
            mlp_act_layer="gelu",
            mlp_drop_rate=0.0,
            gmlp=False,

            patch_norm=True,
            downsample_version="v3",
            patchembed_version="v2",

            use_checkpoint=False,
            posembed=False,
            imgsize=224,
        )

        # Temporal damage classification head.
        self.classifier = nn.Sequential(
            nn.Linear(self.fusion_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, sar_pre, sar_post):

        if sar_pre.ndim != 4 or sar_post.ndim != 4:
            raise ValueError(
                "SAR inputs must have shape [B, 2, 32, 32]."
            )

        if sar_pre.shape != sar_post.shape:
            raise ValueError(
                "Pre- and post-disaster SAR shapes must match."
            )

        if sar_pre.shape[1:] != (2, 32, 32):
            raise ValueError(
                f"Expected [B, 2, 32, 32], "
                f"received {tuple(sar_pre.shape)}."
            )

        batch_size = sar_pre.shape[0]

        # One encoder call with shared weights.
        paired_input = torch.cat(
            [sar_pre, sar_post],
            dim=0,
        )

        paired_features = self.encoder(paired_input)[0]

        # Separate pre- and post-disaster features.
        pre_features, post_features = paired_features.split(
            batch_size,
            dim=0,
        )

        # Global spatial pooling.
        pre_features = pre_features.mean(dim=(2, 3))
        post_features = post_features.mean(dim=(2, 3))

        # Temporal feature fusion.
        difference = torch.abs(
            post_features - pre_features
        )

        fused_features = torch.cat(
            [
                pre_features,
                post_features,
                difference,
            ],
            dim=1,
        )

        return self.classifier(fused_features)
