import torch
import torch.nn as nn
import timm


class M1OpticalSiameseSwin(nn.Module):
    """
    M1 — Siamese Swin-Tiny Optical Student.

    Inputs:
        optical_pre:  [B, 3, 256, 256]
        optical_post: [B, 3, 256, 256]

    Outputs:
        damage_logits: [B, 4]
        change_logits: [B, 1]
    """

    def __init__(self, num_classes=4, img_size=256):
        super().__init__()

        self.feature_dim = 768
        self.fusion_dim = self.feature_dim * 3

        # Shared-weight Swin-Tiny encoder, initialized from scratch.
        self.encoder = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=False,
            num_classes=0,
            img_size=img_size,
        )

        # Four-class building damage classification head.
        self.damage_head = nn.Sequential(
            nn.Linear(self.fusion_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

        # Binary damage-change detection head.
        self.change_head = nn.Sequential(
            nn.Linear(self.fusion_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1),
        )

    def forward(self, optical_pre, optical_post):

        if optical_pre.ndim != 4 or optical_post.ndim != 4:
            raise ValueError("Optical inputs must be four-dimensional.")

        if optical_pre.shape != optical_post.shape:
            raise ValueError("Pre- and post-disaster shapes must match.")

        if optical_pre.shape[1:] != (3, 256, 256):
            raise ValueError(
                f"Expected [B, 3, 256, 256], "
                f"received {tuple(optical_pre.shape)}."
            )

        batch_size = optical_pre.shape[0]

        # One shared encoder call for both temporal observations.
        paired_input = torch.cat(
            [optical_pre, optical_post],
            dim=0,
        )

        paired_features = self.encoder.forward_features(paired_input)

        # Separate pre- and post-disaster features.
        pre_features, post_features = paired_features.split(
            batch_size,
            dim=0,
        )

        # Global average pooling: [B, 8, 8, 768] -> [B, 768].
        pre_features = pre_features.mean(dim=(1, 2))
        post_features = post_features.mean(dim=(1, 2))

        # Temporal feature fusion.
        difference = torch.abs(post_features - pre_features)

        fused_features = torch.cat(
            [pre_features, post_features, difference],
            dim=1,
        )

        damage_logits = self.damage_head(fused_features)
        change_logits = self.change_head(fused_features)

        return damage_logits, change_logits
