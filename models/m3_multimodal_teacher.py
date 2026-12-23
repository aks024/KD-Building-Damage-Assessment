from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# ============================================================
# PROJECT PATHS AND VMAMBA IMPORT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VMAMBA_ROOT = PROJECT_ROOT / "external" / "VMamba"

if str(VMAMBA_ROOT) not in sys.path:
    sys.path.insert(0, str(VMAMBA_ROOT))

from vmamba import Backbone_VSSM


# ============================================================
# MODEL CONFIGURATION
# ============================================================

NUM_CLASSES = 4
EMBED_DIM = 256
NUM_ATTENTION_HEADS = 4
NUM_CROSS_ATTENTION_LAYERS = 2
FUSION_GRID_SIZE = 8

OPTICAL_CHANNELS = {
    "head": 384,
    "fusion": 768,
}

SAR_CHANNELS = {
    "head": 192,
    "fusion": 96,
}

OPTICAL_MEAN = (0.485, 0.456, 0.406)
OPTICAL_STD = (0.229, 0.224, 0.225)

OPTICAL_PRETRAINED_CHECKPOINT = (
    PROJECT_ROOT
    / "pretrained"
    / "swin_large_patch4_window12_384_22kto1k.pth"
)


def load_local_swin_checkpoint(model, checkpoint_path):
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Swin-Large checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise RuntimeError("Unexpected Swin checkpoint structure.")

    source_state = checkpoint["model"]
    mapped_state = {}

    for key, value in source_state.items():
        new_key = key

        if ".downsample." in key:
            for stage in range(3):
                old_prefix = f"layers.{stage}.downsample."
                if old_prefix in key:
                    new_key = key.replace(
                        old_prefix,
                        f"layers_{stage + 1}.downsample.",
                        1,
                    )
                    break
        else:
            for stage in range(4):
                old_prefix = f"layers.{stage}."
                if old_prefix in key:
                    new_key = key.replace(
                        old_prefix,
                        f"layers_{stage}.",
                        1,
                    )
                    break

        mapped_state[new_key] = value

    target_state = model.state_dict()

    missing = [
        key for key in target_state
        if key not in mapped_state
    ]

    mismatched = [
        (
            key,
            tuple(mapped_state[key].shape),
            tuple(target_state[key].shape),
        )
        for key in target_state
        if key in mapped_state
        and mapped_state[key].shape != target_state[key].shape
    ]

    if missing or mismatched:
        raise RuntimeError(
            "Swin checkpoint compatibility validation failed. "
            f"Missing keys: {missing}; shape mismatches: {mismatched}"
        )

    compatible_state = {
        key: mapped_state[key]
        for key in target_state
    }

    model.load_state_dict(compatible_state, strict=True)


# ============================================================
# CROSS-MODAL BIDIRECTIONAL ATTENTION
# ============================================================

class BidirectionalCrossAttentionLayer(nn.Module):
    """
    One bidirectional cross-attention layer.

    Optical tokens attend to SAR tokens.
    SAR tokens attend to optical tokens.

    Both updates use the representations from the beginning
    of the layer, followed by independent residual and FFN
    updates.
    """

    def __init__(
        self,
        embed_dim=EMBED_DIM,
        num_heads=NUM_ATTENTION_HEADS,
        dropout=0.1,
        mlp_ratio=4,
    ):
        super().__init__()

        self.optical_norm1 = nn.LayerNorm(embed_dim)
        self.sar_norm1 = nn.LayerNorm(embed_dim)

        self.optical_cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.sar_cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.optical_norm2 = nn.LayerNorm(embed_dim)
        self.sar_norm2 = nn.LayerNorm(embed_dim)

        hidden_dim = embed_dim * mlp_ratio

        self.optical_ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

        self.sar_ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, optical_tokens, sar_tokens):

        optical_query = self.optical_norm1(optical_tokens)
        sar_query = self.sar_norm1(sar_tokens)

        # Bidirectional cross-attention.
        optical_update, _ = self.optical_cross_attention(
            query=optical_query,
            key=sar_query,
            value=sar_query,
            need_weights=False,
        )

        sar_update, _ = self.sar_cross_attention(
            query=sar_query,
            key=optical_query,
            value=optical_query,
            need_weights=False,
        )

        optical_tokens = optical_tokens + optical_update
        sar_tokens = sar_tokens + sar_update

        optical_tokens = optical_tokens + self.optical_ffn(
            self.optical_norm2(optical_tokens)
        )

        sar_tokens = sar_tokens + self.sar_ffn(
            self.sar_norm2(sar_tokens)
        )

        return optical_tokens, sar_tokens


# ============================================================
# CLASSIFICATION HEAD
# ============================================================

class DamageClassificationHead(nn.Module):

    def __init__(
        self,
        input_dim=EMBED_DIM,
        num_classes=NUM_CLASSES,
        dropout=0.3,
    ):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, features):
        return self.classifier(features)


# ============================================================
# M3 MULTIMODAL TEACHER
# ============================================================

class M3MultimodalTeacher(nn.Module):
    """
    M3: Swin-Large + VMamba-Small multimodal teacher.

    Optical:
        Input:  [B, 3, 256, 256]
        Stage 1: [B, 32, 32, 384] -> optical damage head
        Stage 2: [B, 16, 16, 768] -> 8x8 optical fusion tokens

    SAR:
        Input:  [B, 2, 32, 32]
        Stage 0: [B, 96, 8, 8] -> SAR fusion tokens
        Stage 1: [B, 192, 4, 4] -> SAR damage head

    Missing modality states:
        BOTH = 0
        OPTICAL_ONLY = 1
        SAR_ONLY = 2

    A sample with neither modality is invalid and excluded
    from all losses.
    """

    BOTH = 0
    OPTICAL_ONLY = 1
    SAR_ONLY = 2

    def __init__(
        self,
        num_classes=NUM_CLASSES,
        optical_pretrained=True,
        checkpoint_swin_stage2=True,
        attention_dropout=0.1,
        classifier_dropout=0.3,
        loss_mode="baseline",
    ):
        super().__init__()

        self.num_classes = num_classes
        self.embed_dim = EMBED_DIM

        # ----------------------------------------------------
        # Optical normalization
        # ----------------------------------------------------

        self.register_buffer(
            "optical_mean",
            torch.tensor(OPTICAL_MEAN).view(1, 3, 1, 1),
            persistent=True,
        )

        self.register_buffer(
            "optical_std",
            torch.tensor(OPTICAL_STD).view(1, 3, 1, 1),
            persistent=True,
        )

        # ----------------------------------------------------
        # Swin-Large optical backbone
        # ----------------------------------------------------

        self.optical_backbone = timm.create_model(
            "swin_large_patch4_window12_384",
            pretrained=False,
            features_only=True,
            out_indices=(1, 2),
            img_size=256,
        )

        if optical_pretrained:
            load_local_swin_checkpoint(
                self.optical_backbone,
                OPTICAL_PRETRAINED_CHECKPOINT,
            )

        optical_channels = self.optical_backbone.feature_info.channels()

        if optical_channels != [384, 768]:
            raise RuntimeError(
                "Unexpected Swin feature channels. "
                f"Expected [384, 768], received {optical_channels}."
            )

        self.checkpoint_swin_stage2 = checkpoint_swin_stage2

        if checkpoint_swin_stage2:
            swin_core = getattr(
                self.optical_backbone,
                "model",
                self.optical_backbone,
            )

            if not hasattr(swin_core, "layers_2"):
                raise RuntimeError(
                    "Could not locate Swin Stage 2 for gradient checkpointing."
                )

            swin_core.layers_2.grad_checkpointing = True

        # ----------------------------------------------------
        # VMamba-Small SAR backbone
        # ----------------------------------------------------

        self.sar_backbone = Backbone_VSSM(
            out_indices=(0, 1),
            pretrained=None,
            norm_layer="ln2d",
            depths=[2, 2, 15, 2],
            dims=96,
            drop_path_rate=0.3,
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

        # Freeze VMamba components unused by the truncated M3 forward path.
        for module in (
            self.sar_backbone.layers[1].downsample,
            self.sar_backbone.layers[2],
            self.sar_backbone.layers[3],
        ):
            for parameter in module.parameters():
                parameter.requires_grad = False

        # ----------------------------------------------------
        # Optical branch-specific head
        # Stage 1: 384 channels
        # Temporal concat: 384 * 3 = 1152
        # ----------------------------------------------------

        self.optical_head_projection = nn.Sequential(
            nn.Linear(3 * OPTICAL_CHANNELS["head"], EMBED_DIM),
            nn.LayerNorm(EMBED_DIM),
            nn.GELU(),
        )

        self.optical_classifier = DamageClassificationHead(
            input_dim=EMBED_DIM,
            num_classes=num_classes,
            dropout=classifier_dropout,
        )

        # ----------------------------------------------------
        # SAR branch-specific head
        # Stage 1 post-disaster representation: 192 channels
        # ----------------------------------------------------

        self.sar_head_projection = nn.Sequential(
            nn.Linear(SAR_CHANNELS["head"], EMBED_DIM),
            nn.LayerNorm(EMBED_DIM),
            nn.GELU(),
        )

        self.sar_classifier = DamageClassificationHead(
            input_dim=EMBED_DIM,
            num_classes=num_classes,
            dropout=classifier_dropout,
        )

        # ----------------------------------------------------
        # Optical fusion projection
        # Stage 2 temporal concat: 768 * 3 = 2304
        # Spatial grid is reduced from 16x16 to 8x8.
        # ----------------------------------------------------

        self.optical_fusion_projection = nn.Sequential(
            nn.Linear(3 * OPTICAL_CHANNELS["fusion"], EMBED_DIM),
            nn.LayerNorm(EMBED_DIM),
            nn.GELU(),
        )

        # ----------------------------------------------------
        # SAR fusion projection
        # Stage 0 temporal concat: 96 * 3 = 288
        # ----------------------------------------------------

        self.sar_fusion_projection = nn.Sequential(
            nn.Linear(3 * SAR_CHANNELS["fusion"], EMBED_DIM),
            nn.LayerNorm(EMBED_DIM),
            nn.GELU(),
        )

        # ----------------------------------------------------
        # Two-layer, four-head bidirectional cross-attention
        # ----------------------------------------------------

        self.cross_modal_layers = nn.ModuleList([
            BidirectionalCrossAttentionLayer(
                embed_dim=EMBED_DIM,
                num_heads=NUM_ATTENTION_HEADS,
                dropout=attention_dropout,
            )
            for _ in range(NUM_CROSS_ATTENTION_LAYERS)
        ])

        # ----------------------------------------------------
        # Gated fusion
        # ----------------------------------------------------

        self.fusion_gate = nn.Sequential(
            nn.Linear(2 * EMBED_DIM, EMBED_DIM),
            nn.Sigmoid(),
        )

        self.fused_norm = nn.LayerNorm(EMBED_DIM)

        # ----------------------------------------------------
        # Availability conditioning
        # ----------------------------------------------------

        self.availability_embedding = nn.Embedding(
            num_embeddings=3,
            embedding_dim=EMBED_DIM,
        )

        nn.init.normal_(
            self.availability_embedding.weight,
            mean=0.0,
            std=0.01,
        )

        # ----------------------------------------------------
        # Fused damage classification head
        # ----------------------------------------------------

        self.fused_classifier = DamageClassificationHead(
            input_dim=EMBED_DIM,
            num_classes=num_classes,
            dropout=classifier_dropout,
        )

        # ----------------------------------------------------
        # Damage-presence head
        # ----------------------------------------------------

        self.damage_presence_head = nn.Sequential(
            nn.Linear(EMBED_DIM, 64),
            nn.GELU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(64, 1),
        )

        # ----------------------------------------------------
        # Configurable loss criteria
        # ----------------------------------------------------

        valid_loss_modes = {
            "baseline",
            "effective",
            "effective_presence",
        }

        if loss_mode not in valid_loss_modes:
            raise ValueError(
                f"Invalid loss_mode={loss_mode!r}. "
                f"Choose from {sorted(valid_loss_modes)}."
            )

        self.loss_mode = loss_mode

        class_weights = None
        presence_pos_weight = None

        if loss_mode in {"effective", "effective_presence"}:
            # Training-split class counts:
            # no-damage, minor-damage, major-damage, destroyed.
            class_counts = torch.tensor(
                [19122, 1066, 2460, 1360],
                dtype=torch.float64,
            )

            beta = 0.999
            effective_numbers = 1.0 - torch.pow(
                beta, class_counts
            )
            class_weights = (1.0 - beta) / effective_numbers
            class_weights = (
                class_weights / class_weights.mean()
            ).float()

        if loss_mode == "effective_presence":
            presence_pos_weight = torch.tensor(
                [1.98],
                dtype=torch.float32,
            )

        # Non-persistent buffers move with the model but do not
        # introduce new state-dictionary checkpoint keys.
        self.register_buffer(
            "damage_class_weights",
            class_weights,
            persistent=False,
        )

        self.register_buffer(
            "damage_presence_pos_weight",
            presence_pos_weight,
            persistent=False,
        )

    # ========================================================
    # INPUT VALIDATION
    # ========================================================

    @staticmethod
    def _validate_pair(pre, post, name):

        if (pre is None) != (post is None):
            raise ValueError(
                f"{name}: pre and post tensors must both be supplied or both be None."
            )

        if pre is None:
            return

        if not torch.is_tensor(pre) or not torch.is_tensor(post):
            raise TypeError(f"{name}: inputs must be torch tensors.")

        if pre.shape != post.shape:
            raise ValueError(
                f"{name}: pre/post shape mismatch: "
                f"{tuple(pre.shape)} vs {tuple(post.shape)}"
            )

        if pre.device != post.device:
            raise ValueError(f"{name}: pre/post tensors must share a device.")

    @staticmethod
    def _validate_image_shape(tensor, expected_channels, expected_size, name):

        expected = (
            tensor.shape[0],
            expected_channels,
            expected_size,
            expected_size,
        )

        if tuple(tensor.shape) != expected:
            raise ValueError(
                f"{name}: expected shape {expected}, "
                f"received {tuple(tensor.shape)}."
            )

    def _prepare_availability_mask(
        self,
        mask,
        modality_present,
        batch_size,
        device,
        name,
    ):

        if mask is None:
            return torch.full(
                (batch_size,),
                modality_present,
                dtype=torch.bool,
                device=device,
            )

        if not torch.is_tensor(mask):
            raise TypeError(f"{name} must be a torch tensor.")

        if mask.shape != (batch_size,):
            raise ValueError(
                f"{name} must have shape ({batch_size},), "
                f"received {tuple(mask.shape)}."
            )

        if mask.device != device:
            raise ValueError(f"{name} must be on the input device.")

        if mask.dtype != torch.bool:
            raise TypeError(f"{name} must have boolean dtype.")

        if not modality_present and mask.any().item():
            raise ValueError(
                f"{name} indicates available samples, but the modality tensors are None."
            )

        return mask

    # ========================================================
    # BACKBONE ENCODING
    # ========================================================

    def _encode_optical(self, pre, post):

        batch_size = pre.shape[0]

        pre = (pre - self.optical_mean) / self.optical_std
        post = (post - self.optical_mean) / self.optical_std

        combined = torch.cat((pre, post), dim=0)

        features = self.optical_backbone(combined)

        if len(features) != 2:
            raise RuntimeError(
                f"Expected two Swin feature stages, received {len(features)}."
            )

        stage1, stage2 = features

        if stage1.ndim != 4 or stage2.ndim != 4:
            raise RuntimeError("Unexpected Swin feature tensor dimensions.")

        # Swin outputs NHWC.
        if stage1.shape[-1] != OPTICAL_CHANNELS["head"]:
            raise RuntimeError(
                f"Unexpected optical Stage 1 shape: {tuple(stage1.shape)}"
            )

        if stage2.shape[-1] != OPTICAL_CHANNELS["fusion"]:
            raise RuntimeError(
                f"Unexpected optical Stage 2 shape: {tuple(stage2.shape)}"
            )

        stage1_pre, stage1_post = stage1.split(batch_size, dim=0)
        stage2_pre, stage2_post = stage2.split(batch_size, dim=0)

        return (
            stage1_pre,
            stage1_post,
            stage2_pre,
            stage2_post,
        )

    def _encode_sar(self, pre, post):

        batch_size = pre.shape[0]

        combined = torch.cat((pre, post), dim=0)

        # Execute only VMamba Stages 0 and 1.
        # Later stages are not used by M3 and are intentionally skipped.
        backbone = self.sar_backbone
        x = backbone.patch_embed(combined)

        features = []

        for stage_index in range(2):
            layer = backbone.layers[stage_index]
            stage_output = layer.blocks(x)

            # Stage 0 downsampling is required to produce Stage 1 input.
            # Stage 1 downsampling is unnecessary because M3 stops at Stage 1.
            if stage_index == 0:
                x = layer.downsample(stage_output)

            if stage_index in backbone.out_indices:
                norm_layer = getattr(
                    backbone,
                    f"outnorm{stage_index}",
                )
                stage_feature = norm_layer(stage_output)

                if not backbone.channel_first:
                    stage_feature = stage_feature.permute(0, 3, 1, 2)

                features.append(stage_feature.contiguous())

        if len(features) != 2:
            raise RuntimeError(
                f"Expected two VMamba feature stages, received {len(features)}."
            )

        stage0, stage1 = features

        if tuple(stage0.shape[1:]) != (96, 8, 8):
            raise RuntimeError(
                f"Unexpected SAR Stage 0 shape: {tuple(stage0.shape)}"
            )

        if tuple(stage1.shape[1:]) != (192, 4, 4):
            raise RuntimeError(
                f"Unexpected SAR Stage 1 shape: {tuple(stage1.shape)}"
            )

        stage0_pre, stage0_post = stage0.split(batch_size, dim=0)
        stage1_pre, stage1_post = stage1.split(batch_size, dim=0)

        return (
            stage0_pre,
            stage0_post,
            stage1_pre,
            stage1_post,
        )

    # ========================================================
    # TEMPORAL FEATURE CONSTRUCTION
    # ========================================================

    @staticmethod
    def _temporal_concat(pre, post, channel_dim=-1):

        return torch.cat(
            (pre, post, torch.abs(post - pre)),
            dim=channel_dim,
        )

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        pre_optical=None,
        post_optical=None,
        pre_sar=None,
        post_sar=None,
        optical_mask=None,
        sar_mask=None,
    ):

        self._validate_pair(pre_optical, post_optical, "Optical")
        self._validate_pair(pre_sar, post_sar, "SAR")

        optical_present = pre_optical is not None
        sar_present = pre_sar is not None

        reference = (
            pre_optical
            if optical_present
            else pre_sar
            if sar_present
            else None
        )

        if reference is not None:
            batch_size = reference.shape[0]
            device = reference.device

            if optical_present and sar_present:
                if pre_optical.shape[0] != pre_sar.shape[0]:
                    raise ValueError("Optical and SAR batch sizes must match.")

                if pre_optical.device != pre_sar.device:
                    raise ValueError("Optical and SAR tensors must share a device.")

        else:
            if optical_mask is not None:
                batch_size = optical_mask.shape[0]
                device = optical_mask.device
            elif sar_mask is not None:
                batch_size = sar_mask.shape[0]
                device = sar_mask.device
            else:
                raise ValueError(
                    "Cannot infer batch size: supply at least one modality "
                    "or an explicit availability mask."
                )

        optical_available = self._prepare_availability_mask(
            optical_mask,
            optical_present,
            batch_size,
            device,
            "optical_mask",
        )

        sar_available = self._prepare_availability_mask(
            sar_mask,
            sar_present,
            batch_size,
            device,
            "sar_mask",
        )

        if optical_present:
            self._validate_image_shape(
                pre_optical, 3, 256, "pre_optical"
            )
            self._validate_image_shape(
                post_optical, 3, 256, "post_optical"
            )

        if sar_present:
            self._validate_image_shape(
                pre_sar, 2, 32, "pre_sar"
            )
            self._validate_image_shape(
                post_sar, 2, 32, "post_sar"
            )

        valid = optical_available | sar_available

        parameter = next(self.parameters())
        dtype = parameter.dtype

        # ----------------------------------------------------
        # Initialize branch representations and tokens.
        # index_copy preserves gradients for encoded samples.
        # ----------------------------------------------------

        optical_features = torch.zeros(
            batch_size, EMBED_DIM, device=device, dtype=dtype
        )

        sar_features = torch.zeros(
            batch_size, EMBED_DIM, device=device, dtype=dtype
        )

        optical_tokens = torch.zeros(
            batch_size,
            FUSION_GRID_SIZE * FUSION_GRID_SIZE,
            EMBED_DIM,
            device=device,
            dtype=dtype,
        )

        sar_tokens = torch.zeros_like(optical_tokens)

        # ----------------------------------------------------
        # Optical pathway: encode available samples only.
        # ----------------------------------------------------

        optical_indices = torch.where(optical_available)[0]

        if optical_indices.numel() > 0:

            optical_pre = pre_optical.index_select(0, optical_indices)
            optical_post = post_optical.index_select(0, optical_indices)

            (
                opt_head_pre,
                opt_head_post,
                opt_fusion_pre,
                opt_fusion_post,
            ) = self._encode_optical(optical_pre, optical_post)

            # Optical branch-specific damage representation.
            optical_temporal_head = self._temporal_concat(
                opt_head_pre,
                opt_head_post,
                channel_dim=-1,
            )

            optical_temporal_head = optical_temporal_head.permute(
                0, 3, 1, 2
            ).contiguous()

            optical_pooled = F.adaptive_avg_pool2d(
                optical_temporal_head,
                output_size=1,
            ).flatten(1)

            encoded_optical_features = self.optical_head_projection(
                optical_pooled
            )

            optical_features = optical_features.index_copy(
                0,
                optical_indices,
                encoded_optical_features,
            )

            # Optical fusion representation.
            optical_temporal_fusion = self._temporal_concat(
                opt_fusion_pre,
                opt_fusion_post,
                channel_dim=-1,
            )

            optical_temporal_fusion = optical_temporal_fusion.permute(
                0, 3, 1, 2
            ).contiguous()

            optical_temporal_fusion = F.adaptive_avg_pool2d(
                optical_temporal_fusion,
                output_size=(
                    FUSION_GRID_SIZE,
                    FUSION_GRID_SIZE,
                ),
            )

            optical_temporal_fusion = optical_temporal_fusion.permute(
                0, 2, 3, 1
            ).contiguous()

            optical_temporal_fusion = optical_temporal_fusion.flatten(
                1, 2
            )

            encoded_optical_tokens = self.optical_fusion_projection(
                optical_temporal_fusion
            )

            optical_tokens = optical_tokens.index_copy(
                0,
                optical_indices,
                encoded_optical_tokens,
            )

        # ----------------------------------------------------
        # SAR pathway: encode available samples only.
        # ----------------------------------------------------

        sar_indices = torch.where(sar_available)[0]

        if sar_indices.numel() > 0:

            sar_pre = pre_sar.index_select(0, sar_indices)
            sar_post = post_sar.index_select(0, sar_indices)

            (
                sar_fusion_pre,
                sar_fusion_post,
                _sar_head_pre,
                sar_head_post,
            ) = self._encode_sar(sar_pre, sar_post)

            # SAR branch-specific head uses post-disaster Stage 1.
            sar_pooled = F.adaptive_avg_pool2d(
                sar_head_post,
                output_size=1,
            ).flatten(1)

            encoded_sar_features = self.sar_head_projection(
                sar_pooled
            )

            sar_features = sar_features.index_copy(
                0,
                sar_indices,
                encoded_sar_features,
            )

            # SAR fusion uses Stage 0 temporal representation.
            sar_temporal_fusion = self._temporal_concat(
                sar_fusion_pre,
                sar_fusion_post,
                channel_dim=1,
            )

            sar_temporal_fusion = sar_temporal_fusion.permute(
                0, 2, 3, 1
            ).contiguous()

            sar_temporal_fusion = sar_temporal_fusion.flatten(
                1, 2
            )

            encoded_sar_tokens = self.sar_fusion_projection(
                sar_temporal_fusion
            )

            sar_tokens = sar_tokens.index_copy(
                0,
                sar_indices,
                encoded_sar_tokens,
            )

        # ----------------------------------------------------
        # Selective cross-modal attention and gated fusion.
        # Only samples with both modalities enter attention.
        # ----------------------------------------------------

        both_indices = torch.where(
            optical_available & sar_available
        )[0]

        optical_only_indices = torch.where(
            optical_available & ~sar_available
        )[0]

        sar_only_indices = torch.where(
            sar_available & ~optical_available
        )[0]

        fused_tokens = torch.zeros_like(optical_tokens)

        if both_indices.numel() > 0:

            both_optical = optical_tokens.index_select(
                0, both_indices
            )

            both_sar = sar_tokens.index_select(
                0, both_indices
            )

            for attention_layer in self.cross_modal_layers:
                both_optical, both_sar = attention_layer(
                    both_optical,
                    both_sar,
                )

            gate = self.fusion_gate(
                torch.cat(
                    (both_optical, both_sar),
                    dim=-1,
                )
            )

            both_fused = self.fused_norm(
                gate * both_optical
                + (1.0 - gate) * both_sar
            )

            fused_tokens = fused_tokens.index_copy(
                0,
                both_indices,
                both_fused,
            )

        if optical_only_indices.numel() > 0:

            fused_tokens = fused_tokens.index_copy(
                0,
                optical_only_indices,
                optical_tokens.index_select(
                    0, optical_only_indices
                ),
            )

        if sar_only_indices.numel() > 0:

            fused_tokens = fused_tokens.index_copy(
                0,
                sar_only_indices,
                sar_tokens.index_select(
                    0, sar_only_indices
                ),
            )

        # ----------------------------------------------------
        # Pool tokens and apply availability conditioning.
        # ----------------------------------------------------

        fused_features = fused_tokens.mean(dim=1)

        availability_state = torch.full(
            (batch_size,),
            self.BOTH,
            dtype=torch.long,
            device=device,
        )

        availability_state = torch.where(
            optical_available & ~sar_available,
            torch.full_like(
                availability_state,
                self.OPTICAL_ONLY,
            ),
            availability_state,
        )

        availability_state = torch.where(
            sar_available & ~optical_available,
            torch.full_like(
                availability_state,
                self.SAR_ONLY,
            ),
            availability_state,
        )

        fused_features = fused_features + self.availability_embedding(
            availability_state
        )

        # ----------------------------------------------------
        # Classification outputs.
        # ----------------------------------------------------

        optical_logits = self.optical_classifier(
            optical_features
        )

        sar_logits = self.sar_classifier(
            sar_features
        )

        fused_logits = self.fused_classifier(
            fused_features
        )

        damage_presence_logits = self.damage_presence_head(
            fused_features
        ).squeeze(-1)

        return {
            "optical_logits": optical_logits,
            "sar_logits": sar_logits,
            "fused_logits": fused_logits,
            "damage_presence_logits": damage_presence_logits,

            "optical_features": optical_features,
            "sar_features": sar_features,
            "fused_features": fused_features,

            "optical_tokens": optical_tokens,
            "sar_tokens": sar_tokens,
            "fused_tokens": fused_tokens,

            "optical_available": optical_available,
            "sar_available": sar_available,
            "valid": valid,
            "availability_state": availability_state,
        }

    # ========================================================
    # MULTI-HEAD TRAINING LOSS
    # ========================================================

    def compute_losses(
        self,
        preds,
        labels,
        optical_available,
        sar_available,
    ):

        if labels.ndim != 1:
            raise ValueError("labels must have shape [B].")

        if labels.dtype != torch.long:
            labels = labels.long()

        if optical_available.shape != labels.shape:
            raise ValueError("optical_available must have shape [B].")

        if sar_available.shape != labels.shape:
            raise ValueError("sar_available must have shape [B].")

        optical_available = optical_available.bool()
        sar_available = sar_available.bool()

        valid = optical_available | sar_available

        if not torch.equal(valid, preds["valid"]):
            raise ValueError(
                "Loss availability masks do not match forward-pass masks."
            )

        # Differentiable zero for an unavailable branch.
        zero_loss = preds["fused_logits"].sum() * 0.0

        # Fused damage classification: all valid samples.
        if valid.any():
            fused_loss = F.cross_entropy(
                preds["fused_logits"][valid],
                labels[valid],
                weight=self.damage_class_weights,
            )
        else:
            fused_loss = zero_loss

        # Optical damage classification: optical samples only.
        if optical_available.any():
            optical_loss = F.cross_entropy(
                preds["optical_logits"][optical_available],
                labels[optical_available],
                weight=self.damage_class_weights,
            )
        else:
            optical_loss = zero_loss

        # SAR damage classification: SAR samples only.
        if sar_available.any():
            sar_loss = F.cross_entropy(
                preds["sar_logits"][sar_available],
                labels[sar_available],
                weight=self.damage_class_weights,
            )
        else:
            sar_loss = zero_loss

        # Binary damage-presence target:
        # 0 = no damage; 1 = any damage class.
        presence_targets = labels.ne(0).float()

        if valid.any():
            presence_loss = F.binary_cross_entropy_with_logits(
                preds["damage_presence_logits"][valid],
                presence_targets[valid],
                pos_weight=self.damage_presence_pos_weight,
            )
        else:
            presence_loss = zero_loss

        total_loss = (
            0.50 * fused_loss
            + 0.25 * optical_loss
            + 0.25 * sar_loss
            + 0.30 * presence_loss
        )

        return {
            "total": total_loss,
            "fused": fused_loss,
            "optical": optical_loss,
            "sar": sar_loss,
            "presence": presence_loss,
        }


# ============================================================
# CONVENIENCE FACTORY
# ============================================================

def build_m3_teacher(
    optical_pretrained=True,
    checkpoint_swin_stage2=True,
    loss_mode="baseline",
):
    return M3MultimodalTeacher(
        optical_pretrained=optical_pretrained,
        checkpoint_swin_stage2=checkpoint_swin_stage2,
        loss_mode=loss_mode,
    )


if __name__ == "__main__":

    print("M3MultimodalTeacher module loaded.")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"VMamba source: {VMAMBA_ROOT}")
    print(f"Optical channels: {OPTICAL_CHANNELS}")
    print(f"SAR channels: {SAR_CHANNELS}")
    print(f"Attention heads: {NUM_ATTENTION_HEADS}")
    print(f"Cross-attention layers: {NUM_CROSS_ATTENTION_LAYERS}")
    print(f"Fusion grid: {FUSION_GRID_SIZE}x{FUSION_GRID_SIZE}")
