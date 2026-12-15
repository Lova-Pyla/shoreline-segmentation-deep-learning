
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# BASIC CONVOLUTIONAL BLOCK
# ============================================================
# Two successive 3x3 convolutions.
# Each convolution is followed by BatchNorm and ReLU.
# Used in the encoder, bottleneck and decoder.
# ============================================================

def conv_block(in_channels, out_channels):

    return nn.Sequential(

        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),

        nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )


# ============================================================
# 1. SPATIAL FEATURE HIGHLIGHTING BLOCK (SFHB)
# ============================================================
# Applied after encoder stages E1, E2 and E3.
#
# Two parallel branches:
#
# 1. Spatial response branch:
#    Conv 3x3 -> ReLU -> Conv 1x1
#    -> tanh -> exp(-abs(.))
#
# 2. Feature weighting branch:
#    Conv 3x3 -> ReLU -> Conv 1x1 -> Sigmoid
#
# Spatial modulation gate:
#    G = P * W
#
# Residual spatial modulation:
#    F' = F * (1 + G)
#
# Feature fusion:
#    Conv 1x1 -> BN -> ReLU
# ============================================================

class SFHB(nn.Module):

    def __init__(self, channels):
        super().__init__()

        # ----------------------------------------------------
        # Spatial Response Branch
        # ----------------------------------------------------
        self.response_branch = nn.Sequential(

            nn.Conv2d(
                channels,
                channels // 2,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels // 2,
                1,
                kernel_size=1
            )
        )

        # ----------------------------------------------------
        # Feature Weighting Branch
        # ----------------------------------------------------
        self.feature_weight_branch = nn.Sequential(

            nn.Conv2d(
                channels,
                channels // 2,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels // 2,
                1,
                kernel_size=1
            ),
            nn.Sigmoid()
        )

        # ----------------------------------------------------
        # Feature Fusion
        # ----------------------------------------------------
        self.feature_fusion = nn.Sequential(

            nn.Conv2d(
                channels,
                channels,
                kernel_size=1
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, F):

        # Spatial response
        R = self.response_branch(F)

        # Bounded spatial response
        R_tilde = torch.tanh(R)

        # Response-derived spatial cue
        P = torch.exp(-torch.abs(R_tilde))

        # Learned spatial feature weighting
        W = self.feature_weight_branch(F)

        # Spatial modulation gate
        G = P * W

        # Residual spatial modulation
        F_modulated = F * (1.0 + G)

        # Feature fusion
        F_sfhb = self.feature_fusion(F_modulated)

        return F_sfhb


# ============================================================
# 2. MULTI-SCALE CONTEXTUAL MODULATION MODULE (MSCM)
# ============================================================
# Applied first in the bottleneck refinement sequence.
#
# Two parallel paths:
#
# 1. Spatial modulation path:
#    Conv 3x3 -> ReLU -> Conv 1x1 -> Sigmoid
#
# 2. Multi-scale contextual path:
#    Three 3x3 dilated convolutions with dilation rates
#    2, 4 and 8.
#
# Contextual feature fusion:
#    Concatenation -> Conv 1x1 -> BN -> ReLU
#
# Spatial modulation:
#    F_ctx' = F_ctx * (1 + T)
#
# Outer residual connection:
#    F_mscm = F_b + F_ctx'
# ============================================================

class MSCM(nn.Module):

    def __init__(self, channels):
        super().__init__()

        # ----------------------------------------------------
        # Spatial Modulation Branch
        # ----------------------------------------------------
        self.spatial_modulation_branch = nn.Sequential(

            nn.Conv2d(
                channels,
                channels // 4,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels // 4,
                1,
                kernel_size=1
            ),
            nn.Sigmoid()
        )

        # ----------------------------------------------------
        # Multi-scale Context Branch
        # ----------------------------------------------------
        self.context_d2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=2,
            dilation=2
        )

        self.context_d4 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=4,
            dilation=4
        )

        self.context_d8 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=8,
            dilation=8
        )

        # ----------------------------------------------------
        # Context Feature Fusion
        # ----------------------------------------------------
        self.context_fusion = nn.Sequential(

            nn.Conv2d(
                channels * 3,
                channels,
                kernel_size=1
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, F_b):

        # ----------------------------------------------------
        # Spatial Modulation
        # ----------------------------------------------------
        T = self.spatial_modulation_branch(F_b)

        # ----------------------------------------------------
        # Multi-scale Context Extraction
        # ----------------------------------------------------
        C2 = self.context_d2(F_b)
        C4 = self.context_d4(F_b)
        C8 = self.context_d8(F_b)

        # Concatenate multi-scale contextual features
        C_cat = torch.cat(
            [C2, C4, C8],
            dim=1
        )

        # Fuse contextual representations
        F_ctx = self.context_fusion(C_cat)

        # ----------------------------------------------------
        # Spatially Modulated Context
        # ----------------------------------------------------
        F_ctx_modulated = F_ctx * (1.0 + T)

        # ----------------------------------------------------
        # Outer Residual Connection
        # ----------------------------------------------------
        F_mscm = F_b + F_ctx_modulated

        return F_mscm


# ============================================================
# 3. GLOBAL RELATIONAL INTERACTION MODULE (GRIM)
# ============================================================
# Applied after MSCM in the bottleneck.
#
# Operations:
# 1. Spatial-to-token transformation
# 2. Layer Normalization
# 3. Four-head Multi-Head Self-Attention
# 4. Attention residual connection
# 5. Layer Normalization
# 6. Feed-Forward Network: C -> 4C -> C
# 7. FFN residual connection
# 8. Token-to-spatial reconstruction
#
# No explicit positional encoding is introduced.
# The same LayerNorm module is reused in both locations.
# ============================================================

class GRIM(nn.Module):

    def __init__(self, channels, num_heads=4):
        super().__init__()

        # Layer Normalization
        self.layer_norm = nn.LayerNorm(channels)

        # Multi-Head Self-Attention
        self.multihead_attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True
        )

        # Position-wise Feed-Forward Network
        self.feed_forward_network = nn.Sequential(

            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels)
        )

    def forward(self, F_mscm):

        B, C, H, W = F_mscm.shape

        # ----------------------------------------------------
        # Spatial-to-Token Transformation
        # [B, C, H, W] -> [B, H*W, C]
        # ----------------------------------------------------
        Z = F_mscm.flatten(2).transpose(1, 2)

        # ----------------------------------------------------
        # Layer Normalization
        # ----------------------------------------------------
        Z_hat = self.layer_norm(Z)

        # ----------------------------------------------------
        # Multi-Head Self-Attention
        # ----------------------------------------------------
        Z_att, _ = self.multihead_attention(
            Z_hat,
            Z_hat,
            Z_hat
        )

        # Attention residual connection
        Z_a = Z + Z_att

        # ----------------------------------------------------
        # Feed-Forward Network
        # ----------------------------------------------------
        Z_f = Z_a + self.feed_forward_network(
            self.layer_norm(Z_a)
        )

        # ----------------------------------------------------
        # Token-to-Spatial Reconstruction
        # [B, H*W, C] -> [B, C, H, W]
        # ----------------------------------------------------
        F_grim = Z_f.transpose(1, 2).reshape(
            B, C, H, W
        )

        return F_grim


# ============================================================
# 4. REGIONAL-LOCAL FEATURE REFINEMENT MODULE (RLFRM)
# ============================================================
# Applied after GRIM in the bottleneck.
#
# Three complementary branches:
#
# 1. Projection Branch:
#    Conv 3x3 -> BN -> ReLU
#
# 2. Multi-scale Region Branch:
#    Adaptive Average Pooling at 1x1, 2x2 and 4x4
#    -> Conv 1x1 -> ReLU
#    -> Bilinear Upsampling
#    -> Concatenation
#    -> Conv 1x1 -> BN -> ReLU
#
# 3. Local Refinement Branch:
#    Conv 3x3 -> BN -> ReLU
#    -> Conv 3x3 -> BN -> ReLU
#
# Spatial modulation gate:
#    Concatenation -> Conv 1x1 -> ReLU
#    -> Conv 1x1 -> Sigmoid
#
# Residual spatial modulation:
#    F' = F_grim * (1 + G)
#
# Feature fusion:
#    Conv 1x1 -> BN -> ReLU
# ============================================================

class RLFRM(nn.Module):

    def __init__(self, channels):
        super().__init__()

        reduced_channels = channels // 4

        # ----------------------------------------------------
        # Projection Branch
        # (Original transition projection operations)
        # ----------------------------------------------------
        self.projection_branch = nn.Sequential(

            nn.Conv2d(
                channels,
                reduced_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(reduced_channels),
            nn.ReLU(inplace=True)
        )

        # ----------------------------------------------------
        # Multi-scale Region Branch
        # ----------------------------------------------------
        self.region_1 = nn.Sequential(

            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(
                channels,
                reduced_channels,
                kernel_size=1
            ),
            nn.ReLU(inplace=True)
        )

        self.region_2 = nn.Sequential(

            nn.AdaptiveAvgPool2d(2),
            nn.Conv2d(
                channels,
                reduced_channels,
                kernel_size=1
            ),
            nn.ReLU(inplace=True)
        )

        self.region_4 = nn.Sequential(

            nn.AdaptiveAvgPool2d(4),
            nn.Conv2d(
                channels,
                reduced_channels,
                kernel_size=1
            ),
            nn.ReLU(inplace=True)
        )

        # Regional Feature Fusion
        self.region_fusion = nn.Sequential(

            nn.Conv2d(
                reduced_channels * 3,
                reduced_channels,
                kernel_size=1
            ),
            nn.BatchNorm2d(reduced_channels),
            nn.ReLU(inplace=True)
        )

        # ----------------------------------------------------
        # Local Refinement Branch
        # (Original boundary projection operations)
        # ----------------------------------------------------
        self.local_branch = nn.Sequential(

            nn.Conv2d(
                channels,
                reduced_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(reduced_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                reduced_channels,
                reduced_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(reduced_channels),
            nn.ReLU(inplace=True)
        )

        # ----------------------------------------------------
        # Spatial Modulation Gate
        # ----------------------------------------------------
        self.spatial_gate = nn.Sequential(

            nn.Conv2d(
                reduced_channels * 3,
                reduced_channels,
                kernel_size=1
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                reduced_channels,
                1,
                kernel_size=1
            ),
            nn.Sigmoid()
        )

        # ----------------------------------------------------
        # Feature Fusion
        # ----------------------------------------------------
        self.feature_fusion = nn.Sequential(

            nn.Conv2d(
                channels,
                channels,
                kernel_size=1
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, F_grim):

        B, C, H, W = F_grim.shape

        # ----------------------------------------------------
        # Projection Branch
        # ----------------------------------------------------
        F_p = self.projection_branch(F_grim)

        # ----------------------------------------------------
        # Multi-scale Region Branch
        # ----------------------------------------------------
        R1 = self.region_1(F_grim)
        R2 = self.region_2(F_grim)
        R4 = self.region_4(F_grim)

        # Upsample regional representations to H x W
        R1 = F.interpolate(
            R1,
            size=(H, W),
            mode="bilinear",
            align_corners=False
        )

        R2 = F.interpolate(
            R2,
            size=(H, W),
            mode="bilinear",
            align_corners=False
        )

        R4 = F.interpolate(
            R4,
            size=(H, W),
            mode="bilinear",
            align_corners=False
        )

        # Concatenate regional representations
        R_cat = torch.cat(
            [R1, R2, R4],
            dim=1
        )

        # Fuse regional features
        F_r = self.region_fusion(R_cat)

        # ----------------------------------------------------
        # Local Refinement Branch
        # ----------------------------------------------------
        F_l = self.local_branch(F_grim)

        # ----------------------------------------------------
        # Joint Feature Representation
        # ----------------------------------------------------
        F_joint = torch.cat(
            [F_p, F_r, F_l],
            dim=1
        )

        # ----------------------------------------------------
        # Spatial Modulation Gate
        # ----------------------------------------------------
        G = self.spatial_gate(F_joint)

        # ----------------------------------------------------
        # Residual Spatial Modulation
        # ----------------------------------------------------
        F_modulated = F_grim * (1.0 + G)

        # ----------------------------------------------------
        # Feature Fusion
        # ----------------------------------------------------
        F_RLFRM = self.feature_fusion(F_modulated)

        return F_RLFRM


# ============================================================
# 5. COMPLETE PROPOSED SHORELINE SEGMENTATION ARCHITECTURE
# ============================================================
#
# Encoder:
#   E1 -> SFHB -> Pool
#   E2 -> SFHB -> Pool
#   E3 -> SFHB -> Pool
#   E4 -> Pool
#
# Bottleneck:
#   Conv Block -> MSCM -> GRIM -> RLFRM
#
# Decoder:
#   D4 -> D3 -> D2 -> D1
#
# Output Heads:
#   1. Segmentation Head
#   2. Auxiliary SDF Head
#
# The SDF head provides auxiliary geometric supervision
# during training. It is not required for segmentation
# inference when only segmentation predictions are needed.
# ============================================================

class ProposedShorelineSegmentationNet(nn.Module):

    def __init__(
        self,
        in_channels=3,
        base_ch=32,
        out_channels=1
    ):
        super().__init__()

        b = base_ch

        # ====================================================
        # ENCODER
        # ====================================================

        # ----------------------------------------------------
        # Encoder Stage E1
        # ----------------------------------------------------
        self.encoder1 = conv_block(
            in_channels,
            b
        )

        self.sfhb1 = SFHB(b)

        self.pool1 = nn.MaxPool2d(2)

        # ----------------------------------------------------
        # Encoder Stage E2
        # ----------------------------------------------------
        self.encoder2 = conv_block(
            b,
            b * 2
        )

        self.sfhb2 = SFHB(b * 2)

        self.pool2 = nn.MaxPool2d(2)

        # ----------------------------------------------------
        # Encoder Stage E3
        # ----------------------------------------------------
        self.encoder3 = conv_block(
            b * 2,
            b * 4
        )

        self.sfhb3 = SFHB(b * 4)

        self.pool3 = nn.MaxPool2d(2)

        # ----------------------------------------------------
        # Encoder Stage E4
        # ----------------------------------------------------
        self.encoder4 = conv_block(
            b * 4,
            b * 8
        )

        self.pool4 = nn.MaxPool2d(2)

        # ====================================================
        # BOTTLENECK
        # ====================================================
        self.bottleneck = conv_block(
            b * 8,
            b * 16
        )

        # Sequential bottleneck refinement
        self.mscm = MSCM(b * 16)

        self.grim = GRIM(
            channels=b * 16,
            num_heads=4
        )

        self.rlfrm = RLFRM(b * 16)

        # ====================================================
        # DECODER
        # ====================================================

        # ----------------------------------------------------
        # Decoder Stage D4
        # ----------------------------------------------------
        self.up4 = nn.ConvTranspose2d(
            b * 16,
            b * 8,
            kernel_size=2,
            stride=2
        )

        self.decoder4 = conv_block(
            b * 16,
            b * 8
        )

        # ----------------------------------------------------
        # Decoder Stage D3
        # ----------------------------------------------------
        self.up3 = nn.ConvTranspose2d(
            b * 8,
            b * 4,
            kernel_size=2,
            stride=2
        )

        self.decoder3 = conv_block(
            b * 8,
            b * 4
        )

        # ----------------------------------------------------
        # Decoder Stage D2
        # ----------------------------------------------------
        self.up2 = nn.ConvTranspose2d(
            b * 4,
            b * 2,
            kernel_size=2,
            stride=2
        )

        self.decoder2 = conv_block(
            b * 4,
            b * 2
        )

        # ----------------------------------------------------
        # Decoder Stage D1
        # ----------------------------------------------------
        self.up1 = nn.ConvTranspose2d(
            b * 2,
            b,
            kernel_size=2,
            stride=2
        )

        self.decoder1 = conv_block(
            b * 2,
            b
        )

        # ====================================================
        # OUTPUT HEADS
        # ====================================================

        # Binary Land-Water Segmentation Head
        self.segmentation_head = nn.Conv2d(
            b,
            out_channels,
            kernel_size=1
        )

        # Auxiliary Signed Distance Field Head
        self.sdf_head = nn.Conv2d(
            b,
            1,
            kernel_size=1
        )

    def forward(self, x):

        # ====================================================
        # ENCODER
        # ====================================================

        # E1 -> SFHB -> Downsampling
        E1 = self.encoder1(x)
        E1 = self.sfhb1(E1)
        P1 = self.pool1(E1)

        # E2 -> SFHB -> Downsampling
        E2 = self.encoder2(P1)
        E2 = self.sfhb2(E2)
        P2 = self.pool2(E2)

        # E3 -> SFHB -> Downsampling
        E3 = self.encoder3(P2)
        E3 = self.sfhb3(E3)
        P3 = self.pool3(E3)

        # E4 -> Downsampling
        E4 = self.encoder4(P3)
        P4 = self.pool4(E4)

        # ====================================================
        # BOTTLENECK FEATURE REFINEMENT
        # ====================================================

        F_b = self.bottleneck(P4)

        # Multi-Scale Contextual Modulation
        F_mscm = self.mscm(F_b)

        # Global Relational Interaction
        F_grim = self.grim(F_mscm)

        # Regional-Local Feature Refinement
        F_rlfrm = self.rlfrm(F_grim)

        # ====================================================
        # DECODER
        # ====================================================

        # Decoder D4 with E4 skip connection
        U4 = self.up4(F_rlfrm)

        D4 = self.decoder4(
            torch.cat([U4, E4], dim=1)
        )

        # Decoder D3 with E3 skip connection
        U3 = self.up3(D4)

        D3 = self.decoder3(
            torch.cat([U3, E3], dim=1)
        )

        # Decoder D2 with E2 skip connection
        U2 = self.up2(D3)

        D2 = self.decoder2(
            torch.cat([U2, E2], dim=1)
        )

        # Decoder D1 with E1 skip connection
        U1 = self.up1(D2)

        D1 = self.decoder1(
            torch.cat([U1, E1], dim=1)
        )

        # ====================================================
        # OUTPUT HEADS
        # ====================================================

        # Binary land-water segmentation logits
        segmentation_logits = self.segmentation_head(D1)

        # Auxiliary signed distance field prediction
        sdf_prediction = self.sdf_head(D1)

        return segmentation_logits, sdf_prediction
