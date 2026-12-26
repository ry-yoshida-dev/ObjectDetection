from collections.abc import Mapping
from pathlib import Path

import torch
from transformers import (
    ConditionalDetrConfig,
    ConditionalDetrForObjectDetection,
    ConditionalDetrImageProcessor,
    DabDetrConfig,
    DabDetrForObjectDetection,
    DeformableDetrConfig,
    DeformableDetrForObjectDetection,
    DeformableDetrImageProcessor,
    DetrConfig,
    DetrForObjectDetection,
    DetrImageProcessor,
    DFineConfig,
    DFineForObjectDetection,
    HGNetV2Config,
    LwDetrConfig,
    LwDetrForObjectDetection,
    LwDetrViTConfig,
    PreTrainedModel,
    ResNetConfig,
    RfDetrConfig,
    RfDetrDinov2Config,
    RfDetrForObjectDetection,
    RfDetrImageProcessor,
    RTDetrConfig,
    RTDetrForObjectDetection,
    RTDetrImageProcessor,
    RTDetrResNetConfig,
    RTDetrV2Config,
    RTDetrV2ForObjectDetection,
    YolosConfig,
    YolosForObjectDetection,
    YolosImageProcessor,
)

from object_detection import DetectorBackend

FIXED_SIZE: dict[str, int] = {"height": 64, "width": 64}
VARIABLE_SIZE: dict[str, int] = {"shortest_edge": 48, "longest_edge": 96}
# The extra feature level of Deformable DETR halves the last one again, and its group norm needs more than one value.
MULTI_SCALE_SIZE: dict[str, int] = {"shortest_edge": 128, "longest_edge": 192}
QUERY_COUNT: int = 12
WIDTH: int = 16
HEADS: int = 2
STAGES: list[str] = ["stage2", "stage3", "stage4"]


# Backbone outputs are set through the property, which keeps out_features and out_indices aligned.
def resnet(out_features: list[str]) -> ResNetConfig:
    config: ResNetConfig = ResNetConfig(embedding_size=8, hidden_sizes=[8, 8, 16, 16], depths=[1, 1, 1, 1])
    config.out_features = out_features
    return config


def rt_detr_resnet() -> RTDetrResNetConfig:
    config: RTDetrResNetConfig = RTDetrResNetConfig(embedding_size=8, hidden_sizes=[8, 8, 16, 16], depths=[1, 1, 1, 1])
    config.out_features = STAGES
    return config


def hgnet() -> HGNetV2Config:
    config: HGNetV2Config = HGNetV2Config(
        stem_channels=[3, 8, 8],
        stage_in_channels=[8, 8, 16, 16],
        stage_mid_channels=[8, 8, 16, 16],
        stage_out_channels=[8, 16, 16, 16],
        stage_num_blocks=[1, 1, 1, 1],
        stage_downsample=[False, True, True, True],
        stage_light_block=[False, False, True, True],
        stage_kernel_size=[3, 3, 5, 5],
        stage_numb_of_layers=[1, 1, 1, 1],
        hidden_sizes=[8, 16, 16, 16],
        embedding_size=8,
        depths=[1, 1, 1, 1],
    )
    config.out_features = STAGES
    return config


def d_fine(id2label: dict[int, str]) -> PreTrainedModel:
    return DFineForObjectDetection(
        DFineConfig(
            backbone_config=hgnet(),
            encoder_in_channels=[16, 16, 16],
            encoder_hidden_dim=WIDTH,
            encoder_ffn_dim=WIDTH,
            encoder_layers=1,
            encoder_attention_heads=HEADS,
            d_model=WIDTH,
            decoder_in_channels=[WIDTH, WIDTH, WIDTH],
            decoder_ffn_dim=WIDTH,
            decoder_attention_heads=HEADS,
            decoder_layers=2,
            num_queries=QUERY_COUNT,
            num_denoising=0,
            hidden_expansion=0.5,
            depth_mult=0.34,
            lqe_hidden_dim=8,
            id2label=id2label,
        )
    )


def rt_detr(id2label: dict[int, str]) -> PreTrainedModel:
    return RTDetrForObjectDetection(
        RTDetrConfig(
            backbone_config=rt_detr_resnet(),
            encoder_in_channels=[8, 16, 16],
            encoder_hidden_dim=WIDTH,
            encoder_ffn_dim=WIDTH,
            encoder_layers=1,
            encoder_attention_heads=HEADS,
            d_model=WIDTH,
            decoder_in_channels=[WIDTH, WIDTH, WIDTH],
            decoder_ffn_dim=WIDTH,
            decoder_attention_heads=HEADS,
            decoder_layers=1,
            num_queries=QUERY_COUNT,
            num_denoising=0,
            id2label=id2label,
        )
    )


def rt_detr_v2(id2label: dict[int, str]) -> PreTrainedModel:
    return RTDetrV2ForObjectDetection(
        RTDetrV2Config(
            backbone_config=rt_detr_resnet(),
            encoder_in_channels=[8, 16, 16],
            encoder_hidden_dim=WIDTH,
            encoder_ffn_dim=WIDTH,
            encoder_layers=1,
            encoder_attention_heads=HEADS,
            d_model=WIDTH,
            decoder_in_channels=[WIDTH, WIDTH, WIDTH],
            decoder_ffn_dim=WIDTH,
            decoder_attention_heads=HEADS,
            decoder_layers=2,
            num_queries=QUERY_COUNT,
            num_denoising=0,
            id2label=id2label,
        )
    )


def rf_detr(id2label: dict[int, str]) -> PreTrainedModel:
    backbone: RfDetrDinov2Config = RfDetrDinov2Config(
        hidden_size=WIDTH, num_hidden_layers=2, num_attention_heads=HEADS, image_size=64, patch_size=8, num_windows=2
    )
    backbone.out_indices = [1, 2]
    return RfDetrForObjectDetection(
        RfDetrConfig(
            backbone_config=backbone,
            num_feature_levels=1,
            d_model=WIDTH,
            decoder_layers=1,
            decoder_ffn_dim=WIDTH,
            decoder_self_attention_heads=HEADS,
            decoder_cross_attention_heads=HEADS,
            decoder_n_points=2,
            num_queries=QUERY_COUNT,
            group_detr=2,
            id2label=id2label,
        )
    )


def lw_detr(id2label: dict[int, str]) -> PreTrainedModel:
    backbone: LwDetrViTConfig = LwDetrViTConfig(
        hidden_size=WIDTH,
        num_hidden_layers=2,
        num_attention_heads=HEADS,
        image_size=64,
        pretrain_image_size=64,
        patch_size=8,
        window_block_indices=[0],
        num_windows=4,
    )
    backbone.out_indices = [1, 2]
    return LwDetrForObjectDetection(
        LwDetrConfig(
            backbone_config=backbone,
            projector_scale_factors=[1.0],
            d_model=WIDTH,
            decoder_layers=1,
            decoder_ffn_dim=WIDTH,
            decoder_self_attention_heads=HEADS,
            decoder_cross_attention_heads=HEADS,
            decoder_n_points=2,
            num_queries=QUERY_COUNT,
            group_detr=2,
            id2label=id2label,
        )
    )


def detr(id2label: dict[int, str]) -> PreTrainedModel:
    return DetrForObjectDetection(
        DetrConfig(
            backbone_config=resnet(["stage4"]),
            d_model=WIDTH,
            encoder_layers=1,
            decoder_layers=1,
            encoder_ffn_dim=WIDTH,
            decoder_ffn_dim=WIDTH,
            encoder_attention_heads=HEADS,
            decoder_attention_heads=HEADS,
            num_queries=QUERY_COUNT,
            id2label=id2label,
        )
    )


def conditional_detr(id2label: dict[int, str]) -> PreTrainedModel:
    return ConditionalDetrForObjectDetection(
        ConditionalDetrConfig(
            backbone_config=resnet(["stage4"]),
            d_model=WIDTH,
            encoder_layers=1,
            decoder_layers=1,
            encoder_ffn_dim=WIDTH,
            decoder_ffn_dim=WIDTH,
            encoder_attention_heads=HEADS,
            decoder_attention_heads=HEADS,
            num_queries=QUERY_COUNT,
            id2label=id2label,
        )
    )


def dab_detr(id2label: dict[int, str]) -> PreTrainedModel:
    return DabDetrForObjectDetection(
        DabDetrConfig(
            backbone_config=resnet(["stage4"]),
            hidden_size=WIDTH,
            encoder_layers=1,
            decoder_layers=1,
            encoder_ffn_dim=WIDTH,
            decoder_ffn_dim=WIDTH,
            encoder_attention_heads=HEADS,
            decoder_attention_heads=HEADS,
            num_queries=QUERY_COUNT,
            id2label=id2label,
        )
    )


def deformable_detr(id2label: dict[int, str]) -> PreTrainedModel:
    return DeformableDetrForObjectDetection(
        DeformableDetrConfig(
            backbone_config=resnet(STAGES),
            d_model=32,
            encoder_layers=1,
            decoder_layers=2,
            encoder_ffn_dim=WIDTH,
            decoder_ffn_dim=WIDTH,
            encoder_attention_heads=HEADS,
            decoder_attention_heads=HEADS,
            num_queries=QUERY_COUNT,
            num_feature_levels=4,
            encoder_n_points=2,
            decoder_n_points=2,
            id2label=id2label,
        )
    )


def yolos(id2label: dict[int, str]) -> PreTrainedModel:
    return YolosForObjectDetection(
        YolosConfig(
            hidden_size=WIDTH,
            num_hidden_layers=1,
            num_attention_heads=HEADS,
            intermediate_size=WIDTH,
            image_size=[64, 64],
            patch_size=16,
            num_detection_tokens=QUERY_COUNT,
            id2label=id2label,
        )
    )


def build_model(backend: DetectorBackend, id2label: Mapping[int, str]) -> PreTrainedModel:
    """
    Build a tiny randomly initialized model of a backend with the given labels.
    """
    labels: dict[int, str] = dict(id2label)
    match backend:
        case DetectorBackend.D_FINE:
            return d_fine(labels)
        case DetectorBackend.RT_DETR:
            return rt_detr(labels)
        case DetectorBackend.RT_DETR_V2:
            return rt_detr_v2(labels)
        case DetectorBackend.RF_DETR:
            return rf_detr(labels)
        case DetectorBackend.LW_DETR:
            return lw_detr(labels)
        case DetectorBackend.DETR:
            return detr(labels)
        case DetectorBackend.CONDITIONAL_DETR:
            return conditional_detr(labels)
        case DetectorBackend.DAB_DETR:
            return dab_detr(labels)
        case DetectorBackend.DEFORMABLE_DETR:
            return deformable_detr(labels)
        case DetectorBackend.YOLOS:
            return yolos(labels)


def save_processor(backend: DetectorBackend, directory: Path) -> None:
    """
    Save the image processor family of a backend's real checkpoints, at a tiny size.
    """
    match backend:
        case DetectorBackend.D_FINE | DetectorBackend.RT_DETR | DetectorBackend.RT_DETR_V2:
            RTDetrImageProcessor(size=FIXED_SIZE).save_pretrained(directory)
        case DetectorBackend.RF_DETR:
            RfDetrImageProcessor(size=FIXED_SIZE).save_pretrained(directory)
        case DetectorBackend.LW_DETR:
            DeformableDetrImageProcessor(size=FIXED_SIZE).save_pretrained(directory)
        case DetectorBackend.DETR:
            DetrImageProcessor(size=VARIABLE_SIZE).save_pretrained(directory)
        case DetectorBackend.CONDITIONAL_DETR | DetectorBackend.DAB_DETR:
            ConditionalDetrImageProcessor(size=VARIABLE_SIZE).save_pretrained(directory)
        case DetectorBackend.DEFORMABLE_DETR:
            DeformableDetrImageProcessor(size=MULTI_SCALE_SIZE).save_pretrained(directory)
        case DetectorBackend.YOLOS:
            YolosImageProcessor(size=VARIABLE_SIZE).save_pretrained(directory)


def save_checkpoint(backend: DetectorBackend, id2label: Mapping[int, str], directory: Path) -> Path:
    """
    Save a tiny random checkpoint of a backend, with its processor, in safetensors.
    """
    torch.manual_seed(0)
    build_model(backend, id2label).save_pretrained(directory)
    save_processor(backend, directory)
    return directory
