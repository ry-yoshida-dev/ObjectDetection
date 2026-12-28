"""
DETR checkpoints published by Facebook AI Research, trained on COCO.

Backbone: "the backbone is with ImageNet-pretrained ResNet model from torchvision" (DETR paper, experiments);
torchvision's pre-trained ResNet weights are trained on ImageNet-1K.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata). Pinned to the commits read
in December 2026, with the files ``from_pretrained`` reads; the digest of ``model.safetensors`` is the Hub's LFS object
id, those of ``config.json`` and ``preprocessor_config.json`` the sha256 of the downloaded files.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

_WEIGHTS_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="facebook",
    origin=WorkOrigin(
        authors="Nicolas Carion et al., Facebook AI Research",
        project_url="https://github.com/facebookresearch/detr",
        paper_url="https://arxiv.org/abs/2005.12872",
    ),
    weights_license=License.APACHE_2_0,
)

ORIGINAL_DETR_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "detr-resnet-50",
        "1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="830f5e2eeaada8c8c8281779dcc8ab12833972eb8514ed0a35be6c1d4420ad81",
                size_bytes=166587896,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="e7bcf3992363f27717a863f14b193140ad2e41d4338ee012730e58a92cae17e6",
                size_bytes=4592,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="0673fea2a6d3cf92cdbab3c7426c0ecdf8a4729a2a4d5199033dcd66a2b8759b",
                size_bytes=290,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "detr-resnet-101",
        "7d14702e444d98d0b1764824567fc2b45e1eb218",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="86cec5ddf787238c249f1eee18c67d403ae04bf74b062766adfcc075ae467809",
                size_bytes=242797616,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="8cd7afcea0ad7d03e554174aa2aab0b7e0e7ad99a328ceaa04a5865032975ab5",
                size_bytes=4382,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="d30b9e61ba68cf7ac5b2b11285f8ae3952c9823b3b978852cc43f5253db53b19",
                size_bytes=255,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.COCO),
    ),
)
"""Every checkpoint of the family, pinned with its configuration and processor files."""
