"""
YOLOS checkpoints published by HUST Vision Lab, trained on COCO.

Backbone: DeiT-Ti and DeiT-S; "We pre-train all YOLOS / ViT models on ImageNet-1k", "the sole pre-training dataset"
(YOLOS paper, Sec. 3.1 and contributions; the README links the DeiT weights).

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata). Pinned to the commits read
in December 2026, with the files ``from_pretrained`` reads; the digest of ``model.safetensors`` is the Hub's LFS object
id, those of ``config.json`` and ``preprocessor_config.json`` the sha256 of the downloaded files.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

_WEIGHTS_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="hustvl",
    origin=WorkOrigin(
        authors="Yuxin Fang et al., Huazhong University of Science and Technology",
        project_url="https://github.com/hustvl/YOLOS",
        paper_url="https://arxiv.org/abs/2106.00666",
    ),
    weights_license=License.APACHE_2_0,
)

YOLOS_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "yolos-tiny",
        "95a90f3c189fbfca3bcfc6d7315b9e84d95dc2de",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="5a6a017a20cb522dd347271fa5bd670467e456176aaccd940090e50985ac6e74",
                size_bytes=25978888,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="a171607bf33c3c85c2cda36e63f681e8b7fd101396b3f0f7a4aa40214020b86e",
                size_bytes=4133,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="4309cf0226631c9cd34e6981af842c74f4c9214932741d7fc84b68715c36cf66",
                size_bytes=291,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "yolos-small",
        "3d8f7130d3ce4907cb206fe1c8485dc8fe8703de",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="27823dd210017c83fb2abb5528b7344d8b73572b5764d20f9cda2c153727232c",
                size_bytes=122763274,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="340c26d18da821b80b7e3a558697f0d39328f99f9f4eabe246ea9851e7f50de5",
                size_bytes=4132,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="27645e9dec37d884357ee5bf9eab8b5464c71cbb6660a56497e91caca681fdd4",
                size_bytes=292,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.COCO),
    ),
)
"""Every checkpoint of the family, pinned with its configuration and processor files."""
