"""
Conditional DETR checkpoint published by Microsoft, trained on COCO.

Backbone: "The backbone is the ImageNet-pretrained model from TORCHVISION" (Conditional DETR paper, training details);
torchvision's pre-trained ResNet weights are trained on ImageNet-1K.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata). Pinned to the commits read
in December 2026, with the files ``from_pretrained`` reads; the digest of ``model.safetensors`` is the Hub's LFS object
id, those of ``config.json`` and ``preprocessor_config.json`` the sha256 of the downloaded files.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

_WEIGHTS_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="microsoft",
    origin=WorkOrigin(
        authors="Depu Meng et al., Microsoft Research Asia",
        project_url="https://github.com/Atten4Vis/ConditionalDETR",
        paper_url="https://arxiv.org/abs/2108.06152",
    ),
    weights_license=License.APACHE_2_0,
)

CONDITIONAL_DETR_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "conditional-detr-resnet-50",
        "8f8795fb7c319c7862d4f4cd699e76bb09cf2593",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="e8553b4fa875b7d67d15609e140f969563742b4ee17b75d9095612a8f00d3ed8",
                size_bytes=174168748,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="fcfbd78ef41c09c7c03deec222f54f5cbb0f48df1b8ab63c7a8a7c6b07fc921d",
                size_bytes=4430,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="02fc8fed4724f0c24e7a402805c741c68de93e6693df9a392fa31357330eb9a6",
                size_bytes=301,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.COCO),
    ),
)
"""Every checkpoint of the family, pinned with its configuration and processor files."""
