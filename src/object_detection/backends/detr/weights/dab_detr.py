"""
DAB-DETR checkpoint published by IDEA Research, trained on COCO.

Backbone: "We use ImageNet-pretrained ResNet as our backbones" (DAB-DETR paper), built with torchvision's pre-trained
ResNet in ``models/DAB_DETR/backbone.py`` of the DAB-DETR repository; torchvision's pre-trained ResNet weights are
trained on ImageNet-1K.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata). Pinned to the commits read
in December 2026, with the files ``from_pretrained`` reads; the digest of ``model.safetensors`` is the Hub's LFS object
id, those of ``config.json`` and ``preprocessor_config.json`` the sha256 of the downloaded files.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

_WEIGHTS_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="IDEA-Research",
    origin=WorkOrigin(
        authors="Shilong Liu et al., IDEA Research",
        project_url="https://github.com/IDEA-Research/DAB-DETR",
        paper_url="https://arxiv.org/abs/2201.12329",
    ),
    weights_license=License.APACHE_2_0,
)

DAB_DETR_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "dab-detr-resnet-50",
        "d8e2856ee1f7a28088f0b8069ceebf2a44cb5042",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="39bac44c35ef4e7cc58c82824cab027f7d71b871d6afc2d0383091cceff4aef4",
                size_bytes=175188956,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="49e8993bb127a49d69c2f907d575f1506f07c1d91e6027033977e63ad4f87afd",
                size_bytes=4644,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="059bc1e883d3d7d5ff2ac5d0b55b064c35dd5d3e6505bca7020996f187acbdc5",
                size_bytes=466,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.COCO),
    ),
)
"""Every checkpoint of the family, pinned with its configuration and processor files."""
