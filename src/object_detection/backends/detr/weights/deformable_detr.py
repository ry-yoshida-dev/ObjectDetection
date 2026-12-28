"""
Deformable DETR checkpoints published by SenseTime, trained on COCO.

Backbone: "ImageNet pre-trained ResNet-50 is utilized as the backbone" (Deformable DETR paper, implementation details),
built with torchvision's pre-trained ResNet in ``models/backbone.py`` of the Deformable-DETR repository; torchvision's
pre-trained ResNet weights are trained on ImageNet-1K.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata). Pinned to the commits read
in December 2026, with the files ``from_pretrained`` reads; the digest of ``model.safetensors`` is the Hub's LFS object
id, those of ``config.json`` and ``preprocessor_config.json`` the sha256 of the downloaded files.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

_WEIGHTS_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="SenseTime",
    origin=WorkOrigin(
        authors="Xizhou Zhu et al., SenseTime",
        project_url="https://github.com/fundamentalvision/Deformable-DETR",
        paper_url="https://arxiv.org/abs/2010.04159",
    ),
    weights_license=License.APACHE_2_0,
)

DEFORMABLE_DETR_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "deformable-detr",
        "83ecd26945199939cb82806f988debdb71e6f43e",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="caf1e3e61283c6ce35cd2d9adaa7033cf40997d4dfe434003bcdb9085cc8cf9b",
                size_bytes=160769532,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="915be1253aeab2b914388de602b7388d7f2848cd239a334940291846d42deb5c",
                size_bytes=4540,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="5565448d4fa04e7ffe8268488818f9cc399c6b2194cfd512e1f2a8f28afaefea",
                size_bytes=305,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "deformable-detr-with-box-refine",
        "2e9e461623a8fdc296e19666c46c8a4389a3a6fe",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="4113700fe8aade398808424b7c5c1304cfbf886adc6450a6ca5d50a702be3373",
                size_bytes=163893808,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="66300703df9a269c4e513b9b6b9297518687e97fd97b8230a2a8378d3032b23a",
                size_bytes=4539,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="5565448d4fa04e7ffe8268488818f9cc399c6b2194cfd512e1f2a8f28afaefea",
                size_bytes=305,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "deformable-detr-with-box-refine-two-stage",
        "e74bff70d69f3e825f6cefaf179bfba707f92054",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="411bb4238a834d40fff651b1b5b7d6dd80c2dd28be1747eec7b6918674e85de6",
                size_bytes=165222724,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="2158c02fff46fd38182f2e50177679bdde11f3e39fef4948e05f669446e7144e",
                size_bytes=4538,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="5565448d4fa04e7ffe8268488818f9cc399c6b2194cfd512e1f2a8f28afaefea",
                size_bytes=305,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "deformable-detr-single-scale",
        "e880a4ca7bbe47b33d37ed90e2948efbbdad0d44",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="82eeb57bbcdd02408afc53d5f5c874e3a7f27b5034194ae2c4475d06fceaa59b",
                size_bytes=136756012,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="eab122e9b3323e330e84f95a4b5130d02a7f761c4a9094f0369f4e9dac95ec13",
                size_bytes=4540,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="5565448d4fa04e7ffe8268488818f9cc399c6b2194cfd512e1f2a8f28afaefea",
                size_bytes=305,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.COCO),
    ),
)
"""Every checkpoint of the family, pinned with its configuration and processor files."""
