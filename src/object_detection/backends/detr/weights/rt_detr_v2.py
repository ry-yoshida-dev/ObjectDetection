"""
RT-DETRv2 checkpoints converted to ``transformers`` by ``PekingU``, trained on COCO.

Backbone: "As with RT-DETR, we use ResNet pretrained on ImageNet as the backbone" (RT-DETRv2 paper).
``rtdetrv2_pytorch/src/nn/backbone/presnet.py`` of the RT-DETR repository loads the PaddleClas ImageNet-1K models
``ResNet18_vd`` and ``ResNet34_vd``, and ``ResNet50_vd_ssld_v2`` and ``ResNet101_vd_ssld``. PaddleClas documents the
``_ssld`` models as SSLD-distilled (``docs/zh_CN/models/ImageNet1k/ResNet.md``), and SSLD distills on the ImageNet-1K
training set plus 4M images mined from ImageNet-22K (SSLD paper, arXiv:2103.05959, Sec. 3.3.4 and Table 2), so the R50
and R101 checkpoints also declare ImageNet-21K.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata). Pinned to the commits read
in December 2026, with the files ``from_pretrained`` reads; the digest of ``model.safetensors`` is the Hub's LFS object
id, those of ``config.json`` and ``preprocessor_config.json`` the sha256 of the downloaded files.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

_WEIGHTS_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="PekingU",
    origin=WorkOrigin(
        authors="Wenyu Lv et al., Baidu",
        project_url="https://github.com/lyuwenyu/RT-DETR",
        paper_url="https://arxiv.org/abs/2407.17140",
    ),
    weights_license=License.APACHE_2_0,
)

RT_DETR_V2_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "rtdetr_v2_r18vd",
        "5650961749fa93567c0d46fc7f43ea4f9e914107",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="d18309d0d7ea57048138885c4c6ecfcb1e24506fc6153b94ad484f8ab62c7115",
                size_bytes=80904640,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="ed051ec77cb41c5d9d5e3af21a979b1e890599dfd68434d7636ff82ded4c1527",
                size_bytes=5437,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="cd38cd59999e7a95d68e487fbe5132df3d4e5c32a0836add57e6126ba0c4eaf1",
                size_bytes=444,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rtdetr_v2_r34vd",
        "5d60d8fb5eb2a3ee5575bf200ecbce4e2cfa420c",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="d67528a6c4bbaece03d65feefbba94052894aa6520aa1f65c083cd0f7b92d612",
                size_bytes=125979400,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="9315791fc96f2e1014d98c44485c1aeaea282f6093f29dc2fb249af3fd57ef75",
                size_bytes=5379,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="cd38cd59999e7a95d68e487fbe5132df3d4e5c32a0836add57e6126ba0c4eaf1",
                size_bytes=444,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rtdetr_v2_r50vd",
        "282494075698cab9faa1096ae26856890030c817",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="3331d977dbc0c7a6cdae9ec0b0b6ad156eb6720d65b7cf0fa710dcc541d88d71",
                size_bytes=172176856,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="d754c04c9a4c6d015d8393fa2dae4c63f4a9f0ba173c3d1a66e55cff59d8f060",
                size_bytes=5283,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="cd38cd59999e7a95d68e487fbe5132df3d4e5c32a0836add57e6126ba0c4eaf1",
                size_bytes=444,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rtdetr_v2_r101vd",
        "2c5dbbd2d4d8c8814827a3b42737ba1afce3cf2a",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="fa2d79aa50064eb2d41abdc1acaa5ca20fc9d95347851c93ab6aad30a8974ee0",
                size_bytes=307332000,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="6d2fe3e6b5160a044d68a12435a4deac3ef7b0bebaca65a5beb1da10ddae377f",
                size_bytes=5342,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="cd38cd59999e7a95d68e487fbe5132df3d4e5c32a0836add57e6126ba0c4eaf1",
                size_bytes=444,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
)
"""Every checkpoint of the family, pinned with its configuration and processor files."""
