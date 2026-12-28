"""
RF-DETR checkpoints published by Roboflow. The RF-DETR paper pre-trains its models on Objects365 for 60 epochs before
fine-tuning on COCO; the README releases the Nano to Large detection models under Apache-2.0 (only the ``rfdetr[plus]``
sizes, not listed here, use PML 1.0).

Backbone: DINOv2 (RF-DETR paper), loaded from ``facebook/dinov2-with-registers-*`` by
``src/rfdetr/models/backbone/dinov2.py`` of the RF-DETR repository and trained on LVD-142M (DINOv2 ``MODEL_CARD.md``),
which holds all of ImageNet-22K as is (DINOv2 paper, arXiv:2304.07193, Table 15), so ImageNet-21K is declared;
ImageNet-1K serves there only as a retrieval query.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata). Pinned to the commits read
in December 2026, with the files ``from_pretrained`` reads; the digest of ``model.safetensors`` is the Hub's LFS object
id, those of ``config.json`` and ``preprocessor_config.json`` the sha256 of the downloaded files.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

_WEIGHTS_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="Roboflow",
    origin=WorkOrigin(
        authors="Isaac Robinson et al., Roboflow",
        project_url="https://github.com/roboflow/rf-detr",
        paper_url="https://arxiv.org/abs/2511.09554",
    ),
    weights_license=License.APACHE_2_0,
)

RF_DETR_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "rf-detr-nano",
        "9f201577d9415f0378084748d27e68586e6b3600",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="497b1dbcc8f9d115b806fb82d140d7e22e5b5c3fba45abefef39dd4f99c1f737",
                size_bytes=121926336,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="bee6f42c3ab26f9c11064a72080d87c6298d7b7fa0b49c0403ddb4db22020071",
                size_bytes=5771,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="d7a4562ce4ebbbba4904e82edcb415f3f7637c0b9e98752d2cbc6a06bdf25740",
                size_bytes=442,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rf-detr-small",
        "3bdc465063270f99769da5a1b4c00c68bd2d439d",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="2bfab2fa5f5fcc4870e756c8dc8d2d5acca3a68ffcc0f7e84972661873eb5a1d",
                size_bytes=128504496,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="cbc9ccde8860c7587c0672cd4df1e9ae2ee93112fef853283435e95dd7e0a595",
                size_bytes=5771,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="dba1fb5bb4d70d94b3495b7bcb1f881bc61d42c73433fcec13be34c523550a0b",
                size_bytes=442,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rf-detr-base",
        "7b95b089788e6c7db56d5ea9b0a07ca08ea6ac0a",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="02ad73fd09f0c241db299eaa9ebb50c166516f18e8f2cb9730f09039172fde2d",
                size_bytes=128757944,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="f8ea7352ab0f6d109fe013c114342e43e70e8f6f83f6a018d5e53583f824ce34",
                size_bytes=5761,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="1aca389e6a33db8d6269f4f641a3adaa755ce77ca11a00941ebeda0fb127bc2b",
                size_bytes=442,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rf-detr-base-2",
        "d590d33f54a30338b6d664bdac0c0575ad1d75a8",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="d84a769cbbe85f8be86702fb6c27ef26d679606dac384736d879e6cbf968bea4",
                size_bytes=128757944,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="f8ea7352ab0f6d109fe013c114342e43e70e8f6f83f6a018d5e53583f824ce34",
                size_bytes=5761,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="1aca389e6a33db8d6269f4f641a3adaa755ce77ca11a00941ebeda0fb127bc2b",
                size_bytes=442,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rf-detr-medium",
        "1b5b672408f86dd38e05dd3cf3f2e0834e545a59",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="e52098adc46969794fbdd16e0548a62b81ba0c0f4b14392676edba50be9a69f6",
                size_bytes=134812328,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="03b30b6ec4305333d81faf3884946818de6d390ed4b71781ae06b92b127010ac",
                size_bytes=5771,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="4e55a721a4ca13007d7ee4bbe914958060519f64da7c6e21b8e75732d46b8fb6",
                size_bytes=442,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rf-detr-large",
        "f62f7dd5252b61097cbace33886045816dadbde9",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="1ec604598aea748627eb5755a9989f3c80839fc7fb977a91bfba107ee76fcd7d",
                size_bytes=135795376,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="6630951d97cc8dd2f32da43df7c79af153b032f6df196bbe9bf9e47bd7be0c0c",
                size_bytes=5771,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7bd6854cb9798f22bb0e1ec3c4e7ae4da9192623c4aee7c3a3991d5fbd9f28f7",
                size_bytes=442,
            ),
        ),
        (DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
)
"""Every checkpoint of the family, pinned with its configuration and processor files."""
