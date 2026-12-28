"""
RT-DETR checkpoints converted to ``transformers`` by ``PekingU``: COCO, and Objects365 pre-training followed by COCO for
``*_coco_o365``.

Backbone: "As with RT-DETR, we use ResNet pretrained on ImageNet as the backbone" (RT-DETRv2 paper).
``rtdetr_pytorch/src/nn/backbone/presnet.py`` of the RT-DETR repository loads the PaddleClas ImageNet-1K models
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
        authors="Yian Zhao et al., Baidu",
        project_url="https://github.com/lyuwenyu/RT-DETR",
        paper_url="https://arxiv.org/abs/2304.08069",
    ),
    weights_license=License.APACHE_2_0,
)

RT_DETR_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "rtdetr_r18vd",
        "ac77a11ff0170a41b771c03264987f8ce2b0d753",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="fe87a5a30f5daf298d10794c7682a63b6107986f97d6a770ba948d89e4340093",
                size_bytes=80904152,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="8493be71f51a1c0a741f8f71ec151039227579379de7bcba047c0470d9320c3c",
                size_bytes=5267,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="ffb4b9461a1dad746be8f0f9c8330ed7743a1ba5fba4f75c232cd281b3d4c64a",
                size_bytes=841,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rtdetr_r34vd",
        "826c5207a5d14863c6dbfe2722a8f7971ac615f5",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="a56f8da8a466f7080bd82dbe43f31a7ed913785facd346179c54a2747eda0a94",
                size_bytes=125978744,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="1fc29669099fe1ac946337db5f042929f8be001f07b56805510486f40885fffe",
                size_bytes=5209,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="ffb4b9461a1dad746be8f0f9c8330ed7743a1ba5fba4f75c232cd281b3d4c64a",
                size_bytes=841,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rtdetr_r50vd",
        "df939e661d8c52e80608d1ec566561aabd25a4e7",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="5263d5521eff3e356f6cd8a371fd5dfb891725beda5f713674f79669115cdc64",
                size_bytes=172175856,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="2ed2a305c51eef46715eb755a02b2a266ecfb752936cc9574bb5714601c2742d",
                size_bytes=5113,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="ffb4b9461a1dad746be8f0f9c8330ed7743a1ba5fba4f75c232cd281b3d4c64a",
                size_bytes=841,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rtdetr_r101vd",
        "666b771116612e6e54adfdcb31a1b326f7595fbf",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="6e84ee96c6e65b7de0f29980e5cf6c89c9e497a752d7a3dc53f84d5ea7224285",
                size_bytes=307331000,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="c3c92941ad4fff444aa49bb294c52282e6157d5837b3fb966db222a060b9cce9",
                size_bytes=5172,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="ffb4b9461a1dad746be8f0f9c8330ed7743a1ba5fba4f75c232cd281b3d4c64a",
                size_bytes=841,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rtdetr_r18vd_coco_o365",
        "386c43855d01bcd966e548f3296fbd2cd2a2a40b",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="eadade7a507b87cabe5d6a75b935dbd9fc59b1b843f36f7e3b24eafc856c0774",
                size_bytes=80904152,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="8493be71f51a1c0a741f8f71ec151039227579379de7bcba047c0470d9320c3c",
                size_bytes=5267,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="ffb4b9461a1dad746be8f0f9c8330ed7743a1ba5fba4f75c232cd281b3d4c64a",
                size_bytes=841,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rtdetr_r50vd_coco_o365",
        "457857cec8ac28ddede40ecee9eed2beca321af8",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="59abc0b00bea0cc8f7e9ce053c29189a348605bb337123609a7fe02e4ea830a0",
                size_bytes=172175856,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="2ed2a305c51eef46715eb755a02b2a266ecfb752936cc9574bb5714601c2742d",
                size_bytes=5113,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="ffb4b9461a1dad746be8f0f9c8330ed7743a1ba5fba4f75c232cd281b3d4c64a",
                size_bytes=841,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "rtdetr_r101vd_coco_o365",
        "ff44b69152a72cc752677665fb4539507d56a99d",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="48681f4087d220273d86b052001e19b738d1d1e54f02dfe98d71f4e7957458c5",
                size_bytes=307331000,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="c3c92941ad4fff444aa49bb294c52282e6157d5837b3fb966db222a060b9cce9",
                size_bytes=5172,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="ffb4b9461a1dad746be8f0f9c8330ed7743a1ba5fba4f75c232cd281b3d4c64a",
                size_bytes=841,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
)
"""Every checkpoint of the family, pinned with its configuration and processor files."""
