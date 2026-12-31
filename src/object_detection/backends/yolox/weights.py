"""
The ONNX files the YOLOX authors publish, trained on COCO.

Files: release 0.1.1rc0 of https://github.com/Megvii-BaseDetection/YOLOX, those ``demo/ONNXRuntime/README.md`` links;
sizes and sha256 are of the files downloaded in December 2026. License: the repository, releases included, is under
Apache-2.0 (its ``LICENSE``), and nothing says otherwise for the weights. Training data: COCO ``train2017`` (README),
without ImageNet pre-training: "we thus train all the following models from scratch" (paper, Sec. 2.1).
"""

from file_downloader import RemoteFile, UrlSource
from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, WeightFormat

_RELEASE: str = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0"
_ORIGIN: WorkOrigin = WorkOrigin(
    authors="Zheng Ge et al., Megvii Technology",
    project_url="https://github.com/Megvii-BaseDetection/YOLOX",
    paper_url="https://arxiv.org/abs/2107.08430",
)


def _weights(name: str, filename: str, sha256: str, size_bytes: int) -> ModelWeights:
    return ModelWeights(
        name=name,
        files=(
            RemoteFile(
                filename=filename,
                sources=(UrlSource(url=f"{_RELEASE}/{filename}"),),
                sha256=sha256,
                size_bytes=size_bytes,
            ),
        ),
        weight_format=WeightFormat.ONNX,
        weights_license=License.APACHE_2_0,
        origin=_ORIGIN,
        training_datasets=(DatasetTerms.COCO,),
    )


YOLOX_WEIGHTS: tuple[ModelWeights, ...] = (
    _weights(
        "yolox-nano",
        "yolox_nano.onnx",
        sha256="c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
        size_bytes=3659407,
    ),
    _weights(
        "yolox-tiny",
        "yolox_tiny.onnx",
        sha256="427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
        size_bytes=20219662,
    ),
    _weights(
        "yolox-s",
        "yolox_s.onnx",
        sha256="c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        size_bytes=35858002,
    ),
    _weights(
        "yolox-m",
        "yolox_m.onnx",
        sha256="21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f",
        size_bytes=101259744,
    ),
    _weights(
        "yolox-l",
        "yolox_l.onnx",
        sha256="7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411",
        size_bytes=216746733,
    ),
    _weights(
        "yolox-x",
        "yolox_x.onnx",
        sha256="c892d7aaf1c4746d8a4d675bec669a4db4f434b4ee1efb654bc9b353379c7c55",
        size_bytes=396142663,
    ),
    _weights(
        "yolox-darknet53",
        "yolox_darknet.onnx",
        sha256="10ccc527877c6ee5596929c4b3eee5ad6a78038647260bc9abdfce9a0df55d05",
        size_bytes=254814364,
    ),
)
"""Every size, each weights of one ``yolox`` preset."""
