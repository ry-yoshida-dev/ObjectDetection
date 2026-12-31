"""
The RTMDet ONNX files OpenMMLab publishes: two person detectors. The models with the 80 COCO classes exist only as
PyTorch checkpoints.

Files: archives in ``onnx_sdk/`` of OpenMMLab's download server, exported by mmdeploy 1.2.0 from the checkpoints that
``projects/rtmpose/README.md`` of mmpose links; sizes and sha256 are of the archives downloaded in December 2026.
License: mmpose and mmdetection are under Apache-2.0, and nothing says otherwise for the weights. Training data: the
person class of COCO and Objects365 (file names ``coco-obj365-person``); the config of the ``m`` model starts from a
backbone trained on ImageNet-1K, that of the ``nano`` model names no pre-training.
"""

from file_downloader import ArchiveFormat, ArchiveMember, RemoteFile, UrlSource
from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, WeightFormat

_DIRECTORY: str = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk"
_ORIGIN: WorkOrigin = WorkOrigin(
    authors="Chengqi Lyu et al., OpenMMLab",
    project_url="https://github.com/open-mmlab/mmdetection/tree/main/configs/rtmdet",
    paper_url="https://arxiv.org/abs/2212.07784",
)


def _weights(
    name: str, archive: str, sha256: str, size_bytes: int, training_datasets: tuple[DatasetTerms, ...]
) -> ModelWeights:
    return ModelWeights(
        name=name,
        files=(
            RemoteFile(
                filename=f"{archive}.zip",
                sources=(UrlSource(url=f"{_DIRECTORY}/{archive}.zip"),),
                sha256=sha256,
                size_bytes=size_bytes,
                archive_member=ArchiveMember(
                    path=f"20230831/rtmdet_onnx/{archive}/end2end.onnx", archive_format=ArchiveFormat.ZIP
                ),
            ),
        ),
        weight_format=WeightFormat.ONNX,
        weights_license=License.APACHE_2_0,
        origin=_ORIGIN,
        training_datasets=training_datasets,
    )


RTMDET_WEIGHTS: tuple[ModelWeights, ...] = (
    _weights(
        "rtmdet-nano-person",
        "rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e",
        sha256="cb8f6d545a963167acb5a7c98307dcf8a46f7b451ee7e1d8abf2a1f81c26f59d",
        size_bytes=3792520,
        training_datasets=(DatasetTerms.COCO, DatasetTerms.OBJECTS365),
    ),
    _weights(
        "rtmdet-m-person",
        "rtmdet_m_8xb32-100e_coco-obj365-person-235e8209",
        sha256="716262a99aec134232e2420ae2b1c5bd4a5c0c9a0bd5484067cd1920f881f32e",
        size_bytes=102164321,
        training_datasets=(DatasetTerms.COCO, DatasetTerms.OBJECTS365, DatasetTerms.IMAGENET_1K),
    ),
)
"""Both sizes, each weights of one ``rtmdet`` preset."""
