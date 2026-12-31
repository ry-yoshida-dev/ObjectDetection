"""
The COCO detection models Ultralytics publishes as ONNX files, of its two current families.

Files: release v8.4.0 of https://github.com/ultralytics/assets, whose API gives the size and sha256 of each. License:
the documentation offers the models under AGPL-3.0 or a paid Enterprise License, and each file names AGPL-3.0 in its
metadata; no text grants later versions of it for the models. Training data: COCO (metadata of the files); every YOLO26
checkpoint next to them was trained from one named ``yolo26?-objv1-150.pt``, which is taken as pre-training on
Objects365. The YOLO11 ones name no other data.

The same release has ``.pt`` checkpoints. They are pickles of model objects, whose classes the scan of
``ModelDownloader`` refuses, so they are not declared here.
"""

from file_downloader import RemoteFile, UrlSource
from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, WeightFormat

_RELEASE: str = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
_YOLO26_DATASETS: tuple[DatasetTerms, ...] = (DatasetTerms.COCO, DatasetTerms.OBJECTS365)
_YOLO11_DATASETS: tuple[DatasetTerms, ...] = (DatasetTerms.COCO,)


def _weights(name: str, sha256: str, size_bytes: int, training_datasets: tuple[DatasetTerms, ...]) -> ModelWeights:
    return ModelWeights(
        name=name,
        files=(
            RemoteFile(
                filename=f"{name}.onnx",
                sources=(UrlSource(url=f"{_RELEASE}/{name}.onnx"),),
                sha256=sha256,
                size_bytes=size_bytes,
            ),
        ),
        weight_format=WeightFormat.ONNX,
        weights_license=License.AGPL_3_0_ONLY,
        origin=WorkOrigin(authors="Ultralytics", project_url="https://github.com/ultralytics/ultralytics"),
        training_datasets=training_datasets,
    )


ULTRALYTICS_WEIGHTS: tuple[ModelWeights, ...] = (
    _weights(
        "yolo26n",
        sha256="2e947b787d9e787b93a16772a5f55b1d4d8c4d86f53146149c5d6a642442d6f7",
        size_bytes=9941957,
        training_datasets=_YOLO26_DATASETS,
    ),
    _weights(
        "yolo26s",
        sha256="d26b65c432111eb95798cd2320603d4d75627605dbec6c6b7f98c499a80e7321",
        size_bytes=38291130,
        training_datasets=_YOLO26_DATASETS,
    ),
    _weights(
        "yolo26m",
        sha256="5631854916f5d8418169580cde05647f3a1483b21a5026567f122c1fedab973d",
        size_bytes=81963157,
        training_datasets=_YOLO26_DATASETS,
    ),
    _weights(
        "yolo26l",
        sha256="d32e8d2b3e5c7c591865d372712e42a88ff5bbc518f3bd83ad3621668de89f7a",
        size_bytes=99613335,
        training_datasets=_YOLO26_DATASETS,
    ),
    _weights(
        "yolo26x",
        sha256="88568299de91d4967f239a062c9f1619f695ebd05de73cd66b8f589591aaeb0a",
        size_bytes=223287479,
        training_datasets=_YOLO26_DATASETS,
    ),
    _weights(
        "yolo11n",
        sha256="634279b40c07c6391472c51ad45b81ebc48706a9a1fe72dd3396322acd0c053b",
        size_bytes=10930182,
        training_datasets=_YOLO11_DATASETS,
    ),
    _weights(
        "yolo11s",
        sha256="21d6650c5097610c92c76ce5e4b717976059169eaea4962035b90c6a92c07a8f",
        size_bytes=38051729,
        training_datasets=_YOLO11_DATASETS,
    ),
    _weights(
        "yolo11m",
        sha256="8a37b5c53ff642831aa454156b548ec2cf2537827445385c3e1c1b276cb666a3",
        size_bytes=80673621,
        training_datasets=_YOLO11_DATASETS,
    ),
    _weights(
        "yolo11l",
        sha256="8237b045952af25c3c22d8b7424110e86342ea6cf2c4c32d1c096b864bc1b555",
        size_bytes=101744113,
        training_datasets=_YOLO11_DATASETS,
    ),
    _weights(
        "yolo11x",
        sha256="a21552d23ff6eaab86eb6c0e9029da4b00944b75a54c504735f9f4ee38b74561",
        size_bytes=228057867,
        training_datasets=_YOLO11_DATASETS,
    ),
)
"""Every size of both families, each weights of one ``ultralytics`` preset."""
