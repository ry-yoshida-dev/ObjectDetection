from dataclasses import dataclass

from hugging_face_account import RepositoryId
from license_kit import DatasetTerms, LicenseExpression, WorkOrigin
from model_downloader import HubSnapshot, ModelWeights, SnapshotFile, WeightFormat

from .checkpoint_file import DetrCheckpointFile


@dataclass(frozen=True, kw_only=True)
class DetrWeightsPublisher:
    """
    A Hugging Face owner publishing the checkpoints of one DETR family, with which the tables declare each as catalog
    weights.

    Every checkpoint is a ``transformers`` object detection snapshot, one file per
    ``DetrCheckpointFile``, pinned to one commit. It is named after its repository, ``<owner>/<name>``, and its
    licensing combines ``weights_license`` with the datasets it was trained on.

    Attributes
    ----------
    owner : str
        Hub user or organization owning the repositories, e.g. ``"facebook"``.
    origin : WorkOrigin
        Authors, project and paper to credit.
    weights_license : LicenseExpression
        License the model cards declare for the weights.

    Raises
    ------
    ValueError
        If ``owner`` is not a valid Hub namespace.
    """

    owner: str
    origin: WorkOrigin
    weights_license: LicenseExpression

    def __post_init__(self) -> None:
        RepositoryId.validate(f"{self.owner}/checkpoint")

    def weights(
        self,
        name: str,
        revision: str,
        weights_file: SnapshotFile,
        config_file: SnapshotFile,
        processor_file: SnapshotFile,
        training_datasets: tuple[DatasetTerms, ...],
    ) -> ModelWeights:
        """
        Declare one checkpoint of the owner.

        Parameters
        ----------
        name : str
            Name of the repository, which names the weights, e.g. ``"detr-resnet-50"``.
        revision : str
            Commit hash the files are pinned to.
        weights_file : SnapshotFile
            ``model.safetensors``.
        config_file : SnapshotFile
            ``config.json``.
        processor_file : SnapshotFile
            ``preprocessor_config.json``.
        training_datasets : tuple[DatasetTerms, ...]
            Datasets the weights were trained on, backbone pre-training included.

        Returns
        -------
        ModelWeights
            Weights downloaded as the snapshot folder ``from_pretrained`` loads.

        Raises
        ------
        ValueError
            If a file has another path than its role says.
        """
        files: tuple[SnapshotFile, ...] = (weights_file, config_file, processor_file)
        paths: tuple[str, ...] = tuple(snapshot_file.path for snapshot_file in files)
        expected: tuple[str, ...] = tuple(DetrCheckpointFile)
        if paths != expected:
            raise ValueError(f"the files of {self.owner}/{name} must be {expected}. got {paths}")
        return ModelWeights.from_hub_snapshot(
            name=name,
            snapshot=HubSnapshot(repository_id=f"{self.owner}/{name}", revision=revision, files=files),
            weight_format=WeightFormat.SAFETENSORS,
            weights_license=self.weights_license,
            origin=self.origin,
            training_datasets=training_datasets,
        )
