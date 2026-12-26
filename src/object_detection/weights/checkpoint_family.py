from dataclasses import dataclass
from typing import ClassVar

from hugging_face_account import RepositoryId
from license_kit import DatasetTerms, LicenseExpression, WorkOrigin
from model_downloader import HubSnapshot, ModelWeights, SnapshotFile, WeightFormat


@dataclass(frozen=True, kw_only=True)
class CheckpointFamily:
    """
    The checkpoints one owner publishes on the Hugging Face Hub for one detector family, declared as catalog weights.

    Every checkpoint is a ``transformers`` object detection snapshot: ``model.safetensors``, ``config.json`` and
    ``preprocessor_config.json``, the files ``from_pretrained`` reads, pinned to one commit. A checkpoint is named
    after its repository, ``<owner>/<name>``, and its licensing combines ``weights_license`` with the datasets it was
    trained on.

    Attributes
    ----------
    FILES : tuple[str, ...]
        Paths of the files of every checkpoint, the weight file first.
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

    FILES: ClassVar[tuple[str, ...]] = ("model.safetensors", "config.json", "preprocessor_config.json")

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
        Declare one checkpoint of the family.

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
        if paths != self.FILES:
            raise ValueError(f"the files of {self.owner}/{name} must be {self.FILES}. got {paths}")
        return ModelWeights.from_hub_snapshot(
            name=name,
            snapshot=HubSnapshot(repository_id=f"{self.owner}/{name}", revision=revision, files=files),
            weight_format=WeightFormat.SAFETENSORS,
            weights_license=self.weights_license,
            origin=self.origin,
            training_datasets=training_datasets,
        )
