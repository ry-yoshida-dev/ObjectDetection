from dataclasses import dataclass

from license_kit import LicenseCombination, LicenseDefinition, LicenseExpression

from .checkpoint_origin import CheckpointOrigin
from .training_dataset import TrainingDataset


@dataclass(frozen=True, kw_only=True)
class CheckpointLicensing:
    """
    The licensing and origin of one checkpoint: the license its weights are published under, the datasets they were
    trained on, and who made them.

    Attributes
    ----------
    repository_id : str
        Hugging Face Hub repository of the checkpoint, e.g. ``"facebook/detr-resnet-50"``.
    weights_license : LicenseExpression
        License the weights are published under, as the repository's model card declares it.
    training_datasets : tuple[TrainingDataset, ...]
        Datasets the weights were trained on, pre-training included, whose terms may bear on them.
    origin : CheckpointOrigin
        Authors, project and paper to credit.

    Raises
    ------
    ValueError
        If ``repository_id`` is not ``<owner>/<name>`` or a dataset repeats.
    """

    repository_id: str
    weights_license: LicenseExpression
    training_datasets: tuple[TrainingDataset, ...]
    origin: CheckpointOrigin

    def __post_init__(self) -> None:
        owner, separator, name = self.repository_id.partition("/")
        if not (owner and separator and name) or "/" in name:
            raise ValueError(f"repository_id must be <owner>/<name>. got {self.repository_id!r}")
        if len(set(self.training_datasets)) != len(self.training_datasets):
            raise ValueError(f"training_datasets must not repeat a dataset. got {self.training_datasets}")

    @property
    def hub_url(self) -> str:
        """
        Page of the checkpoint on the Hugging Face Hub.

        Returns
        -------
        str
            ``https://huggingface.co/<repository_id>``.
        """
        return f"https://huggingface.co/{self.repository_id}"

    @property
    def license(self) -> LicenseExpression:
        """
        Everything a use of the checkpoint must comply with, to assess with ``license_kit``.

        Returns
        -------
        LicenseExpression
            The weights license together with the terms of every training dataset.
        """
        datasets: tuple[LicenseDefinition, ...] = tuple(dataset.definition for dataset in self.training_datasets)
        if not datasets:
            return self.weights_license
        return LicenseCombination(parts=(self.weights_license, *datasets))
