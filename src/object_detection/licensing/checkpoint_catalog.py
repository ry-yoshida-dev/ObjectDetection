from functools import cache

from .checkpoint_licensing import CheckpointLicensing


class CheckpointCatalog:
    """
    The licensing and origin of every checkpoint the packaged presets name, looked up by Hub repository.

    Each family's checkpoints are declared in a module under ``licensing/tables``, which cites its sources.
    """

    @classmethod
    def entries(cls) -> tuple[CheckpointLicensing, ...]:
        """
        Every declared checkpoint.

        Returns
        -------
        tuple[CheckpointLicensing, ...]
            Checkpoints grouped by family.
        """
        return tuple(_by_repository().values())

    @classmethod
    def licensing_of(cls, repository_id: str) -> CheckpointLicensing | None:
        """
        Look up the licensing of one checkpoint.

        Parameters
        ----------
        repository_id : str
            Hugging Face Hub repository, e.g. ``"facebook/detr-resnet-50"``; a local path matches nothing.

        Returns
        -------
        CheckpointLicensing | None
            Its licensing, or None when the catalog does not declare it.
        """
        return _by_repository().get(repository_id)


@cache
def _by_repository() -> dict[str, CheckpointLicensing]:
    from .tables.conditional_detr import CONDITIONAL_DETR_CHECKPOINTS
    from .tables.d_fine import D_FINE_CHECKPOINTS
    from .tables.dab_detr import DAB_DETR_CHECKPOINTS
    from .tables.deformable_detr import DEFORMABLE_DETR_CHECKPOINTS
    from .tables.detr import DETR_CHECKPOINTS
    from .tables.lw_detr import LW_DETR_CHECKPOINTS
    from .tables.rf_detr import RF_DETR_CHECKPOINTS
    from .tables.rt_detr import RT_DETR_CHECKPOINTS
    from .tables.rt_detr_v2 import RT_DETR_V2_CHECKPOINTS
    from .tables.yolos import YOLOS_CHECKPOINTS

    entries: tuple[CheckpointLicensing, ...] = (
        *D_FINE_CHECKPOINTS,
        *RF_DETR_CHECKPOINTS,
        *RT_DETR_CHECKPOINTS,
        *RT_DETR_V2_CHECKPOINTS,
        *LW_DETR_CHECKPOINTS,
        *DETR_CHECKPOINTS,
        *DEFORMABLE_DETR_CHECKPOINTS,
        *CONDITIONAL_DETR_CHECKPOINTS,
        *DAB_DETR_CHECKPOINTS,
        *YOLOS_CHECKPOINTS,
    )
    by_repository: dict[str, CheckpointLicensing] = {entry.repository_id: entry for entry in entries}
    if len(by_repository) != len(entries):
        raise ValueError("the licensing tables declare a repository twice.")
    return by_repository
