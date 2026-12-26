from collections.abc import Mapping
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import ClassVar, cast

import yaml
from dataclass_initializer import DataclassInitializer

from .licensing import CheckpointCatalog, CheckpointLicensing
from .options import DetectorBackend
from .settings import DetectorSettings


class PresetCatalog:
    """
    Reads the YAML presets shipped with the package, and YAML files of the same format, into ``DetectorSettings``.

    Presets live in ``config/<backend>/<name>.yaml`` inside the package, e.g. ``d_fine/medium_coco``; each holds the
    settings in its ``detector`` section, built by ``DataclassInitializer`` (enums by value, unknown keys rejected).
    """

    PACKAGE: ClassVar[str] = "object_detection"
    PRESET_DIRECTORY: ClassVar[str] = "config"
    PRESET_SUFFIX: ClassVar[str] = ".yaml"
    SECTION: ClassVar[str] = "detector"

    @classmethod
    def names(cls, backend: DetectorBackend) -> tuple[str, ...]:
        """
        Names of the presets of one backend.

        Parameters
        ----------
        backend : DetectorBackend
            Backend whose presets are listed.

        Returns
        -------
        tuple[str, ...]
            Preset names in alphabetical order, e.g. ``("large_coco", ...)``.
        """
        return tuple(
            sorted(
                entry.name.removesuffix(cls.PRESET_SUFFIX)
                for entry in cls._backend_directory(backend).iterdir()
                if entry.name.endswith(cls.PRESET_SUFFIX)
            )
        )

    @classmethod
    def load(cls, backend: DetectorBackend, name: str) -> DetectorSettings:
        """
        Read a preset shipped with the package.

        Parameters
        ----------
        backend : DetectorBackend
            Backend of the preset.
        name : str
            Preset name, e.g. ``"medium_coco"``.

        Returns
        -------
        DetectorSettings
            Settings of the preset.

        Raises
        ------
        KeyError
            If the backend has no preset of that name.
        """
        if name not in cls.names(backend):
            raise KeyError(f"{backend} has no preset {name!r}. available: {list(cls.names(backend))}")
        preset: Traversable = cls._backend_directory(backend) / f"{name}{cls.PRESET_SUFFIX}"
        return cls.parse(preset.read_text(encoding="utf-8"), source=f"{backend}/{name}")

    @classmethod
    def licensing(cls, backend: DetectorBackend, name: str) -> CheckpointLicensing:
        """
        Look up the licensing and origin of the checkpoint of a preset shipped with the package.

        Parameters
        ----------
        backend : DetectorBackend
            Backend of the preset.
        name : str
            Preset name, e.g. ``"medium_coco"``.

        Returns
        -------
        CheckpointLicensing
            Weights license, training datasets and origin, to assess with ``license_kit``.

        Raises
        ------
        KeyError
            If the backend has no preset of that name, or the catalog does not declare its checkpoint.
        """
        weights_path: str = cls.load(backend, name).weights_path
        licensing: CheckpointLicensing | None = CheckpointCatalog.licensing_of(weights_path)
        if licensing is None:
            raise KeyError(f"the licensing of {weights_path} ({backend}/{name}) is not declared.")
        return licensing

    @classmethod
    def load_file(cls, path: Path) -> DetectorSettings:
        """
        Read a YAML file in the preset format, e.g. a copied and edited preset.

        Parameters
        ----------
        path : Path
            YAML file with a ``detector`` section.

        Returns
        -------
        DetectorSettings
            Settings of the file.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        """
        if not path.is_file():
            raise FileNotFoundError(f"no settings file at {path}")
        return cls.parse(path.read_text(encoding="utf-8"), source=str(path))

    @classmethod
    def parse(cls, document_text: str, source: str) -> DetectorSettings:
        """
        Read settings from the text of a YAML document in the preset format.

        Parameters
        ----------
        document_text : str
            YAML document with a ``detector`` section.
        source : str
            Where the document comes from, for error messages.

        Returns
        -------
        DetectorSettings
            Settings of the document.

        Raises
        ------
        TypeError
            If the document is not a mapping.
        KeyError
            If it has no ``detector`` mapping.
        ValueError
            If a field is unknown, missing or invalid.
        """
        document: object = yaml.safe_load(document_text)
        if not isinstance(document, Mapping):
            raise TypeError(f"{source} must hold a mapping. got {type(document).__name__}")
        section: object = cast(Mapping[object, object], document).get(cls.SECTION)
        if not isinstance(section, Mapping):
            raise KeyError(f"{source} must have a {cls.SECTION!r} mapping.")
        values: dict[str, object] = {str(key): value for key, value in cast(Mapping[object, object], section).items()}
        return DataclassInitializer.build(DetectorSettings, values)

    @classmethod
    def _backend_directory(cls, backend: DetectorBackend) -> Traversable:
        return files(cls.PACKAGE) / cls.PRESET_DIRECTORY / backend.value
