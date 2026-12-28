from __future__ import annotations

import atexit
import os
import sys
from importlib import import_module
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from ultralytics import YOLO


class UltralyticsImporter:
    """
    Imports the optional Ultralytics library, so that it only runs models.

    By itself the library downloads files, installs missing packages, sends usage data and rewrites a settings file in
    the user's home. The environment variables it documents turn this off; it reads them once, when it is imported.
    """

    ENVIRONMENT: ClassVar[dict[str, str]] = {
        "YOLO_OFFLINE": "true",
        "YOLO_AUTOINSTALL": "false",
        "YOLO_VERBOSE": "false",
        # Checkpoints are unpickled with an allowlist of tensors and model classes, which runs no code of the file.
        "ULTRALYTICS_SAFE_LOAD": "true",
    }

    @classmethod
    def model_type(cls) -> type[YOLO]:
        """
        Import the library, the first time with ``ENVIRONMENT`` and a settings folder removed at exit.

        These variables are restored afterwards. In a program that has already imported the library, its own choices
        stay, except that no usage data is sent from then on.

        Returns
        -------
        type[YOLO]
            Class loading and running every model of the library.

        Raises
        ------
        ModuleNotFoundError
            If the library is not installed, naming the extra that installs it.
        """
        if find_spec("ultralytics") is None:
            raise ModuleNotFoundError(
                "backend ultralytics needs the Ultralytics library, which is licensed under AGPL-3.0. "
                + "Install it with: uv pip install 'object-detection[ultralytics]' "
                + "--extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/",
                name="ultralytics",
            )
        if "ultralytics" not in sys.modules:
            cls._import_isolated()
        from ultralytics import YOLO
        from ultralytics.utils.events import events

        events.enabled = False
        return YOLO

    @classmethod
    def _import_isolated(cls) -> None:
        settings_directory: TemporaryDirectory[str] = TemporaryDirectory(prefix="object-detection-ultralytics-")
        atexit.register(settings_directory.cleanup)
        variables: dict[str, str] = {**cls.ENVIRONMENT, "YOLO_CONFIG_DIR": settings_directory.name}
        previous: dict[str, str | None] = {
            # Importing the library sets the last one for child processes too.
            name: os.environ.get(name)
            for name in (*variables, "OMP_NUM_THREADS")
        }
        os.environ.update(variables)
        try:
            import_module("ultralytics.utils")
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
