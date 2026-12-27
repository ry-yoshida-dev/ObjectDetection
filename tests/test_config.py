from dataclasses import replace
from pathlib import Path

import pytest
from dictconfig_handler import DictConfigHandler
from hugging_face_account import AccessToken, CredentialSource, HubSettings
from hydra import compose, initialize_config_dir
from license_kit import Permission
from model_downloader import ModelDownloader
from omegaconf import DictConfig, OmegaConf

import object_detection
from object_detection import (
    DETECTOR_PRESETS,
    CudaOptions,
    DetectionConfig,
    DetectorBackend,
    DetectorSettings,
    ObjectDetector,
    OnnxAccelerator,
    OnnxRuntimeOptions,
    TensorRTOptions,
)
from object_detection.backends.detr import DetrFamily, DetrParameters
from object_detection.visualization import DetectionStyle

PRESET_DIRECTORY: Path = Path(object_detection.__file__).parent / "config"
APPLICATION_CONFIG: str = """\
defaults:
  - config@_global_: detr/d_fine/medium_coco
  - _self_

hydra:
  searchpath:
    - pkg://object_detection

model_downloader:
  hub_settings:
    credential: stored
    is_offline: false

visualizer:
  style:
    palette:
      preset: okabe_ito
    fill_opacity: 0.2
"""
USE_POLICY: dict[str, object] = {
    "intended_use": {
        "is_commercial": True,
        "is_research_only": False,
        "is_used_for_ai_training": False,
        "is_modified": False,
        "is_combined": True,
        "is_redistributed": True,
        "is_offered_over_network": False,
    },
    "is_unspecified_accepted": True,
}


def compose_config(directory: Path, overrides: list[str], extra_sections: str = "") -> DictConfig:
    (directory / "config.yaml").write_text(APPLICATION_CONFIG + extra_sections, encoding="utf-8")
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        return compose(config_name="config", overrides=overrides)


@pytest.mark.parametrize("name", DETECTOR_PRESETS.names())
def test_every_preset_builds_through_dictconfig_handler(name: str) -> None:
    cfg: object = OmegaConf.load(PRESET_DIRECTORY / f"{name}.yaml")
    assert isinstance(cfg, DictConfig)
    settings: DetectorSettings = DictConfigHandler(cfg=cfg).build_dataclass(DetectorSettings, key="detector")
    assert settings == DETECTOR_PRESETS.load(name)


def test_hydra_composes_a_preset_with_command_line_overrides(tmp_path: Path) -> None:
    cfg: DictConfig = compose_config(
        tmp_path,
        [
            "config@_global_=detr/rf_detr/base",
            "detector.post_processing.confidence_threshold=0.4",
            "detector.post_processing.class_names=[person,car]",
            "model_downloader.hub_settings.is_offline=true",
        ],
    )
    config: DetectionConfig = DetectionConfig.from_config(cfg)
    assert config.detector.backend_parameters == DetrParameters(family=DetrFamily.RF_DETR)
    assert config.detector.weights == "rf-detr-base"
    assert config.detector.post_processing.confidence_threshold == 0.4
    assert config.detector.post_processing.class_names == ("person", "car")
    assert config.model_downloader.hub_settings.credential is CredentialSource.STORED
    assert config.model_downloader.hub_settings.is_offline
    assert config.model_downloader.use_policy is None
    assert config.visualizer.style.fill_opacity == 0.2


def test_hydra_overrides_choose_the_onnx_runtime_accelerator_and_its_options(tmp_path: Path) -> None:
    cfg: DictConfig = compose_config(
        tmp_path,
        [
            "detector.device=cuda",
            "detector.runtime=onnx",
            "detector.weights=exports/d_fine_medium",
            "detector.onnx_runtime.accelerator=tensorrt",
            "detector.onnx_runtime.tensorrt.is_fp16_enabled=true",
            "detector.onnx_runtime.tensorrt.engine_cache_directory=/cache/engines",
            "detector.onnx_runtime.cuda.memory_limit_bytes=4294967296",
        ],
    )
    onnx_runtime: OnnxRuntimeOptions = DetectionConfig.from_config(cfg).detector.onnx_runtime
    assert onnx_runtime == OnnxRuntimeOptions(
        accelerator=OnnxAccelerator.TENSORRT,
        tensorrt=TensorRTOptions(is_fp16_enabled=True, engine_cache_directory="/cache/engines"),
        cuda=CudaOptions(memory_limit_bytes=4 * 2**30),
    )


def test_an_accelerator_of_another_device_is_a_config_error(tmp_path: Path) -> None:
    cfg: DictConfig = compose_config(
        tmp_path,
        [
            "detector.device=cpu",
            "detector.runtime=onnx",
            "detector.weights=exports/d_fine_medium",
            "detector.onnx_runtime.accelerator=tensorrt",
        ],
    )
    with pytest.raises(ValueError, match="accelerator tensorrt cannot run on device cpu"):
        DetectionConfig.from_config(cfg)


def test_integer_where_a_float_belongs_is_a_config_error(tmp_path: Path) -> None:
    cfg: DictConfig = compose_config(tmp_path, ["detector.post_processing.confidence_threshold=1"])
    with pytest.raises(TypeError, match="confidence_threshold"):
        DetectionConfig.from_config(cfg)


def test_build_passes_the_model_downloader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[ModelDownloader | None] = []

    def build(settings: DetectorSettings, model_downloader: ModelDownloader | None = None) -> ObjectDetector:
        del settings
        received.append(model_downloader)
        raise RuntimeError("stopped before loading")

    monkeypatch.setattr(DetectorSettings, "build", build)
    cfg: DictConfig = compose_config(
        tmp_path,
        ["model_downloader.hub_settings.is_offline=true"],
        OmegaConf.to_yaml(OmegaConf.create({"use_policy": USE_POLICY})),
    )
    config: DetectionConfig = DetectionConfig.from_config(cfg)
    with pytest.raises(RuntimeError, match="stopped"):
        config.build()
    (downloader,) = received
    assert downloader is not None and downloader is config.model_downloader
    assert downloader.hub_settings == HubSettings(credential=CredentialSource.STORED, is_offline=True)
    assert downloader.use_policy is not None
    assert downloader.use_policy.accepted_permissions == frozenset({Permission.ALLOWED, Permission.UNSPECIFIED})


def test_a_token_held_in_code_reaches_the_downloader(tmp_path: Path) -> None:
    config: DetectionConfig = DetectionConfig.from_config(compose_config(tmp_path, []))
    hub_settings: HubSettings = config.model_downloader.hub_settings.with_token(AccessToken("hf_from_vault"))
    with_token: DetectionConfig = replace(
        config, model_downloader=replace(config.model_downloader, hub_settings=hub_settings)
    )
    token: AccessToken | None = with_token.model_downloader.hub_settings.token()
    assert token is not None and token.secret == "hf_from_vault"


def test_sections_live_under_any_keys() -> None:
    cfg: DictConfig = OmegaConf.create(
        {
            "models": {
                "people": {"backend": "detr", "parameters": {"family": "detr"}, "weights": "facebook/detr-resnet-50"},
                "downloader": {"hub_settings": {"is_offline": True}},
            }
        }
    )
    config: DetectionConfig = DetectionConfig.from_config(
        cfg, detector_key="models.people", model_downloader_key="models.downloader"
    )
    assert config.detector.backend is DetectorBackend.DETR
    assert config.model_downloader.hub_settings.is_offline
    assert DetectionConfig.from_config(cfg, detector_key="models.people").model_downloader == ModelDownloader()
    with pytest.raises(KeyError, match="detector"):
        DetectionConfig.from_config(cfg)


def test_visualizer_section_builds_the_visualizer(tmp_path: Path) -> None:
    config: DetectionConfig = DetectionConfig.from_config(compose_config(tmp_path, []))
    style: DetectionStyle = config.build_visualizer().style
    assert style.fill_opacity == 0.2
    assert len(style.palette.resolved_colors) == 7
