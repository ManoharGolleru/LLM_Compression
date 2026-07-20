import json
from pathlib import Path

import pytest

from llmcompress.research.model_panel import ModelPanel, ModelPanelRegistry, ModelSpec
from llmcompress.research.preflight import ResourceLimits


def spec(name: str, size: int = 10) -> ModelSpec:
    return ModelSpec(
        name=name,
        provider="huggingface",
        model_id=f"org/{name}",
        revision="main",
        license="apache-2.0",
        parameter_count=100,
        estimated_size_bytes=size,
        tags=("quick",),
    )


def test_model_spec_requires_license_and_revision():
    with pytest.raises(ValueError, match="revision"):
        ModelSpec("m", "hf", "org/m", "", "apache-2.0")
    with pytest.raises(ValueError, match="license"):
        ModelSpec("m", "hf", "org/m", "main", "")


def test_registry_is_bounded_and_json_safe():
    registry = ModelPanelRegistry(max_models=2)
    registry.register(spec("a"))
    registry.register(spec("b"))

    with pytest.raises(ValueError, match="full"):
        registry.register(spec("c"))

    payload = registry.to_json_dict()
    json.dumps(payload)
    assert [model["name"] for model in payload["models"]] == ["a", "b"]
    assert payload["models"][0]["tags"] == ["quick"]


def test_panel_rejects_duplicate_names_and_unsafe_sizes():
    limits = ResourceLimits(
        max_models=4,
        max_model_bytes=50,
        max_total_model_bytes=80,
        min_free_disk_bytes=0,
    )
    with pytest.raises(ValueError, match="unique"):
        ModelPanel((spec("a"), spec("a")), limits=limits)
    with pytest.raises(ValueError, match="preflight"):
        ModelPanel((spec("a", 60),), limits=limits)


def test_panel_loads_quick_config_and_round_trips(tmp_path: Path):
    panel = ModelPanel.from_path("configs/model_panel.quick.json")
    assert len(panel.models) == 2
    assert panel.models[0].license
    assert panel.models[0].revision

    out = tmp_path / "panel.json"
    panel.write(out)
    assert ModelPanel.from_path(out) == panel
