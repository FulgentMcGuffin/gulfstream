"""Every settable ``Config`` field must be reachable from the GUI.

This is the guarantee behind "set every parameter without touching YAML". If it
fails, a config field was added without deciding how a user edits it: add a
:class:`~gulfstream.gui.spec.FieldSpec` (or list the path in ``MANAGED_ELSEWHERE``
when the app fills it in automatically).
"""

from __future__ import annotations

from typing import Any, get_args, get_origin

import pytest
from pydantic import BaseModel

from gulfstream.common.config import Config
from gulfstream.gui import spec as gui_spec


def _is_model(annotation: Any) -> type[BaseModel] | None:
    """The nested model behind an annotation, unwrapping Optional/Union."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    for arg in get_args(annotation):
        if isinstance(arg, type) and issubclass(arg, BaseModel):
            return arg
    return None


def _leaf_paths(model: type[BaseModel], prefix: str = "") -> list[str]:
    """Dotted paths of every settable leaf field, recursing into sub-models."""
    paths: list[str] = []
    for name, field in model.model_fields.items():
        path = f"{prefix}{name}"
        nested = _is_model(field.annotation)
        # A list of models (not a nested section) is a leaf edited as a whole.
        if nested is not None and get_origin(field.annotation) is not list:
            paths.extend(_leaf_paths(nested, prefix=f"{path}."))
        else:
            paths.append(path)
    return paths


def test_every_config_field_has_a_gui_spec() -> None:
    missing = sorted(set(_leaf_paths(Config)) - gui_spec.covered_paths())
    assert not missing, (
        "Config fields with no GUI FieldSpec: "
        + ", ".join(missing)
        + ". Add a spec in gulfstream/gui/spec.py so users can set them, "
        "or add the path to MANAGED_ELSEWHERE if the app fills it in."
    )


def test_no_spec_points_at_a_missing_config_field() -> None:
    known = set(_leaf_paths(Config))
    stale = sorted(s.path for s in gui_spec.ALL_SPECS if s.path not in known)
    assert not stale, f"FieldSpecs for fields that no longer exist on Config: {stale}"


def test_enum_specs_declare_their_enum() -> None:
    for s in gui_spec.ALL_SPECS:
        if s.kind is gui_spec.FieldKind.ENUM:
            assert s.enum is not None, f"{s.path} is an enum field but declares no enum"


def test_dependencies_reference_real_fields() -> None:
    known = {s.path for s in gui_spec.ALL_SPECS}
    for s in gui_spec.ALL_SPECS:
        if s.depends_on:
            assert (
                s.depends_on in known
            ), f"{s.path} depends on {s.depends_on}, which has no FieldSpec"


def test_every_spec_has_a_label() -> None:
    for s in gui_spec.ALL_SPECS:
        assert s.label.strip(), f"{s.path} has no label"


@pytest.mark.parametrize("source_type", sorted(gui_spec.SOURCE_FIELDS))
def test_source_forms_are_non_empty(source_type: str) -> None:
    assert gui_spec.source_specs(
        source_type
    ), f"No form fields for source {source_type}"
