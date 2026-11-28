"""Tests for the Home Assistant export template and `home import` (T11).

Every area, device and entity name here is invented.
"""

from __future__ import annotations

import copy
import json
import re
from datetime import datetime
from pathlib import Path

import jinja2
import pytest
from jinja2 import meta

from scripts.realistic_eval import home
from scripts.realistic_eval.schema import HOME

TEMPLATE = Path(home.__file__).resolve().parent / "home_template.jinja"

# Functions, filters and tests Home Assistant documents for templates
# (https://www.home-assistant.io/docs/configuration/templating/), plus Jinja's own builtins.
HA_GLOBALS = {
    "areas",
    "area_name",
    "area_id",
    "area_devices",
    "area_entities",
    "device_attr",
    "device_id",
    "states",
    "state_attr",
    "now",
}
JINJA_GLOBALS = {"namespace", "dict"}


def _export() -> dict:
    """A synthetic `mist-ha-export/1` document, as the template renders one."""
    return {
        "schema": "mist-ha-export/1",
        "exported_at": "2026-04-02T19:30:00+02:00",
        "areas": [
            {
                "area_id": "sun_room",
                "name": "Sun Room",
                "devices": [{"device_id": "dev-orchid", "name": "Orchid strip"}],
                "entities": {
                    "light": [
                        {
                            "entity_id": "light.orchid_strip",
                            "name": "Orchid strip",
                            "state": "on",
                            "device_id": "dev-orchid",
                            "attributes": {
                                "brightness": 255,
                                "color_temp_kelvin": 2700,
                                "supported_color_modes": ["color_temp", "hs"],
                            },
                        },
                        {
                            "entity_id": "light.wicker_lamp",
                            "name": "Wicker lamp",
                            "state": "off",
                            "device_id": None,
                            "attributes": {"supported_color_modes": ["onoff"]},
                        },
                    ],
                    "switch": [
                        {
                            "entity_id": "switch.fern_mister",
                            "name": "Fern mister",
                            "state": "off",
                            "device_id": None,
                            "attributes": {},
                        }
                    ],
                },
            },
            {
                "area_id": "a1b2c3",
                "name": "Pantry Nook",
                "devices": [],
                "entities": {
                    "light": [
                        {
                            "entity_id": "light.pantry_bulb",
                            "name": "Pantry bulb",
                            "state": "on",
                            "device_id": None,
                            "attributes": {"brightness": 128},
                        }
                    ]
                },
            },
            {"area_id": "attic", "name": "Attic", "devices": [], "entities": {}},
        ],
        "unassigned": {
            "light": [
                {
                    "entity_id": "light.porch_globe",
                    "name": "Porch globe",
                    "state": "unavailable",
                    "device_id": None,
                    "attributes": {},
                }
            ]
        },
    }


def _write(tmp_path: Path, data: object, name: str = "export.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- conversion


def test_import_converts_the_export_to_the_home_shape():
    result = home.convert_export(_export())

    errors: list[str] = []
    HOME(result, "", errors)
    assert errors == []
    # Area ids come from the area names, so the fixture world's display names match the
    # names the user says ("Pantry Nook" -> pantry_nook -> "Pantry Nook").
    assert result["areas"] == ["sun_room", "pantry_nook", "attic"]
    by_id = {e["entity_id"]: e for e in result["entities"]}
    assert set(by_id) == {
        "light.orchid_strip",
        "light.wicker_lamp",
        "switch.fern_mister",
        "light.pantry_bulb",
        "light.porch_globe",
    }
    strip = by_id["light.orchid_strip"]
    assert strip == {
        "entity_id": "light.orchid_strip",
        "name": "Orchid strip",
        "domain": "light",
        "area": "sun_room",
        "state": "on",
        "attributes": {
            "brightness_pct": 100,
            "kelvin": 2700,
            "supported_color_modes": ["color_temp", "hs"],
        },
    }
    assert by_id["light.pantry_bulb"]["area"] == "pantry_nook"
    assert by_id["light.pantry_bulb"]["attributes"] == {"brightness_pct": 50}
    assert by_id["light.porch_globe"]["area"] is None
    assert "attributes" not in by_id["switch.fern_mister"]


def test_import_keeps_a_light_group_s_members():
    export = _export()
    export["unassigned"]["light"][0]["attributes"] = {
        "entity_id": ["light.orchid_strip", "light.wicker_lamp"]
    }
    result = home.convert_export(export)
    porch = next(e for e in result["entities"] if e["entity_id"] == "light.porch_globe")
    assert porch["attributes"] == {"members": ["light.orchid_strip", "light.wicker_lamp"]}


def _break(path: str, value: object) -> dict:
    """The synthetic export with the field at a dotted path (list indexes as ints) replaced."""
    export = _export()
    parts = [int(p) if p.isdigit() else p for p in path.split(".")]
    target: object = export
    for part in parts[:-1]:
        target = target[part]  # type: ignore[index]
    if value is _DELETE:
        del target[parts[-1]]  # type: ignore[attr-defined]
    else:
        target[parts[-1]] = value  # type: ignore[index]
    return export


_DELETE = object()


@pytest.mark.parametrize(
    ("path", "value", "expected"),
    [
        ("schema", "other/1", "schema"),
        ("areas", {}, "areas"),
        ("areas.0.name", "", "areas[0].name"),
        ("areas.0.area_id", _DELETE, "areas[0].area_id"),
        (
            "areas.0.entities.light.0.entity_id",
            "Light.Orchid Strip",
            "areas[0].entities.light[0].entity_id",
        ),
        (
            "areas.0.entities.light.0.entity_id",
            "switch.orchid_strip",
            "areas[0].entities.light[0].entity_id",
        ),
        ("areas.0.entities.light.0.name", "  ", "areas[0].entities.light[0].name"),
        ("areas.0.entities.light.0.state", 7, "areas[0].entities.light[0].state"),
        ("areas.0.entities.light.0.attributes", [], "areas[0].entities.light[0].attributes"),
        (
            "areas.0.entities.light.0.attributes.brightness",
            300,
            "areas[0].entities.light[0].attributes.brightness",
        ),
        (
            "areas.0.entities.switch.0.entity_id",
            "light.pantry_bulb",
            "areas[0].entities.switch[0].entity_id",
        ),
        ("areas.0.devices.0.device_id", 5, "areas[0].devices[0].device_id"),
        ("areas.1.name", "Sun-Room!", "areas[1].name"),
        ("unassigned", [], "unassigned"),
    ],
)
def test_import_refuses_a_bad_export_naming_the_field(tmp_path, capsys, path, value, expected):
    source = _write(tmp_path, _break(path, value))
    code = home.main(["import", str(source), "--out", str(tmp_path / "home.json")])

    assert code == 2
    err = capsys.readouterr().err
    assert expected in err
    assert not (tmp_path / "home.json").exists()
    # The value never reaches the output, only its path.
    if isinstance(value, str) and value.strip():
        assert value not in err


def test_import_refuses_a_duplicate_entity(tmp_path, capsys):
    export = _export()
    export["unassigned"]["light"].append(copy.deepcopy(export["areas"][1]["entities"]["light"][0]))
    code = home.main(["import", str(_write(tmp_path, export)), "--out", str(tmp_path / "h.json")])
    assert code == 2
    assert "unassigned.light[1].entity_id: duplicate entity id" in capsys.readouterr().err


def test_import_refuses_a_file_that_is_not_json(tmp_path, capsys):
    source = tmp_path / "export.json"
    source.write_text("{ not json", encoding="utf-8")
    assert home.main(["import", str(source), "--out", str(tmp_path / "h.json")]) == 2
    assert "not valid JSON" in capsys.readouterr().err


def test_cli_writes_the_home_and_prints_counts_only(tmp_path, capsys):
    out = tmp_path / "inputs" / "home" / "home-state.json"
    code = home.main(["import", str(_write(tmp_path, _export())), "--out", str(out)])

    assert code == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written == home.convert_export(_export())
    printed = capsys.readouterr()
    text = printed.out + printed.err
    assert "3 areas" in text and "5 entities" in text and "light 4" in text
    for name in ("Orchid", "Wicker", "Pantry", "Porch", "Fern", "Sun Room", "Attic"):
        assert name not in text


# --------------------------------------------------------------------------- template


class _State:
    def __init__(self, entity_id: str, state: str, attributes: dict) -> None:
        self.entity_id = entity_id
        self.state = state
        self.attributes = attributes


class _States:
    """Home Assistant's `states`: callable for a state string, indexable by domain."""

    def __init__(self, entities: dict[str, _State]) -> None:
        self._entities = entities

    def __call__(self, entity_id: str) -> str:
        found = self._entities.get(entity_id)
        return found.state if found else "unknown"

    def __getitem__(self, domain: str) -> list[_State]:
        return [s for eid, s in self._entities.items() if eid.split(".")[0] == domain]


def _fake_home_assistant() -> jinja2.Environment:
    """A Jinja environment with stand-ins for the Home Assistant functions the template uses."""
    area_names = {"sun_room": "Sun Room", "x9": "Pantry Nook", "attic": "Attic"}
    devices = {"dev-orchid": {"name": "Orchid strip v2", "name_by_user": "Orchid strip"}}
    device_area = {"dev-orchid": "sun_room"}
    entity_device = {"light.orchid_strip": "dev-orchid"}
    entity_area = {
        "light.wicker_lamp": "sun_room",
        "switch.fern_mister": "sun_room",
        "sensor.fern_soil": "sun_room",
        "light.pantry_bulb": "x9",
        "light.pantry_room": "x9",
        "light.ghost": "x9",  # registered but disabled: no state object
    }
    entities = {
        "light.orchid_strip": _State(
            "light.orchid_strip",
            "on",
            {
                "friendly_name": "Orchid strip",
                "brightness": 255,
                "color_temp_kelvin": 2700,
                # Home Assistant holds this attribute as a set, which its to_json rejects.
                "supported_color_modes": {"hs", "color_temp"},
                "icon": "mdi:led-strip",
            },
        ),
        "light.wicker_lamp": _State(
            "light.wicker_lamp", "off", {"friendly_name": "Wicker lamp", "brightness": None}
        ),
        "switch.fern_mister": _State("switch.fern_mister", "off", {"friendly_name": "Fern mister"}),
        "sensor.fern_soil": _State("sensor.fern_soil", "41", {"friendly_name": "Fern soil"}),
        "light.pantry_bulb": _State(
            "light.pantry_bulb", "on", {"friendly_name": "Pantry bulb", "brightness": 128}
        ),
        # A Hue room group: Home Assistant holds its members as a set; the colour tuples are
        # ordered values that must not be sorted.
        "light.pantry_room": _State(
            "light.pantry_room",
            "on",
            {
                "friendly_name": "Pantry room",
                "entity_id": {"light.pantry_bulb", "light.orchid_strip"},
                "hs_color": (240.0, 80.0),
                "rgb_color": (255, 120, 0),
            },
        ),
        "light.porch_globe": _State(
            "light.porch_globe", "unavailable", {"friendly_name": "Porch globe"}
        ),
    }

    def area_of_entity(entity_id: str) -> str | None:
        if entity_id in entity_area:
            return entity_area[entity_id]
        device = entity_device.get(entity_id)
        return device_area.get(device) if device else None

    def area_entities(area: str) -> list[str]:
        own = [e for e, a in entity_area.items() if a == area]
        via_device = [
            e for e, d in entity_device.items() if device_area[d] == area and e not in entity_area
        ]
        return own + via_device

    def state_attr(entity_id: str, name: str) -> object:
        found = entities.get(entity_id)
        return found.attributes.get(name) if found else None

    env = jinja2.Environment(undefined=jinja2.StrictUndefined)
    env.globals.update(
        areas=lambda: list(area_names),
        area_name=lambda a: area_names[a],
        area_id=area_of_entity,
        area_devices=lambda a: [d for d, x in device_area.items() if x == a],
        area_entities=area_entities,
        device_attr=lambda d, k: devices[d].get(k),
        device_id=lambda e: entity_device.get(e),
        states=_States(entities),
        state_attr=state_attr,
        now=lambda: datetime(2026, 4, 2, 19, 30),
    )
    # No `default`: like Home Assistant's to_json, a set raises TypeError.
    env.filters["to_json"] = lambda value: json.dumps(value)
    env.filters["from_json"] = json.loads
    env.tests["match"] = lambda value, pattern: re.match(pattern, str(value)) is not None
    return env


def test_template_renders_one_json_document_home_import_accepts():
    env = _fake_home_assistant()
    rendered = env.from_string(TEMPLATE.read_text(encoding="utf-8")).render()
    export = json.loads(rendered)

    assert export["schema"] == "mist-ha-export/1"
    sun = export["areas"][0]
    assert sun["name"] == "Sun Room"
    assert sun["devices"] == [{"device_id": "dev-orchid", "name": "Orchid strip"}]
    assert [e["entity_id"] for e in sun["entities"]["light"]] == [
        "light.orchid_strip",
        "light.wicker_lamp",
    ]
    # Only the listed attributes are kept, and a None attribute is dropped.
    assert sun["entities"]["light"][0]["attributes"] == {
        "brightness": 255,
        "color_temp_kelvin": 2700,
        "supported_color_modes": ["color_temp", "hs"],
    }
    assert sun["entities"]["light"][1]["attributes"] == {}
    assert "sensor" not in sun["entities"]  # not an exported domain
    pantry = export["areas"][1]
    assert [e["entity_id"] for e in pantry["entities"]["light"]] == [
        "light.pantry_bulb",
        "light.pantry_room",
    ]
    # A set-valued group member list is sorted; ordered colour tuples keep their order.
    assert pantry["entities"]["light"][1]["attributes"] == {
        "entity_id": ["light.orchid_strip", "light.pantry_bulb"],
        "hs_color": [240.0, 80.0],
        "rgb_color": [255, 120, 0],
    }
    assert export["areas"][2] == {
        "area_id": "attic",
        "name": "Attic",
        "devices": [],
        "entities": {},
    }
    assert [e["entity_id"] for e in export["unassigned"]["light"]] == ["light.porch_globe"]

    converted = home.convert_export(export)
    assert converted["areas"] == ["sun_room", "pantry_nook", "attic"]
    assert len(converted["entities"]) == 6
    by_id = {e["entity_id"]: e for e in converted["entities"]}
    assert by_id["light.orchid_strip"]["attributes"]["supported_color_modes"] == [
        "color_temp",
        "hs",
    ]
    group = by_id["light.pantry_room"]["attributes"]
    assert group["members"] == ["light.orchid_strip", "light.pantry_bulb"]
    assert group["hs_color"] == [240.0, 80.0]
    assert group["rgb_color"] == [255, 120, 0]


def test_template_calls_only_documented_home_assistant_functions():
    env = jinja2.Environment()
    env.filters.update(to_json=json.dumps, from_json=json.loads)
    env.tests["match"] = lambda value, pattern: re.match(pattern, str(value)) is not None
    source = TEMPLATE.read_text(encoding="utf-8")
    parsed = env.parse(source)
    assert meta.find_undeclared_variables(parsed) <= HA_GLOBALS | JINJA_GLOBALS
    filters = set(re.findall(r"\|\s*([a-z_]+)", source))
    assert filters <= {"to_json", "from_json", "sort", "select", "first", "list"}
