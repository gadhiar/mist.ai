"""Convert the Home Assistant export (`home_template.jinja`) into the eval's home inventory.

Raj renders `home_template.jinja` in Home Assistant's Developer Tools template editor and saves
the JSON it shows (host step H3); no script here reads Home Assistant or its token. `home
import` validates that `mist-ha-export/1` document and writes the `HOME` shape `schema.py`
defines: the area ids and a flat entity list, each entity with its id, name, domain, area,
state and the attributes a gold or a decline case reads.

Area ids are taken from the area names (`Living Room` -> `living_room`), not from Home
Assistant's own area ids, because the fixture world shows an area as `area_name(area_id)` and
MIST's lights catalog resolves a spoken target against that name. Home Assistant keeps an area's
first id after a rename, so its id may no longer say what the user calls the room.

Attributes are renamed to the keys the fixture world writes: a light's `brightness` (0 to 255)
becomes `brightness_pct`, `color_temp_kelvin` becomes `kelvin`, and a light group's member list
`entity_id` becomes `members`. Every other kept attribute passes through.

Privacy: the export names Raj's rooms and devices, so errors name the field path only and the
summary prints counts.

Usage:
    python -m scripts.realistic_eval.home import <export.json> --out <home-state.json>

Exit codes: 0 written; 2 bad argument or a bad export, with the field path on stderr.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence

from .schema import HOME, RecordFileError, read_json, write_json

EXPORT_SCHEMA = "mist-ha-export/1"

_ENTITY_ID = re.compile(r"[a-z_]+\.[a-z0-9_]+")
_DOMAIN = re.compile(r"[a-z_]+")
_AREA_ID = re.compile(r"[a-z0-9_]{1,64}")
_RENAMED = {
    "light": {"color_temp_kelvin": "kelvin", "entity_id": "members"},
}


class HomeExportError(ValueError):
    """A bad export; the message is a field path and a problem, never the field's value."""

    def __init__(self, path: str, problem: str) -> None:
        self.path = path
        super().__init__(f"{path or '<export>'}: {problem}")


def _at(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _need(value: Mapping, key: str, path: str) -> object:
    if key not in value:
        raise HomeExportError(_at(path, key), "required")
    return value[key]


def _text(value: object, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HomeExportError(path, "expected a non-empty string")
    return value


def _object(value: object, path: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise HomeExportError(path, "expected an object")
    return value


def _list(value: object, path: str) -> list:
    if not isinstance(value, list):
        raise HomeExportError(path, "expected a list")
    return value


def area_slug(name: str) -> str:
    """The area id an area name gives: lower case, runs of other characters as one `_`."""
    return re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")[:64].strip("_")


def _area_id(area: Mapping, path: str) -> str:
    name = _text(_need(area, "name", path), _at(path, "name"))
    native = _need(area, "area_id", path)
    slug = area_slug(name)
    if _AREA_ID.fullmatch(slug):
        return slug
    # A name with no ASCII letter or digit falls back to Home Assistant's own id.
    if isinstance(native, str) and _AREA_ID.fullmatch(native):
        return native
    raise HomeExportError(_at(path, "name"), "gives no usable area id")


def _attributes(domain: str, raw: object, path: str) -> dict:
    attributes = dict(_object(raw, path))
    out: dict[str, object] = {}
    renamed = _RENAMED.get(domain, {})
    for key, value in attributes.items():
        if value is None:
            continue
        if domain == "light" and key == "brightness":
            if (
                not isinstance(value, int | float)
                or isinstance(value, bool)
                or not 0 <= value <= 255
            ):
                raise HomeExportError(_at(path, key), "expected a number from 0 to 255")
            out["brightness_pct"] = round(value * 100 / 255)
            continue
        out[renamed.get(key, key)] = value
    return out


def _entity(raw: object, domain: str, area: str | None, path: str) -> dict:
    entity = _object(raw, path)
    entity_id = _need(entity, "entity_id", path)
    id_path = _at(path, "entity_id")
    if not isinstance(entity_id, str) or not _ENTITY_ID.fullmatch(entity_id):
        raise HomeExportError(id_path, "not a valid entity id")
    if entity_id.split(".", 1)[0] != domain:
        raise HomeExportError(id_path, "not of the domain it is listed under")
    name = " ".join(_text(_need(entity, "name", path), _at(path, "name")).split())
    state = _need(entity, "state", path)
    if not isinstance(state, str) or not state.strip():
        raise HomeExportError(_at(path, "state"), "expected a non-empty string")
    device = entity.get("device_id")
    if device is not None and not isinstance(device, str):
        raise HomeExportError(_at(path, "device_id"), "expected a string or null")
    attributes = _attributes(domain, entity.get("attributes", {}), _at(path, "attributes"))
    out: dict[str, object] = {
        "entity_id": entity_id,
        "name": name,
        "domain": domain,
        "area": area,
        "state": state,
    }
    if attributes:
        out["attributes"] = attributes
    return out


def _by_domain(raw: object, area: str | None, path: str) -> list[tuple[str, dict]]:
    """The entities of one area (or of no area), with the path each came from."""
    found = []
    for domain, entities in _object(raw, path).items():
        domain_path = _at(path, str(domain))
        if not isinstance(domain, str) or not _DOMAIN.fullmatch(domain):
            raise HomeExportError(domain_path, "not a valid domain")
        for index, entity in enumerate(_list(entities, domain_path)):
            where = f"{domain_path}[{index}]"
            found.append((where, _entity(entity, domain, area, where)))
    return found


def convert_export(export: object) -> dict:
    """Validate a `mist-ha-export/1` document and return the `HOME` inventory it describes.

    Raises:
        HomeExportError: the first problem found, by field path.
    """
    root = _object(export, "")
    if root.get("schema") != EXPORT_SCHEMA:
        raise HomeExportError("schema", f"must be {EXPORT_SCHEMA}")
    areas: list[str] = []
    located: list[tuple[str, dict]] = []
    for index, raw in enumerate(_list(_need(root, "areas", ""), "areas")):
        path = f"areas[{index}]"
        area = _object(raw, path)
        area_id = _area_id(area, path)
        if area_id in areas:
            raise HomeExportError(_at(path, "name"), "two areas give the same area id")
        areas.append(area_id)
        for d_index, device in enumerate(_list(area.get("devices", []), _at(path, "devices"))):
            d_path = f"{_at(path, 'devices')}[{d_index}]"
            device = _object(device, d_path)
            for key in ("device_id", "name"):
                value = device.get(key)
                if value is not None and not isinstance(value, str):
                    raise HomeExportError(_at(d_path, key), "expected a string")
        located.extend(_by_domain(area.get("entities", {}), area_id, _at(path, "entities")))
    located.extend(_by_domain(root.get("unassigned", {}), None, "unassigned"))

    seen: set[str] = set()
    entities = []
    for path, entity in located:
        if entity["entity_id"] in seen:
            raise HomeExportError(_at(path, "entity_id"), "duplicate entity id")
        seen.add(entity["entity_id"])
        entities.append(entity)
    home = {"areas": areas, "entities": entities}
    errors: list[str] = []
    HOME(home, "", errors)
    if errors:
        # Unreachable while the checks above mirror `HOME`; kept so a schema change fails here.
        raise HomeExportError("", "; ".join(errors))
    return home


def summary_line(home: Mapping) -> str:
    """Counts only: areas, entities, and entities per domain."""
    domains = Counter(e["domain"] for e in home["entities"])
    per_domain = ", ".join(f"{d} {domains[d]}" for d in sorted(domains))
    return f"home import: {len(home['areas'])} areas, {len(home['entities'])} entities" + (
        f" ({per_domain})" if per_domain else ""
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.realistic_eval.home", description=__doc__.split("\n\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "import", help="convert a mist-ha-export/1 file to the home inventory"
    )
    run.add_argument("export", help="the JSON the template rendered")
    run.add_argument("--out", required=True, help="where to write the home inventory JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Exit 0 when written, 2 on a bad argument or export."""
    args = _parser().parse_args(argv)
    try:
        home = convert_export(read_json(args.export))
    except (RecordFileError, HomeExportError) as exc:
        print(f"home: {exc}", file=sys.stderr)
        return 2
    write_json(args.out, home)
    print(summary_line(home))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
