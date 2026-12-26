"""Day 7, part 1: describe a typed Python function to a model as JSON schema, and check what comes back.

The signature gives names, types and which arguments are required; a Google-style docstring gives the
descriptions. Unsupported types raise at registration time instead of being guessed.
"""

from __future__ import annotations

import inspect
import re
import types
from typing import Any, Callable, Literal, Union, get_args, get_origin, get_type_hints

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}
_ACCEPTS = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def type_schema(annotation: Any) -> dict:
    """Schema for one annotation: str, int, float, bool, list[X], dict, Literal[...] and X | None."""
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (Union, types.UnionType) and len(args) == 2 and type(None) in args:
        return type_schema(next(a for a in args if a is not type(None)))
    if origin is Literal and len({type(a) for a in args}) == 1 and type(args[0]) in _JSON_TYPES:
        return {"type": _JSON_TYPES[type(args[0])], "enum": list(args)}
    kind = _JSON_TYPES.get(origin or annotation)
    if kind is None:
        raise TypeError(f"unsupported parameter type: {annotation!r}")
    if origin is list:
        return {"type": kind, "items": type_schema(args[0])}
    return {"type": kind}


def parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """The first paragraph of a docstring, plus the descriptions listed under ``Args:``."""
    before, _, after = ("\n" + inspect.cleandoc(doc or "")).partition("\nArgs:\n")
    summary = " ".join(before.strip().split("\n\n")[0].split())
    section = re.split(r"\n(?=\S)", after)[0]  # stop at the next section, such as "Returns:"
    entries = re.findall(r"^( +)(\w+)[^:\n]*:(.*(?:\n\1 +.*)*)", section, re.MULTILINE)  # deeper lines continue
    return summary, {name: " ".join(text.split()) for _, name, text in entries}


def function_schema(function: Callable, name: str | None = None, description: str | None = None) -> dict:
    """``{"name", "description", "parameters"}`` for a function whose parameters are all annotated."""
    name = name or function.__name__
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise ValueError(f"invalid tool name '{name}': use up to 64 letters, digits, _ or -")
    summary, docs = parse_docstring(function.__doc__)
    hints = get_type_hints(function)
    properties, required = {}, []
    for param in inspect.signature(function).parameters.values():
        if param.kind not in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
            raise TypeError(f"{name}: parameter '{param.name}' cannot be passed by name")
        if param.name not in hints:
            raise TypeError(f"{name}: parameter '{param.name}' needs a type annotation")
        properties[param.name] = type_schema(hints[param.name])
        if param.name in docs:
            properties[param.name]["description"] = docs[param.name]
        if param.default is param.empty:
            required.append(param.name)
    parameters = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    return {"name": name, "description": description or summary, "parameters": parameters}


def check_value(value: Any, schema: dict, where: str) -> None:
    """Raise ValueError unless a value decoded from JSON fits the schema made by ``type_schema``."""
    kind = schema["type"]
    if not isinstance(value, _ACCEPTS[kind]) or (isinstance(value, bool) and kind != "boolean"):
        raise ValueError(f"{where} must be of type {kind}, got {value!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{where} must be one of {schema['enum']}, got {value!r}")
    for index, item in enumerate(value if "items" in schema else []):
        check_value(item, schema["items"], f"{where}[{index}]")
