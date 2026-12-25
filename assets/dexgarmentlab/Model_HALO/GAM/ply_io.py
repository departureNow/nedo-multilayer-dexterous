"""Minimal PLY vertex reader used by GAM inference.

The production checkpoint contains a small Open3D-authored binary PLY.  GAM
only needs its XYZ vertex array, so importing the full Open3D visualization
stack is unnecessary and makes headless simulation environments brittle.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


_PLY_DTYPES = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4",
    "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}


def read_ply_xyz(path: str | Path) -> np.ndarray:
    """Read the XYZ vertex properties from an ASCII or binary PLY file."""
    path = Path(path)
    with path.open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError(f"not a PLY file: {path}")
        file_format = None
        vertex_count = None
        current_element = None
        vertex_properties: list[tuple[str, str]] = []
        while True:
            raw = stream.readline()
            if not raw:
                raise ValueError(f"PLY header has no end_header: {path}")
            fields = raw.decode("ascii").strip().split()
            if not fields or fields[0] in {"comment", "obj_info"}:
                continue
            if fields[0] == "format":
                file_format = fields[1]
            elif fields[0] == "element":
                current_element = fields[1]
                if current_element == "vertex":
                    vertex_count = int(fields[2])
            elif fields[0] == "property" and current_element == "vertex":
                if fields[1] == "list":
                    raise ValueError("list-valued vertex properties unsupported")
                vertex_properties.append((fields[2], fields[1]))
            elif fields[0] == "end_header":
                break

        if file_format is None or vertex_count is None:
            raise ValueError(f"PLY is missing format or vertex count: {path}")
        names = [name for name, _ in vertex_properties]
        if not {"x", "y", "z"}.issubset(names):
            raise ValueError(f"PLY has no XYZ vertex properties: {path}")

        if file_format == "ascii":
            rows = [
                stream.readline().decode("ascii").split()
                for _ in range(vertex_count)
            ]
            values = np.asarray(rows, dtype=np.float64)
            points = values[:, [names.index(axis) for axis in "xyz"]]
        elif file_format in {"binary_little_endian", "binary_big_endian"}:
            endian = "<" if file_format == "binary_little_endian" else ">"
            try:
                dtype = np.dtype([
                    (name, endian + _PLY_DTYPES[property_type])
                    for name, property_type in vertex_properties
                ])
            except KeyError as error:
                raise ValueError(f"unsupported PLY property type: {error.args[0]}")
            vertices = np.fromfile(stream, dtype=dtype, count=vertex_count)
            if len(vertices) != vertex_count:
                raise ValueError(
                    f"truncated PLY vertices: expected {vertex_count}, "
                    f"read {len(vertices)}"
                )
            points = np.column_stack([
                vertices[axis].astype(np.float64, copy=False)
                for axis in "xyz"
            ])
        else:
            raise ValueError(f"unsupported PLY format: {file_format}")

    if not np.isfinite(points).all():
        raise ValueError(f"PLY contains non-finite XYZ values: {path}")
    return points
