"""Small, deliberately narrow readers for the approved static MAZ-537 asset."""

import json
import math
import struct
import zlib

from .policy import require

BASE = "game/assets/models/maz537/"
KEYS = ("paint", "orm", "instruments")
IMAGES = {k: f"maz537_{k}.png" for k in KEYS}
ASSETS = {"model": BASE + "maz537.glb", **{k: BASE + n for k, n in IMAGES.items()}}
MB = 1024**2
LIMITS = {k: (48 if k == "model" else 8) * MB for k in ASSETS}


def unique(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), "duplicate key")
    return result


def decode(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique)


def png(raw):
    require(len(raw) <= 8 * MB and raw[:8] == b"\x89PNG\r\n\x1a\n", "png")
    pos = 8
    stream = zlib.decompressobj()
    length = 0
    size = None
    for _ in range(512):
        n, kind = struct.unpack_from(">I4s", raw, pos)
        require(n <= len(raw) - pos - 12, "truncated png")
        data = raw[pos + 8 : pos + 8 + n]
        require(
            zlib.crc32(kind + data) == struct.unpack_from(">I", raw, pos + 8 + n)[0],
            "crc",
        )
        pos += 12 + n
        if size is None:
            require(kind == b"IHDR" and n == 13, "header")
            w, h, depth, color, compress, filtering, interlace = struct.unpack(
                ">IIBBBBB", data
            )
            require(
                0 < w <= 2048
                and 0 < h <= 2048
                and (depth, color, compress, filtering, interlace) == (8, 2, 0, 0, 0),
                "image bounds",
            )
            size = h * (1 + w * 3)
        elif kind == b"IDAT":
            length += len(stream.decompress(data, size - length + 1))
            require(length <= size and not stream.unused_data, "decode limit")
        else:
            require(
                kind == b"IEND"
                and not n
                and pos == len(raw)
                and length == size
                and stream.eof,
                "chunks",
            )
            return [w, h]
    raise ValueError("chunk limit")


def number(v, cap):
    require(type(v) is int and 0 <= v < cap, "index")
    return v


def glb(raw):
    require(28 <= len(raw) <= LIMITS["model"], "model length")
    magic, version, size, n, kind = struct.unpack_from("<4sIIII", raw)
    require(
        magic == b"glTF"
        and version == 2
        and size == len(raw)
        and kind == 0x4E4F534A
        and 0 < n <= MB
        and n % 4 == 0
        and 28 + n < size,
        "GLB 2",
    )
    m = decode(raw[20 : 20 + n])
    length, chunk = struct.unpack_from("<II", raw, 20 + n)
    require(
        chunk == 0x004E4942
        and length == size - 28 - n
        and length % 4 == 0
        and m["buffers"] == [{"byteLength": length}],
        "embedded buffer only",
    )
    require(
        m["asset"]["version"] == "2.0"
        and set(m)
        <= {
            "asset",
            "buffers",
            "scene",
            "scenes",
            "nodes",
            "textures",
            "samplers",
            "images",
            "materials",
            "meshes",
            "accessors",
            "bufferViews",
        },
        "static model",
    )

    def check(v, depth=0, images=False):
        require(depth <= 16, "depth")
        if isinstance(v, dict):
            require(
                not ({"extensions", "__proto__", "prototype", "constructor"} & v.keys())
                and ("uri" not in v or images),
                "remote reference",
            )
            for key, child in v.items():
                check(child, depth + 1, depth == 0 and key == "images")
        elif isinstance(v, list):
            for child in v:
                check(child, depth + 1, images)
        elif type(v) in (float, int):
            require(math.isfinite(v) and abs(v) <= 2**31, "number")

    check(m)
    require(
        len(m["images"]) == 3
        and {v["uri"] for v in m["images"]} == set(IMAGES.values())
        and all(
            v["mimeType"] == "image/png" and set(v) <= {"uri", "name", "mimeType"}
            for v in m["images"]
        ),
        "image allowlist",
    )
    for key, limit in (
        ("textures", 16),
        ("materials", 32),
        ("meshes", 512),
        ("nodes", 1024),
        ("accessors", 4096),
        ("bufferViews", 4096),
    ):
        require(isinstance(m[key], list) and 0 < len(m[key]) <= limit, "count")
    require({number(t["source"], 3) for t in m["textures"]} == {0, 1, 2}, "texture")
    for mat in m["materials"]:
        for scope in (mat, mat.get("pbrMetallicRoughness", {})):
            for key, tex in scope.items():
                if key.endswith("Texture"):
                    number(tex["index"], len(m["textures"]))
    views = m["bufferViews"]
    access = m["accessors"]
    count = 0
    for a in access:
        v = views[number(a["bufferView"], len(views))]
        stride = {
            (5126, "VEC3"): 12,
            (5126, "VEC2"): 8,
            (5123, "VEC4"): 8,
            (5123, "SCALAR"): 2,
        }[(a["componentType"], a["type"])]
        offset = number(v.get("byteOffset", 0), length)
        count += number(a["count"], 1000001)
        require(
            a["count"]
            and count <= 8000000
            and v["buffer"] == 0
            and not v.get("byteStride")
            and not a.get("byteOffset")
            and not a.get("sparse")
            and stride * a["count"] == v["byteLength"]
            and offset % 4 == 0
            and offset + v["byteLength"] <= length,
            "geometry bounds",
        )
    require(
        m["scene"] == 0
        and len(m["scenes"]) == 1
        and sorted(m["scenes"][0]["nodes"]) == list(range(len(m["nodes"]))),
        "flat scene",
    )
    budget = 0
    for node in m["nodes"]:
        require(set(node) <= {"mesh", "name", "rotation", "translation"}, "flat mesh")
        for key, d in (("translation", 3), ("rotation", 4)):
            if key in node:
                require(
                    len(node[key]) == d
                    and all(
                        type(x) in (int, float) and abs(x) < 1e6 for x in node[key]
                    ),
                    "transform",
                )
        primitives = m["meshes"][number(node["mesh"], len(m["meshes"]))]["primitives"]
        require(0 < len(primitives) <= 32, "primitive count")
        for prim in primitives:
            require(prim.get("mode", 4) == 4, "triangles")
            number(prim["material"], len(m["materials"]))
            idx = access[number(prim["indices"], len(access))]
            attrs = {
                k: access[number(v, len(access))] for k, v in prim["attributes"].items()
            }
            shape = {
                "POSITION": "VEC3",
                "NORMAL": "VEC3",
                "TEXCOORD_0": "VEC2",
                "TEXCOORD_1": "VEC2",
                "COLOR_0": "VEC4",
            }
            require(
                idx["type"] == "SCALAR"
                and idx["count"] % 3 == 0
                and {"POSITION", "NORMAL", "TEXCOORD_0"} <= attrs.keys()
                and all(
                    v["type"] == shape[k] and v["count"] == attrs["POSITION"]["count"]
                    for k, v in attrs.items()
                ),
                "attributes",
            )
            budget += idx["count"] + attrs["POSITION"]["count"]
            require(budget <= 10000000, "draw limit")
    return {"nodes": len(m["nodes"]), "meshes": len(m["meshes"]), "format": "GLB 2.0"}
