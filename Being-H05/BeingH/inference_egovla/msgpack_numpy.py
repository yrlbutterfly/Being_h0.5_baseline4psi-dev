from __future__ import annotations

from typing import Any

import msgpack
import numpy as np


def _encode(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"dtype": str(obj.dtype),
            b"shape": obj.shape,
            b"data": obj.tobytes(),
        }
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not msgpack serializable")


def _decode(obj: dict) -> Any:
    if b"__ndarray__" in obj:
        array = np.frombuffer(obj[b"data"], dtype=np.dtype(obj[b"dtype"].decode() if isinstance(obj[b"dtype"], bytes) else obj[b"dtype"]))
        return array.reshape(obj[b"shape"])
    return obj


class Packer:
    def pack(self, obj: Any) -> bytes:
        return msgpack.packb(obj, default=_encode, use_bin_type=True)


def packb(obj: Any) -> bytes:
    return Packer().pack(obj)


def unpackb(data: bytes) -> Any:
    return msgpack.unpackb(data, object_hook=_decode, raw=False)
