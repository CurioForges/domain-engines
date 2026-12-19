"""Translate the public file fields at the Engines host/worker boundary."""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from domains.engines.handler_contracts import (
    FILE, FORWARDED_IMAGE, LLM_IMAGE, MIXTURE_FILE, NULL, PADDLE_FILE,
    SLIDE_IMAGE, SOURCE, TARGET, WAV_TARGET,
)

logger = logging.getLogger(__name__)


def reference(value):
    return {key: value[key] for key in ("owner", "virtual_path")}


async def resolve_input(sdk, value):
    ref = reference(value)
    try:
        return await sdk.get_object(ref["virtual_path"], ref["owner"])
    except Exception as exc:
        logger.error("C4 文件解析失败 %s status=%r data=%r", ref,
                     getattr(exc, "status", None), getattr(exc, "data", None))
        raise


def _archive(path, virtual_path):
    with Path(path).open("rb") as source, open(f"vfs://{virtual_path}", "wb") as destination:
        shutil.copyfileobj(source, destination)


def _stage_native_file(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


class MediaCall(ExitStack):
    """Own worker scratch paths and archive only the files returned by the worker."""

    def __init__(self, sdk):
        super().__init__()
        self.sdk = sdk
        self.targets = {}
        self.archived = {}

    def scratch(self):
        return self.enter_context(TemporaryDirectory(prefix="engines-"))

    def target(self, value, default_suffix=""):
        ref = reference(value)
        suffix = Path(ref["virtual_path"]).suffix or default_suffix
        path = str(Path(self.scratch(), "output" + suffix))
        self.targets[path] = ref
        return path

    async def input(self, value, schema=None):
        schema = schema or {}
        options = schema.get("anyOf", [])
        if NULL in options and value is None:
            return None
        if schema is TARGET or schema is WAV_TARGET:
            return self.target(value, ".wav" if schema is WAV_TARGET else "")
        if schema is FILE:
            return (await resolve_input(self.sdk, value))["physical_path"]
        if schema is MIXTURE_FILE or schema is PADDLE_FILE:
            meta = await resolve_input(self.sdk, value)
            # ClearVoice dispatches WAV vs list input by suffix; PaddleX dispatches image/PDF.
            suffix = ".wav" if schema is MIXTURE_FILE else Path(meta["virtual_path"]).suffix
            path = str(Path(self.scratch(), "input" + suffix))
            await asyncio.to_thread(_stage_native_file, meta["physical_path"], path)
            return path
        if any(schema is shape for shape in (SOURCE, SLIDE_IMAGE, FORWARDED_IMAGE, LLM_IMAGE)):
            if isinstance(value, str):
                return value
            if schema is FORWARDED_IMAGE:
                return reference(value)
            path = (await resolve_input(self.sdk, value))["physical_path"]
            if schema is LLM_IMAGE:
                return {"$engine_data": "llm-image", "version": 1, "path": path}
            return path
        if isinstance(value, dict) and "$engine_data" in value:
            # The reserved payload may also appear inside schema-opaque engine values.
            if ("path" in value or value["$engine_data"] not in ("image", "numpy", "torch")
                    or not all(isinstance(value.get(key), str) and value[key] for key in FILE["required"])):
                raise ValueError("$engine_data 文件须使用 C4 对象字段")
            path = (await resolve_input(self.sdk, value))["physical_path"]
            return {key: value[key] for key in ("$engine_data", "version", "dtype", "shape")
                    if key in value} | {"path": path}
        if FILE in options:
            return await self.input(value, FILE)
        if len(options) == 2 and NULL in options:
            return await self.input(value, next(s for s in options if s is not NULL))
        if isinstance(value, dict):
            props = schema.get("properties", {})
            default = schema.get("additionalProperties")
            return {key: await self.input(item, props.get(key, default)) for key, item in value.items()}
        if isinstance(value, list):
            prefix = schema.get("prefixItems", [])
            return [await self.input(item, prefix[i] if i < len(prefix) else schema.get("items"))
                    for i, item in enumerate(value)]
        return value

    async def archive(self, path, *, failed=False):
        if path in self.archived:
            return self.archived[path]
        ref = self.targets.get(path)
        if failed:
            return ref  # Failed compression reports the requested destination.
        if ref is None:
            ref = {"owner": self.sdk.domain,
                   "virtual_path": f"artifacts/{uuid4().hex}/{Path(path).name}"}
        work = asyncio.create_task(asyncio.to_thread(_archive, path, ref["virtual_path"]))
        try:
            await asyncio.shield(work)
        except asyncio.CancelledError:
            await work
            raise
        meta = await self.sdk.get_object(ref["virtual_path"])
        published = {key: meta[key] for key in ("owner", "virtual_path", "size", "file_type")}
        self.archived[path] = published
        return published

    async def result(self, value, schema=None, *, failed=False):
        schema = schema or {}
        if schema is FILE or (schema.get("anyOf") == [FILE, NULL] and value is not None):
            return await self.archive(value, failed=failed)
        if isinstance(value, dict):
            if "$engine_data" in value:
                path = value["path"]
                ref = await self.archive(path)
                Path(path).unlink(missing_ok=True)
                return {key: item for key, item in value.items() if key != "path"} | ref
            props = schema.get("properties", {})
            default = schema.get("additionalProperties")
            return {key: await self.result(item, props.get(key, default),
                                           failed=value.get("ok") is False)
                    for key, item in value.items()}
        if isinstance(value, list):
            return [await self.result(item, schema.get("items")) for item in value]
        return value
