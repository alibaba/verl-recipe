# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Content-addressed node cache with one downloader and verified publication."""

import hashlib
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

import httpx
from filelock import FileLock
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .state import atomic_json, digest, sync_dir


class ModelFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    uri: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    size: int = Field(ge=0)

    @field_validator("path")
    @classmethod
    def safe_path(cls, value):
        path = PurePosixPath(value)
        if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in value or str(path) != value:
            raise ValueError("Model paths must be normalized relative POSIX paths")
        if path.parts[0] == ".complete.json":
            raise ValueError("Reserved cache marker path")
        return value


class ModelManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: int = Field(default=1, ge=1, le=1)
    model_id: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    files: list[ModelFile] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_paths(self):
        paths = [item.path for item in self.files]
        if len(paths) != len(set(paths)):
            raise ValueError("Duplicate model paths")
        for path in paths:
            if any(str(parent) in paths for parent in PurePosixPath(path).parents if str(parent) != "."):
                raise ValueError("Model file overlaps a directory")
        return self

    @property
    def key(self):
        return digest(self.model_dump())


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class RefreshingOSSProvider:
    """Keep the complete credential chain refreshable, including an optional second role."""

    def __init__(self):
        from alibabacloud_credentials.client import Client
        from alibabacloud_credentials.provider import DefaultCredentialsProvider, RamRoleArnCredentialsProvider

        provider = DefaultCredentialsProvider()
        if role := os.getenv("RECOVERABLE_RL_OSS_ROLE_ARN"):
            provider = RamRoleArnCredentialsProvider(
                credentials_provider=provider, role_arn=role, role_session_name="recoverable-rl-model-cache"
            )
        self.client = Client(provider=provider)

    def get_credentials(self):
        from oss2.credentials import Credentials

        current = self.client.get_credential()
        return Credentials(current.access_key_id, current.access_key_secret, current.security_token or "")


@lru_cache(maxsize=1)
def oss_credentials_provider():
    return RefreshingOSSProvider()


def fetch_file(uri: str, destination: Path) -> None:
    parsed = urlparse(uri)
    if parsed.scheme in ("", "file"):
        if parsed.netloc:
            raise ValueError("Remote file authorities are unsupported")
        shutil.copyfile(unquote(parsed.path), destination)
    elif parsed.scheme == "https":
        with httpx.stream("GET", uri, follow_redirects=True, timeout=60) as response:
            response.raise_for_status()
            with destination.open("wb") as stream:
                for chunk in response.iter_bytes():
                    stream.write(chunk)
    elif parsed.scheme == "oss":
        import oss2

        endpoint = os.environ["RECOVERABLE_RL_OSS_ENDPOINT"]
        if not endpoint.startswith("https://"):
            raise ValueError("OSS endpoint must use HTTPS")
        bucket = oss2.Bucket(oss2.ProviderAuth(oss_credentials_provider()), endpoint, parsed.netloc)
        bucket.get_object_to_file(unquote(parsed.path.lstrip("/")), str(destination))
    else:
        raise ValueError(f"Unsupported model source scheme: {parsed.scheme}")


class ModelCache:
    def __init__(self, root: str | Path, workers: int = 4, lock_timeout: float = 1800):
        if workers <= 0 or lock_timeout <= 0:
            raise ValueError("Cache worker count and lock timeout must be positive")
        self.root, self.workers, self.lock_timeout = Path(root), workers, lock_timeout
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def verify(path: Path, manifest: ModelManifest) -> bool:
        try:
            if json.loads((path / ".complete.json").read_bytes()) != manifest.model_dump():
                return False
            return all(
                not (path / item.path).is_symlink()
                and (path / item.path).stat().st_size == item.size
                and file_sha256(path / item.path) == item.sha256
                for item in manifest.files
            )
        except (OSError, ValueError):
            return False

    def stage(self, manifest: ModelManifest, fetch=fetch_file) -> Path:
        target = self.root / manifest.key
        started = time.monotonic()
        with FileLock(str(target) + ".lock", timeout=self.lock_timeout):
            if self.verify(target, manifest):
                return target
            # A corrupt published entry may be used by another process. Never mutate it in place.
            if target.exists():
                raise ValueError(f"Corrupt model cache entry requires quarantine: {target}")
            staging = Path(tempfile.mkdtemp(prefix=f".{manifest.key}-", dir=self.root))
            try:

                def download(item):
                    output = staging / item.path
                    output.parent.mkdir(parents=True, exist_ok=True)
                    fetch(item.uri, output)
                    if output.stat().st_size != item.size or file_sha256(output) != item.sha256:
                        raise ValueError(f"Model integrity check failed: {item.path}")
                    with output.open("rb") as stream:
                        os.fsync(stream.fileno())

                with ThreadPoolExecutor(max_workers=self.workers) as pool:
                    list(pool.map(download, manifest.files))
                atomic_json(staging / ".complete.json", manifest.model_dump())
                for directory, _, _ in os.walk(staging, topdown=False):
                    sync_dir(Path(directory))
                os.rename(staging, target)
                sync_dir(self.root)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
        import logging

        logging.getLogger(__name__).info("model_staged key=%s seconds=%.3f", manifest.key, time.monotonic() - started)
        return target
