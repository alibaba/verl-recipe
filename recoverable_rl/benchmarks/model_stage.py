# Copyright 2026 Alibaba Group Holding Limited. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Report measured cold/hot asset staging, separately from GPU loading and scheduling."""

import argparse
import json
import tempfile
import time
from pathlib import Path

from recoverable_rl.model_cache import ModelCache, ModelManifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-parent", type=Path, required=True)
    args = parser.parse_args()
    manifest = ModelManifest.model_validate_json(args.manifest.read_text())
    with tempfile.TemporaryDirectory(prefix="benchmark-", dir=args.cache_parent) as directory:
        cache = ModelCache(directory)
        result = {"manifest_key": manifest.key, "bytes": sum(item.size for item in manifest.files)}
        for phase in ("cold_stage_seconds", "hot_verified_stage_seconds"):
            start = time.monotonic()
            cache.stage(manifest)
            result[phase] = time.monotonic() - start
        result["gpu_load_tested"] = False
        print(json.dumps(result))


if __name__ == "__main__":
    main()
