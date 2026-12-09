"""Fetch only the chosen feeder's referenced DSS and annual CSV files from OEDI."""
from __future__ import annotations

import concurrent.futures
import hashlib
import os
import posixpath
import re
import shutil
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

from .common import paths, read_json, sha256, write_json

BUCKET = "https://oedi-data-lake.s3.amazonaws.com/"


def references(text):
    refs = []
    for line in text.splitlines():
        line = line.split("!", 1)[0].strip()
        match = re.match(r'(?i)(?:redirect|compile|buscoords)\s+["\[]?([^"\]\s]+)', line)
        if match:
            refs.append(match[1])
        refs.extend(m[1] or m[2] for m in re.finditer(r'(?i)\bfile\s*=\s*(?:"([^"]+)"|([^\s,)]+))', line))
    return refs


def dependency_key(parent, reference):
    key = posixpath.normpath(posixpath.join(posixpath.dirname(parent), reference))
    if key.startswith("../") or key.startswith("/") or ":" in key:
        raise ValueError(f"Reference escapes source prefix: {reference}")
    return key


def download(config, include_profiles=True):
    raw, _ = paths(config)
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = raw / "manifest.json"
    old = read_json(manifest_path) if manifest_path.exists() else {}
    if old and old["source_prefix"] != config["source_prefix"]:
        raise ValueError("Existing source prefix differs; use a different data directory")
    if not include_profiles and old and old.get("includes_profiles", True):
        return verify(config)
    files = {}
    local = threading.local()
    sessions = []
    cache = Path(config["shared_cache_dir"]) if config.get("shared_cache_dir") else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    def fetch(key):
        if config.get("deadline_epoch") and time.time() >= config["deadline_epoch"]:
            raise TimeoutError("Dataset acquisition deadline reached")
        destination = raw / key
        previous = old.get("files", {}).get(key)
        if not (previous and destination.is_file() and sha256(destination) == previous["sha256"]):
            destination.parent.mkdir(parents=True, exist_ok=True)
            cache_key = hashlib.sha256((config["source_prefix"] + key).encode()).hexdigest()
            cached = cache / cache_key if cache else None
            metadata = cache / (cache_key + ".json") if cache else None
            if cached and cached.exists() and metadata.exists():
                record = read_json(metadata)
                if sha256(cached) == record["sha256"]:
                    temporary = destination.with_suffix(destination.suffix + ".part")
                    temporary.unlink(missing_ok=True)
                    try:
                        temporary.hardlink_to(cached)
                    except OSError:
                        shutil.copyfile(cached, temporary)
                    temporary.replace(destination)
                    return key, record
            url = BUCKET + urllib.parse.quote(config["source_prefix"] + key, safe="/")
            attempts = 8
            for attempt in range(attempts):
                if config.get("minimum_free_bytes", 0) > shutil.disk_usage(raw).free:
                    raise OSError("Dataset disk-space reserve reached")
                if config.get("deadline_epoch") and time.time() >= config["deadline_epoch"]:
                    raise TimeoutError("Dataset acquisition deadline reached")
                try:
                    if config.get("reuse_http_connections", False):
                        import requests
                        if not hasattr(local, "session"):
                            local.session = requests.Session()
                            sessions.append(local.session)
                        # The transatlantic path to S3 is lossy: some TCP connections
                        # trickle at ~10 KB/s while fresh ones run at >1 MB/s. Enforce a
                        # total per-file budget and retry stragglers on a new connection.
                        started = time.monotonic()
                        with local.session.get(url, timeout=(10, 15), stream=True) as response:
                            response.raise_for_status()
                            size = int(response.headers.get("Content-Length") or 0)
                            budget = 8 + size / 150_000
                            chunks = []
                            for chunk in response.iter_content(chunk_size=65536):
                                chunks.append(chunk)
                                if time.monotonic() - started > budget:
                                    break
                            content = b"".join(chunks)
                        if time.monotonic() - started > budget or (size and len(content) != size):
                            # Drop the pooled (slow) connection so the retry opens a new one.
                            local.session.close()
                            sessions.remove(local.session)
                            del local.session
                            raise TimeoutError(f"Slow transfer abandoned after {budget:.0f}s: {key}")
                    else:
                        with urllib.request.urlopen(url, timeout=60) as response:
                            content = response.read()
                    temporary = destination.with_suffix(destination.suffix + ".part")
                    temporary.write_bytes(content)
                    temporary.replace(destination)
                    if cached:
                        # Atomic replacement also repairs a corrupt cache entry.
                        cached_part = cached.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
                        cached_part.unlink(missing_ok=True)
                        try:
                            cached_part.hardlink_to(destination)
                        except OSError:
                            shutil.copyfile(destination, cached_part)
                        cached_part.replace(cached)
                        record = {"bytes": destination.stat().st_size, "sha256": sha256(destination)}
                        write_json(metadata, record)
                    break
                except OSError:
                    if attempt == attempts - 1:
                        raise
                    time.sleep(min(attempt + 1, 3))
        return key, {"bytes": destination.stat().st_size, "sha256": sha256(destination)}

    pending = {config["master_key"]}
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=config.get("download_workers", 6)) as pool:
            while pending:
                batch = sorted(pending - files.keys())
                if not batch:
                    break
                pending = set()
                for key, record in pool.map(fetch, batch):
                    files[key] = record
                    if key.lower().endswith(".dss"):
                        pending.update(dependency_key(key, ref) for ref in references((raw / key).read_text())
                                       if include_profiles or ref.lower().endswith(".dss"))
                write_json(manifest_path, {"source_prefix": config["source_prefix"],
                                          "master_key": config["master_key"], "includes_profiles": include_profiles,
                                          "files": files})
                print(f"Downloaded/verified {len(files)} source files", flush=True)
    finally:
        for session in sessions:
            session.close()
    return read_json(manifest_path)


def verify(config):
    raw, _ = paths(config)
    manifest = read_json(raw / "manifest.json")
    if not manifest.get("includes_profiles", True):
        raise ValueError("Only topology files are downloaded; run the full download stage before preparation")
    if manifest["master_key"] != config["master_key"] or manifest["source_prefix"] != config["source_prefix"]:
        raise ValueError("Configuration does not match downloaded source")
    for key, record in manifest["files"].items():
        if sha256(raw / key) != record["sha256"]:
            raise ValueError(f"Source checksum mismatch: {key}")
    return manifest
