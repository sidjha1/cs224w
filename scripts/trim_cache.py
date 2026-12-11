#!/usr/bin/env python3
"""Trim the shared SMART-DS source cache, oldest entries first.

The cache only accelerates later feeders that reuse a profile; finished
feeders are already compacted into replay/. Running workers hold their own
hardlinks, so evicting an entry never breaks a job. Newest entries (recent
prefetches for upcoming feeders) are kept.

    python3 scripts/trim_cache.py --keep-gb 1.5
"""
import argparse
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / "data" / "smartds_source_cache"


def main():
    """Keep the newest cache entries up to --keep-gb and evict the rest (metadata file first)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--keep-gb", type=float, required=True, help="Logical bytes of newest entries to keep")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    entries = []
    for meta in args.cache.glob("*.json"):
        data = args.cache / meta.stem
        if data.is_file():
            stat = data.stat()
            entries.append((meta.stat().st_mtime, stat.st_size, stat.st_nlink, data, meta))
    entries.sort(reverse=True)  # newest first
    keep = args.keep_gb * 1024**3
    kept = freed = evicted = 0
    for _, size, links, data, meta in entries:
        if kept + size <= keep:
            kept += size
            continue
        if not args.dry_run:
            meta.unlink(missing_ok=True)  # remove metadata first: fetch needs both
            data.unlink(missing_ok=True)
        evicted += 1
        freed += size if links == 1 else 0  # shared hardlinks free nothing
    print(f"{'would evict' if args.dry_run else 'evicted'} {evicted} of {len(entries)} entries; "
          f"kept {kept / 1e9:.2f} GB; frees ~{freed / 1e9:.2f} GB on disk")


if __name__ == "__main__":
    main()
