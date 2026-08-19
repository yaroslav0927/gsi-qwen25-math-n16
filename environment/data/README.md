# Staged data directory

`MANIFEST.json` and `url_manifest.md` define the required immutable public assets.
Run `prepare_assets.py` before the final Harbor build. A production build must contain
`ASSET_LOCK.json`, all three model directories, and the three normalized JSONL files.
