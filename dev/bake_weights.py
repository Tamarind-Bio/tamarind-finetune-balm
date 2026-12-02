"""Download the three Hugging Face repos BALM needs into one hub cache at pinned revisions and verify the big files' sha256.

Run at image build time (network available); the run has no network. After this, `AutoModel.from_pretrained("<repo id>")` and
`hf_hub_download(repo_id, "pytorch_model.bin")` resolve from the cache with HF_HUB_OFFLINE=1.

snapshot_download with a commit hash writes snapshots/<hash> but NOT refs/main, and offline lookups of "main" go through refs/main,
so this writes it. (Pinned revision and refs/main therefore name the same commit.)

usage: bake_weights.py CACHE_DIR [--only REPO_ID ...]
"""

import hashlib
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

# repo id as the BALM config names it, pinned revision, files to fetch, sha256 of the large files (the LFS oids HF publishes)
REPOS = [
    {
        "repo": "BALM/bdb-cleaned-r-esm-lokr-chemberta-loha-cosinemse",
        "revision": "3909a3f47743cb57e2181ba38cef9004001fee39",
        "patterns": ["pytorch_model.bin"],
        "sha256": {"pytorch_model.bin": "df587b3ca18a5d7d5cc80c933a99095352cc6cb2e1743783e49d01d40378638c"},
    },
    {
        "repo": "facebook/esm2_t30_150M_UR50D",  # now redirects to biohub/esm2_t30_150M_UR50D; the config still names facebook/
        "revision": "a695f6045e2e32885fa60af20c13cb35398ce30c",
        "patterns": ["config.json", "model.safetensors", "special_tokens_map.json", "tokenizer_config.json", "vocab.txt"],
        "sha256": {"model.safetensors": "c3f1da8aea53bddd32c246c86168c23b9fd72341fb9db9a94436f855f5053566"},
    },
    {
        "repo": "DeepChem/ChemBERTa-77M-MTR",
        "revision": "66b895cab8adebea0cb59a8effa66b2020f204ca",
        "patterns": ["config.json", "pytorch_model.bin", "added_tokens.json", "merges.txt", "special_tokens_map.json",
                     "tokenizer.json", "tokenizer_config.json", "vocab.json"],
        "sha256": {"pytorch_model.bin": "7882205587d3985c07e425632d0e57ba0fc2fc778e3b47aab02aef9b7961407f"},
    },
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str]) -> int:
    cache = Path(argv[0])
    only = set(argv[argv.index("--only") + 1:]) if "--only" in argv else None
    for item in REPOS:
        if only and item["repo"] not in only:
            continue
        snapshot = Path(snapshot_download(item["repo"], revision=item["revision"], cache_dir=cache, allow_patterns=item["patterns"]))
        for name, expected in item["sha256"].items():
            actual = sha256(snapshot / name)
            if actual != expected:
                raise SystemExit(f"{item['repo']}/{name}: sha256 {actual} != {expected}")
        for name in item["patterns"]:
            if not (snapshot / name).exists():
                raise SystemExit(f"{item['repo']}: {name} missing from the snapshot")
        refs = cache / ("models--" + item["repo"].replace("/", "--")) / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / "main").write_text(item["revision"])
        print(f"baked {item['repo']} @ {item['revision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
