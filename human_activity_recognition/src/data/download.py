"""Download the five HMDB51 classes used in this project.

The Hugging Face archive holds all 51 classes (4.2 GB). ZIP files have an index, so
the needed members are read over HTTP range requests and only ~340 MB is transferred.

Usage:  python -m src.data.download
"""
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfFileSystem, hf_hub_download

from src.utils.config import load_config


def _extract_member(archive: zipfile.ZipFile, member: zipfile.ZipInfo, target: Path) -> None:
    """Write one member to an explicit target path (archive paths are never trusted)."""
    if target.exists() and target.stat().st_size == member.file_size:
        return
    tmp = target.with_suffix(".part")
    tmp.write_bytes(archive.read(member))     # read() also verifies the CRC
    tmp.replace(target)


def _download_class(cfg: dict, cls: str) -> int:
    """Fetch one class over its own connection. The archive lists each clip twice; keep one."""
    folder = cfg["paths"]["raw"] / "videos" / cls
    folder.mkdir(parents=True, exist_ok=True)
    url = f"datasets/{cfg['dataset']['video_repo']}/{cfg['dataset']['video_archive']}"
    with HfFileSystem().open(url, "rb", block_size=8 * 2**20) as f, zipfile.ZipFile(f) as z:
        members = {}
        for m in z.infolist():
            name = Path(m.filename).name
            if m.filename.startswith(f"{cls}/") and name.endswith(".avi") and not name.startswith("._"):
                members.setdefault(name, m)
        for name, m in sorted(members.items(), key=lambda kv: kv[1].header_offset):
            _extract_member(z, m, folder / name)
    return len(members)


def download_videos(cfg: dict) -> None:
    """Classes are independent, so they are downloaded concurrently."""
    with ThreadPoolExecutor(len(cfg["classes"])) as pool:
        counts = pool.map(lambda c: _download_class(cfg, c), cfg["classes"])
        for cls, n in zip(cfg["classes"], counts):
            print(f"{cls}: {n} clips")


def download_splits(cfg: dict) -> None:
    """Fetch the metadata CSVs and the official split files (used to cross-check them)."""
    raw, ds = cfg["paths"]["raw"], cfg["dataset"]
    for name in ("metadata_train.csv", "metadata_test.csv"):
        hf_hub_download(ds["split_repo"], name, repo_type="dataset", local_dir=raw / "splits")
    path = hf_hub_download(ds["video_repo"], ds["official_splits_archive"],
                           repo_type="dataset", local_dir=raw / "splits")
    out = raw / "splits" / "official"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for m in z.infolist():
            if m.filename.endswith(".txt"):
                _extract_member(z, m, out / Path(m.filename).name)


if __name__ == "__main__":
    config = load_config()
    download_splits(config)
    download_videos(config)
