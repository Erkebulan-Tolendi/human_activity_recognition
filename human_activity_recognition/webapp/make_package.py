"""Collects everything the website needs in one ZIP file for another computer or a server.

    .venv/bin/python webapp/make_package.py        ->  HUMAN_AI_app.zip in the project folder

It contains the code, the built site, the selected network and the result tables. It does not contain
the dataset, the other trained models or uploaded videos.
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.predict import available_networks, default_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402

SKIP = {"node_modules", ".certs", "__pycache__", ".DS_Store"}
FILES = ["start.sh", "start.command", "share.command", "start.bat", "requirements.txt", "README.md", "data/README.md",
         "data/processed/metadata.csv", "data/processed/flow_features.csv"]


def main() -> None:
    cfg = load_config()
    run = available_networks(cfg)[default_model(cfg)]
    checkpoint = cfg["paths"]["checkpoints"] / f"{run}_seed{cfg['training']['final_seeds'][0]}.pt"
    paths = [ROOT / f for f in FILES] + [checkpoint]
    for folder in ("src", "configs", "webapp"):
        paths += [p for p in sorted((ROOT / folder).rglob("*")) if p.is_file() and not SKIP & set(p.parts)]
    results = cfg["paths"]["results"]
    paths += [*sorted(results.glob("*.csv")), *sorted(results.glob("*.json")), *sorted((results / "dl_networks").glob("*.json"))]
    missing = [str(p.relative_to(ROOT)) for p in paths if not p.exists()]
    if missing or not (ROOT / "webapp/frontend/dist/index.html").exists():
        sys.exit(f"Missing files: {', '.join(missing) or 'webapp/frontend/dist (start the app once to build it)'}")
    target = ROOT / "HUMAN_AI_app.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in paths:
            z.write(p, Path("HUMAN_AI") / p.relative_to(ROOT))
        # Docker and Hugging Face Spaces expect these two at the top level
        z.write(ROOT / "webapp/deploy/Dockerfile", "HUMAN_AI/Dockerfile")
        z.write(ROOT / "webapp/deploy/dockerignore", "HUMAN_AI/.dockerignore")
    print(f"{target}\n{len(paths)} files, {target.stat().st_size / 1e6:.0f} MB, model: {run}")


if __name__ == "__main__":
    main()
