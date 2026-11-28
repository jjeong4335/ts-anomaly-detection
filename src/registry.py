"""Tiny file-based model registry.

models/registry/v001/  model.joblib + meta.json
models/registry/LATEST  -> "v001"
Each version stores the fitted scaler/models, the alarm sigma per model,
and why the version was created (initial training, recalibration, ...).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1] / "models" / "registry"


def _versions() -> list[str]:
    if not ROOT.exists():
        return []
    return sorted(p.name for p in ROOT.iterdir() if p.is_dir() and p.name.startswith("v"))


def save_version(bundle: dict, sigma: dict, reason: str, extra: dict | None = None,
                 parent: str | None = None) -> str:
    ROOT.mkdir(parents=True, exist_ok=True)
    name = f"v{len(_versions()) + 1:03d}"
    d = ROOT / name
    d.mkdir()
    joblib.dump(bundle, d / "model.joblib")
    meta = {"version": name, "parent": parent, "reason": reason,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sigma": {k: round(float(v), 4) for k, v in sigma.items()}, **(extra or {})}
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    (ROOT / "LATEST").write_text(name)
    return name


def load(version: str | None = None) -> tuple[dict, dict]:
    version = version or (ROOT / "LATEST").read_text().strip()
    d = ROOT / version
    return joblib.load(d / "model.joblib"), json.loads((d / "meta.json").read_text())


def history() -> list[dict]:
    return [json.loads((ROOT / v / "meta.json").read_text()) for v in _versions()]


def reset():
    import shutil
    shutil.rmtree(ROOT, ignore_errors=True)
