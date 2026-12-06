"""Run in Marvelous Designer after recording the garment simulation."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

try:
    import ApiTypes as api_types
except ImportError:
    import cloApiTypes as api_types
import export_api
import utility_api


def notify(message):
    print(message)
    if hasattr(utility_api, "DisplayMessageBoxW"):
        utility_api.DisplayMessageBoxW(message)


def main():
    bridge = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "Sublayer" / "md_bridge"
    bridge.mkdir(parents=True, exist_ok=True)
    project_path = utility_api.GetProjectFilePathW() or ""
    project_name = utility_api.GetProjectNameW() or "Untitled"
    base = Path(project_path).stem if project_path else project_name
    slug = re.sub(r'[<>:"/\\|?*\s\x00-\x1f]+', "_", base).strip("._")[:80] or "md"
    if project_path:
        slug += "_" + hashlib.sha256(os.path.normcase(project_path).encode("utf-8")).hexdigest()[:10]
    destination = bridge / f"{slug}_garment.abc"
    manifest = bridge / "alembic_manifest.json"

    export_alembic = getattr(export_api, "ExportAlembic", None)
    if not callable(export_alembic):
        export_alembic = getattr(export_api, "ExportAlembicW", None)
    if not callable(export_alembic):
        notify(
            "This Marvelous Designer version does not expose Alembic export to Python.\n\n"
            "Export the recorded animation using File > Export > Alembic (Ogawa). "
            "Choose millimetres, Thin, and disable Include Avatar Shape. "
            "Keep the same weld settings as the rest garment.\n\n"
            f"Save to:\n{destination}\n\n"
            "Then click Refresh under Pull Garment in Sublayer."
        )
        return

    options = api_types.ImportExportOption()
    options.bExportGarment = True
    options.bExportAvatar = False
    # Older bindings use bExportAvatar alone to exclude the avatar.
    if hasattr(options, "bIncludeAvatarShape"):
        options.bIncludeAvatarShape = False
    options.bIncludeHiddenObject = False
    options.bThin = True
    options.bSingleObject = False
    options.bSaveInZip = False
    options.scale = 1.0
    for name, value in (("axisX", 0), ("axisY", 1), ("axisZ", 2),
                        ("bInvertX", False), ("bInvertY", False), ("bInvertZ", False)):
        if hasattr(options, name):
            setattr(options, name, value)

    with tempfile.TemporaryDirectory(prefix="md-abc-", dir=bridge) as staging:
        requested = Path(staging) / destination.name
        exported = export_alembic(str(requested), options)
        files = sorted(
            file for file in Path(staging).iterdir()
            if file.suffix.lower() == ".abc" and file.is_file() and file.stat().st_size > 0
        )
        if not exported or len(files) != 1:
            raise RuntimeError("Marvelous Designer did not export a single Alembic archive. Record the garment animation before sending it.")
        staged_manifest = Path(staging) / manifest.name
        staged_manifest.write_text(json.dumps({
            "projectPath": project_path,
            "projectName": project_name,
            "exportPath": str(destination),
            "exportedAt": time.time_ns() // 1_000_000,
            "garmentOnly": True,
            "metersPerUnit": 0.001,
        }), encoding="utf-8")
        os.replace(files[0], destination)
        os.replace(staged_manifest, manifest)

    notify(f"Sent garment Alembic to Sublayer:\n{destination}")


main()
