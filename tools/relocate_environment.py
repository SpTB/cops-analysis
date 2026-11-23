"""Repair this local Windows environment after moving the repository.

Run with lqg-main/.venv/Scripts/python.exe. No packages are downloaded and no
legacy checkout is accessed. The environment remains an ignored local artifact.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
import sys
import venv


def main():
    repo = Path(__file__).resolve().parents[1]
    environment = repo / "lqg-main" / ".venv"
    python = environment / "Scripts" / "python.exe"
    if os.name != "nt":
        raise SystemExit("This copied environment is for Windows; create a native environment on Linux/WSL.")
    if Path(sys.prefix).resolve() != environment.resolve():
        raise SystemExit(f"Run this with {python}")

    # Regenerate configuration and activation files without trying to overwrite
    # this process's running python.exe (locked by Windows). Python's venv
    # redirectors already work at the new location via pyvenv.cfg.
    builder = venv.EnvBuilder(with_pip=False)
    context = builder.ensure_directories(str(environment))
    builder.create_configuration(context)
    builder.setup_scripts(context)
    packages = environment / "Lib" / "site-packages"
    (packages / "lqg.pth").write_text("../../../\n", encoding="utf-8")
    direct_url = {"dir_info": {"editable": True}, "url": (repo / "lqg-main").as_uri()}
    editable_metadata = list(packages.glob("lqg-*.dist-info/direct_url.json"))
    if len(editable_metadata) != 1:
        raise SystemExit("Expected exactly one installed lqg editable distribution.")
    editable_metadata[0].write_text(json.dumps(direct_url) + "\n", encoding="utf-8")

    # Console .exe launchers embed an interpreter path. Rebuild them from the
    # installed entry-point metadata so pip, pytest and Jupyter follow the move.
    from pip._vendor.distlib.scripts import ScriptMaker

    maker = ScriptMaker(None, str(environment / "Scripts"))
    maker.executable = str(python)
    maker.clobber = True
    maker.variants = {""}
    count = 0
    for distribution in importlib.metadata.distributions(path=[str(packages)]):
        for entry in distribution.entry_points:
            if entry.group not in {"console_scripts", "gui_scripts"}:
                continue
            maker.make(f"{entry.name} = {entry.value}", options={"gui": entry.group == "gui_scripts"})
            count += 1
    for name in ("pip3", f"pip{sys.version_info.major}.{sys.version_info.minor}"):
        maker.make(f"{name} = pip._internal.cli.main:main")
    print(f"Updated {environment}; regenerated {count} console entry points.")


if __name__ == "__main__":
    main()
