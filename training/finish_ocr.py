"""Read-only database checks and verified desktop shortcut for the 3.2 installation."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = Path(r"D:\Shamela-Mutawwara-3.2")
SHORTCUT = "المكتبة الشاملة المطورة 3.2.lnk"


def integrity(root: Path) -> dict:
    db_dir = root / "database"
    results = {}
    for path in sorted(db_dir.rglob("*")):
        if path.suffix.lower() not in {".db", ".sqlite", ".sqlite3"} or not path.is_file():
            continue
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Database outside installation: {path}")
        # Never open missing files in create mode or run maintenance statements.
        name = path.relative_to(root).as_posix()
        try:
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                rows = db.execute("PRAGMA integrity_check").fetchall()
            results[name] = {"ok": rows == [("ok",)], "bytes": path.stat().st_size}
            if rows != [("ok",)]:
                results[name]["errors"] = [row[0] for row in rows]
        except sqlite3.Error as exc:
            results[name] = {"ok": False, "errors": [str(exc)]}
    if not results:
        raise FileNotFoundError(f"No databases under {db_dir}")
    return results


def create_shortcut(root: Path) -> None:
    if os.name != "nt" or root.resolve() != TARGET.resolve():
        raise RuntimeError(f"Desktop installation requires Windows at {TARGET}")
    exe = root / "shamela.exe"
    if not exe.is_file():
        raise FileNotFoundError(exe)
    # Use the redirected Desktop known folder (including OneDrive).
    script = r"""
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
$desktop = [Environment]::GetFolderPath('DesktopDirectory')
$path = Join-Path $desktop $env:SHAMELA_LINK
$link = $shell.CreateShortcut($path)
if ((Test-Path -LiteralPath $path) -and ($link.TargetPath -ne $env:SHAMELA_TARGET)) {
    throw 'Existing shortcut points to another installation'
}
$link.TargetPath = $env:SHAMELA_TARGET
$link.WorkingDirectory = Split-Path -Parent $env:SHAMELA_TARGET
$link.Arguments = ''
$link.IconLocation = $env:SHAMELA_TARGET + ',0'
$link.Save()
$check = $shell.CreateShortcut($path)
if (!(Test-Path -LiteralPath $path) -or $check.TargetPath -ne $env:SHAMELA_TARGET -or
    $check.WorkingDirectory -ne $link.WorkingDirectory -or $check.Arguments) {
    throw 'Desktop shortcut did not verify'
}
"""
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                   check=True, env={**os.environ, "SHAMELA_TARGET": str(exe), "SHAMELA_LINK": SHORTCUT})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--install-shortcut", action="store_true")
    args = parser.parse_args()
    checks = integrity(ROOT)
    print(json.dumps(checks, ensure_ascii=False, indent=2), flush=True)
    failed = [name for name, status in checks.items() if not status["ok"]]
    if failed:
        raise RuntimeError(f"SQLite integrity check failed: {failed}")
    if args.install_shortcut:
        create_shortcut(ROOT)
        print(f"Verified: {SHORTCUT} -> {ROOT / 'shamela.exe'}")


if __name__ == "__main__":
    main()
