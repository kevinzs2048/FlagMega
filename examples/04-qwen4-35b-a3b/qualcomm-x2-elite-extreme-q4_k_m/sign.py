# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Catalog-sign DSP libraries: Windows loads a library onto the NPU only with a trusted signature."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

CAT = "flagmega.cat"


def _kits_tools() -> tuple[str, str]:
    """`(Inf2Cat.exe, signtool.exe)` of the newest Windows Kit that has both."""
    kits = Path(r"C:\Program Files (x86)\Windows Kits\10\bin")
    versions = [d for d in kits.glob("10.*") if d.is_dir()]
    for kit in sorted(versions, key=lambda d: [int(x) for x in d.name.split(".")], reverse=True):
        inf2cat = kit / "x86" / "Inf2Cat.exe"
        for arch in ("arm64", "x64"):
            signtool = kit / arch / "signtool.exe"
            if inf2cat.is_file() and signtool.is_file():
                return str(inf2cat), str(signtool)
    raise SystemExit(f"Inf2Cat.exe / signtool.exe not found under {kits}: install the Windows SDK and WDK")


def _certificate() -> str:
    """SHA-1 of the signing certificate: `FLAGMEGA_CERT_SHA1`, or the trusted `CN=FlagMega*` one."""
    if sha1 := os.environ.get("FLAGMEGA_CERT_SHA1"):
        return sha1.strip()
    script = (
        "$t = @(Get-ChildItem Cert:\\LocalMachine\\TrustedPublisher | ForEach-Object Thumbprint);"
        "Get-ChildItem Cert:\\CurrentUser\\My | Where-Object { $_.Subject -like 'CN=FlagMega*' -and"
        " $t -contains $_.Thumbprint } | ForEach-Object Thumbprint"
    )
    out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True).stdout.split()
    if not out:
        raise SystemExit("No trusted CN=FlagMega* code-signing certificate: see 'Test signing' in README.md")
    return out[0]


def package_and_sign(stage: Path, libraries: list[Path]) -> None:
    """Copy `libraries` into a fresh `stage` directory with one signed catalog over them."""
    inf2cat, signtool = _kits_tools()
    cert = _certificate()
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    for lib in libraries:
        shutil.copy2(lib, stage / lib.name)
    disk = "\r\n".join(f"{lib.name} = 1" for lib in libraries)
    copy = "\r\n".join(f"{lib.name},,,0x10" for lib in libraries)
    (stage / "flagmega.inf").write_text(
        f"""[Version]
Signature   = "$WINDOWS NT$"
Class       = ComputeAccelerator
ClassGuid   = {{F01A9D53-3FF6-48D2-9F97-C8A7004BE10C}}
Provider    = %FM%
DriverVer   = 11/30/2026,1.0.0.0
CatalogFile = {CAT}
PnpLockDown = 1

[DestinationDirs]
Drivers_Dir = 13

[SourceDisksNames]
1 = %DiskId%

[SourceDisksFiles]
{disk}

[ControlFlags]
ExcludeFromSelect = *

[DefaultInstall.NTarm64]
CopyFiles=Drivers_Dir

[Drivers_Dir]
{copy}

[Strings]
FM     = 'FlagMega'
DiskId = 'FlagMega Hexagon'
""",
        encoding="ascii",
    )
    for command in (
        [inf2cat, f"/driver:{stage}", "/os:10_25H2_ARM64"],
        [signtool, "sign", "/fd", "sha256", "/s", "My", "/sha1", cert, str(stage / CAT)],
    ):
        result = subprocess.run(command, capture_output=True, text=True, errors="replace")
        if result.returncode:
            raise SystemExit(f"{Path(command[0]).name} failed:\n{result.stdout}\n{result.stderr}")
