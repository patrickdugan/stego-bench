"""Generate reproducible SHA-256 receipt and SHA256SUMS for PKNT-GAUGE-01.

Scrubs all local host paths; emits portable relative paths only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cmd_version(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=15)
        return out.strip().splitlines()[0] if out.strip() else "unknown"
    except Exception:
        return "unavailable"


def build_receipt(bpd_review_commit: str = "PENDING_CROSS_PIN") -> dict[str, Any]:
    tracked_files = sorted(
        p for p in HERE.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.name not in ("receipt.json", "SHA256SUMS")
    )

    file_hashes: dict[str, str] = {}
    sha_lines: list[str] = []
    for p in tracked_files:
        rel = p.relative_to(HERE).as_posix()
        h = _sha256(p)
        file_hashes[rel] = h
        sha_lines.append(f"{h}  {rel}")

    (HERE / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8", newline="\n")

    lean_ver = _cmd_version(["lean", "--version"])
    if lean_ver == "unavailable":
        elan_lean = Path.home() / ".elan" / "bin" / ("lean.exe" if sys.platform == "win32" else "lean")
        if elan_lean.exists():
            lean_ver = _cmd_version([str(elan_lean), "--version"])

    receipt: dict[str, Any] = {
        "schema": "pknt3-gauge-receipt/v1",
        "program": "BPD-PKNT-GAUGE-01 (PKNT III Companion)",
        "upstream_pins": {
            "stego_bench_pknt3_base_commit": "a10e2082f8a6e43c561a46a777489f7f97d0f963",
            "BPD_base_commit": "f0b81303995b429b9d60b3f73bf88cec59145df2",
            "BPD_gauge_review_commit": bpd_review_commit,
            "LoopedTransformers_lsa02_commit": "21296c4892fdb8daac9f43cb9f9eee53427f1217",
            "group_theoretic_paper": "arXiv:2612.37693v1 (Arunachalam, Dutt, Schatzki 2026)",
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": f"{platform.system()} {platform.machine()}",
            "lean": lean_ver,
        },
        "replay_commands": [
            "lean -DwarningAsError=true antiStego/PianoKeyNeckTie/gauge/GaugeObservability.lean",
            "python -B -S antiStego/PianoKeyNeckTie/gauge/gauge_audit.py",
            "python -B -S -m unittest discover -s antiStego/PianoKeyNeckTie/gauge -p 'test_*.py' -v",
            "python -B -S -m unittest discover -s antiStego/PianoKeyNeckTie/conditioned -p 'test_*.py' -v",
            "(cd antiStego/PianoKeyNeckTie/gauge && sha256sum -c SHA256SUMS)",
        ],
        "frozen_upstream_untouched": True,
        "gpu_expenditure": "0 (CPU only)",
        "file_count": len(file_hashes),
        "sha256_manifest": file_hashes,
    }
    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return receipt


if __name__ == "__main__":
    pin = sys.argv[1] if len(sys.argv) > 1 else "PENDING_CROSS_PIN"
    r = build_receipt(pin)
    print(f"Wrote PKNT receipt.json and SHA256SUMS covering {r['file_count']} files (bpd_pin={pin}).")
