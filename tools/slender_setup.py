#!/usr/bin/env python3
"""Interactive SlenderEngine setup wizard for Windows and Linux.

Detects your NVIDIA GPU and RAM, lets you pick any supported model, builds
`slenderengine` for your card if needed, and writes a ready-to-run config and
launcher script.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IS_WIN = platform.system() == "Windows"


def detect_gpu() -> tuple[str, float, float]:
    """Return (gpu_name, vram_gib, compute_cap) via nvidia-smi, or ('Unknown', 0, 0)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if not out:
            return ("Unknown NVIDIA GPU", 0.0, 0.0)
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        name = parts[0]
        vram_gib = round(float(parts[1]) / 1024.0, 1) if len(parts) > 1 else 0.0
        cc = float(parts[2]) if len(parts) > 2 else 0.0
        return (name, vram_gib, cc)
    except Exception:
        return ("Unknown GPU (nvidia-smi not found)", 0.0, 0.0)


def detect_ram_gib() -> float:
    try:
        if IS_WIN:
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("load", ctypes.c_ulong),
                    ("total", ctypes.c_ulonglong),
                    ("avail", ctypes.c_ulonglong),
                    ("page", ctypes.c_ulonglong),
                    ("avail_page", ctypes.c_ulonglong),
                    ("virt", ctypes.c_ulonglong),
                    ("avail_virt", ctypes.c_ulonglong),
                    ("ext", ctypes.c_ulonglong),
                ]

            s = Status()
            s.length = ctypes.sizeof(Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return round(s.total / (1024**3), 1)
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 1)
    except Exception:
        pass
    return 0.0


def pick_preset(cc: float) -> tuple[str, str]:
    """Return (preset_name, binary_relpath) for this host and GPU."""
    exe = "slenderengine.exe" if IS_WIN else "slenderengine"
    if IS_WIN:
        if cc >= 12.0:
            return ("multi-arch", f"build/multi-arch/{exe}")
        return ("win-sm89", f"build/win-sm89/{exe}")
    if cc >= 12.0:
        return ("linux-sm120", f"build/linux-sm120/{exe}")
    return ("multi-arch", f"build/multi-arch/{exe}")


def recommended_vram_budget(model_key: str, vram_gib: float) -> str | float:
    if model_key == "inkling2":
        if vram_gib <= 0 or vram_gib >= 15.0:
            return "auto"
        if vram_gib >= 11.0:
            return 9.0
        if vram_gib >= 9.5:
            return 7.0
        return 5.0
    return "auto"


def build_engine(preset: str, dry_run: bool) -> bool:
    cmd_cfg = ["cmake", "--preset", preset]
    cmd_bld = ["cmake", "--build", "--preset", preset, "--target", "strata"]
    print(f"\nBuilding SlenderEngine with preset '{preset}' ...")
    print("  $", " ".join(cmd_cfg))
    print("  $", " ".join(cmd_bld))
    if dry_run:
        return True
    if shutil.which("cmake") is None:
        print("\nError: CMake was not found on PATH.")
        if IS_WIN:
            print('Run SETUP.bat from an "x64 Native Tools Command Prompt for VS 2022" or install CMake + Ninja.')
        else:
            print("Install cmake, ninja-build, and the CUDA toolkit, then rerun setup.")
        return False
    r1 = subprocess.run(cmd_cfg, cwd=ROOT)
    if r1.returncode != 0:
        return False
    r2 = subprocess.run(cmd_bld, cwd=ROOT)
    return r2.returncode == 0


def write_config_and_launcher(
    slug: str,
    title: str,
    cfg: dict,
    bin_rel: str,
    dry_run: bool,
) -> tuple[Path, Path]:
    cfg_path = ROOT / f"config-{slug}.json"
    launcher_path = ROOT / (f"run-{slug}.bat" if IS_WIN else f"run-{slug}.sh")

    if IS_WIN:
        bin_win = bin_rel.replace("/", "\\")
        launcher_text = (
            "@echo off\r\n"
            f"rem Launch SlenderEngine ({title})\r\n"
            "setlocal\r\n"
            f"title SlenderEngine - {title}\r\n"
            'cd /d "%~dp0"\r\n'
            f'"{bin_win}" --config "{cfg_path.name}" %*\r\n'
            "if errorlevel 1 pause\r\n"
        )
    else:
        launcher_text = (
            "#!/usr/bin/env sh\n"
            f"# Launch SlenderEngine ({title})\n"
            'cd "$(dirname "$0")" || exit 1\n'
            f'exec "./{bin_rel}" --config "{cfg_path.name}" "$@"\n'
        )

    print(f"\nWriting {cfg_path.name} and {launcher_path.name} ...")
    if dry_run:
        print(json.dumps(cfg, indent=2))
        return cfg_path, launcher_path

    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    launcher_path.write_text(launcher_text, encoding="utf-8")
    if not IS_WIN:
        launcher_path.chmod(0o755)
    return cfg_path, launcher_path


def setup_windows_guided(family: str, dry_run: bool) -> int:
    """Delegate Windows guided download + build + tuning for Qwen3.6 / Flash-Next."""
    if family == "qwen36":
        sentinel = ROOT / "strata-qwen36-ud-q4_k_m.json"
        start_args = ["--family", "qwen36", "--model", "UD-Q4_K_M", "--build", "--context", "262144", "--no-start"]
        tuner = ROOT / "tools" / "fast_setup_q36.py"
    else:
        sentinel = ROOT / "strata-iq3_s.json"
        start_args = ["--family", "qwen", "--model", "IQ3_S", "--build", "--context", "262144", "--kv", "int8", "--vision", "gpu", "--no-start"]
        tuner = ROOT / "tools" / "fast_setup.py"

    if not sentinel.exists():
        cmd = ["cmd", "/c", str(ROOT / "START-HERE.bat"), *start_args]
        print("Running guided download & build:", " ".join(cmd))
        if not dry_run:
            rc = subprocess.run(cmd, cwd=ROOT).returncode
            if rc != 0 or not sentinel.exists():
                print("Setup did not finish. Check the messages above.")
                return rc or 1

    py = ROOT / ".venv" / "Scripts" / "python.exe"
    py_exe = str(py) if py.exists() else sys.executable
    cmd_tune = [py_exe, str(tuner)] + (["--dry-run"] if dry_run else [])
    print("Running hardware tuner:", " ".join(cmd_tune))
    return subprocess.run(cmd_tune, cwd=ROOT).returncode


def prompt_model_path(default_path: str, label: str, provided: str | None) -> str:
    if provided:
        return provided
    ans = input(f"Path to {label} [{default_path}]: ").strip().strip('"')
    return ans or default_path


def main() -> int:
    ap = argparse.ArgumentParser(description="SlenderEngine interactive setup")
    ap.add_argument("--model", choices=["qwen4", "qwen36", "inkling2", "minicpm5", "gemma4", "flashnext", "build-only"])
    ap.add_argument("--model-path", help="Path to your GGUF file or safetensors directory")
    ap.add_argument("--no-build", action="store_true", help="Skip building slenderengine")
    ap.add_argument("--dry-run", action="store_true", help="Show what setup would do without writing or building")
    args = ap.parse_args()

    gpu_name, vram_gib, cc = detect_gpu()
    ram_gib = detect_ram_gib()
    preset, bin_rel = pick_preset(cc)

    print("=" * 60)
    print("  SlenderEngine Setup")
    print("=" * 60)
    print(f"  OS:     {platform.system()} ({platform.machine()})")
    print(f"  GPU:    {gpu_name}" + (f" ({vram_gib} GiB, sm_{int(cc*10)})" if vram_gib else ""))
    if ram_gib:
        print(f"  RAM:    {ram_gib} GiB")
    print(f"  Preset: {preset}")
    print("=" * 60)

    choice = args.model
    if not choice:
        print("\nChoose what to set up:\n")
        print("  1) Qwen4-35B-A3B       (up to 1M context · vision · 8–16 GB GPU)")
        print("  2) Qwen3.6-35B-A3B     (262K context · 12 GB+ GPU, 32 GB RAM)")
        print("  3) Inkling-2-Mini      (NVFP4 · works on 8–16 GB GPUs, up to 262K)")
        print("  4) MiniCPM5-15B-A2.5B  (Pure Q8_0 · 12–16 GB GPU)")
        print("  5) Gemma 4 26B-A4B     (64K context · 12 GB+ GPU)")
        print("  6) Qwen3.8-Flash-Next  (SSD-streamed · 12 GB+ GPU, 32 GB RAM)")
        print("  7) Build SlenderEngine binary only\n")
        pick = input("Enter 1-7 [1]: ").strip() or "1"
        mapping = {
            "1": "qwen4",
            "2": "qwen36",
            "3": "inkling2",
            "4": "minicpm5",
            "5": "gemma4",
            "6": "flashnext",
            "7": "build-only",
        }
        choice = mapping.get(pick)
        if not choice:
            print(f"Invalid choice: {pick}")
            return 2

    if choice == "build-only":
        return 0 if build_engine(preset, args.dry_run) else 1

    if IS_WIN and choice in ("qwen36", "flashnext") and not args.model_path:
        return setup_windows_guided(choice, args.dry_run)

    if not args.no_build and not (ROOT / bin_rel).exists():
        if not build_engine(preset, args.dry_run):
            return 1

    if choice == "qwen4":
        mpath = prompt_model_path(
            "models/Qwen4-35B-A3B-UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "Qwen4-35B-A3B GGUF",
            args.model_path,
        )
        if vram_gib > 0 and vram_gib < 11.0:
            ctx, kv_res = 131072, 20480
        elif vram_gib >= 15.0 or vram_gib == 0:
            ctx, kv_res = 262144, 0
        else:
            ctx, kv_res = 131072, 32768
        cfg = {
            "native": mpath,
            "expert-cache": "auto",
            "resident-experts": True,
            "ple-io": "direct",
            "max-context": ctx,
            "kv": "int8",
            "prefill": "auto",
            "mtp": mpath,
            "mtp-q4": "head",
            "spec": 4,
            "spec-min-p": 0.5,
            "vision": True,
            "serve": True,
            "gpu": "0",
        }
        if kv_res > 0:
            cfg["kv-resident"] = kv_res
        _, launcher = write_config_and_launcher("qwen4", "Qwen4-35B-A3B", cfg, bin_rel, args.dry_run)
    elif choice == "qwen36":
        mpath = prompt_model_path("models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "Qwen3.6-35B-A3B GGUF", args.model_path)
        cfg = {
            "model": mpath,
            "max-context": 262144 if ram_gib >= 28 or ram_gib == 0 else 32768,
            "kv": "q8_0",
            "mtp": 2,
            "vram-budget": "auto",
            "serve": True,
            "gpu": "0",
        }
        _, launcher = write_config_and_launcher("qwen36", "Qwen3.6-35B-A3B", cfg, bin_rel, args.dry_run)
    elif choice == "inkling2":
        mpath = prompt_model_path("models/inkling2-mini-native", "Inkling-2-Mini folder or GGUF", args.model_path)
        vb = recommended_vram_budget("inkling2", vram_gib)
        ctx = 262144 if (vram_gib >= 11.0 or vram_gib == 0) else 32768
        cfg = {
            "model": mpath,
            "max-context": ctx,
            "kv": "q8_0",
            "sparse-kv": True,
            "sparse-topk": 16384,
            "drafter": "auto",
            "spec": 8,
            "vram-budget": vb,
            "serve": True,
            "gpu": "0",
        }
        _, launcher = write_config_and_launcher("inkling2", "Inkling-2-Mini", cfg, bin_rel, args.dry_run)
    elif choice == "minicpm5":
        mpath = prompt_model_path("models/MiniCPM5-15B-A2.5B-Q8_0.gguf", "MiniCPM5-15B-A2.5B GGUF", args.model_path)
        cfg = {
            "model": mpath,
            "max-context": 32768,
            "kv": "q8_0",
            "drafter": "auto",
            "spec": 8,
            "vram-budget": "auto",
            "serve": True,
            "gpu": "0",
        }
        _, launcher = write_config_and_launcher("minicpm5", "MiniCPM5-15B-A2.5B", cfg, bin_rel, args.dry_run)
    elif choice == "gemma4":
        mpath = prompt_model_path("models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", "Gemma 4 26B-A4B GGUF", args.model_path)
        cfg = {
            "model": mpath,
            "max-context": 65536,
            "kv": "q8_0",
            "reserve-mib": 1024,
            "host-cap": 7.5,
            "serve": True,
            "gpu": "0",
        }
        _, launcher = write_config_and_launcher("gemma4", "Gemma 4 26B-A4B", cfg, bin_rel, args.dry_run)
    else:  # flashnext on Linux or with explicit path
        mpath = prompt_model_path("packs/full", "Qwen3.8-Flash-Next pack folder", args.model_path)
        cfg = {
            "model": mpath,
            "max-context": 262144,
            "kv": "q8_0",
            "serve": True,
            "gpu": "0",
        }
        _, launcher = write_config_and_launcher("flashnext", "Qwen3.8-Flash-Next", cfg, bin_rel, args.dry_run)

    print(f"\nAll set! Run {launcher.name} to start SlenderEngine.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
