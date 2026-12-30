"""Inspect a trusted local Docker installation without downloading data or calling a model."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .box import IMAGE, TASKS
from .judge import LEAN

# Probe only the operator-selected environment. No project mount, service
# credential, user-supplied command or contestant file enters this check.
PROBE = r"""
from importlib import metadata
import json, platform, socket, sys, shutil, ctypes.util
from pathlib import Path
flags=Path('/proc/cpuinfo').read_text().lower().split() if Path('/proc/cpuinfo').exists() else []
print(json.dumps(dict(
    os=platform.system(),arch=platform.machine(),python=platform.python_version(),
    packages={d.metadata['Name'].lower().replace('_','-'):d.version for d in metadata.distributions()},
    utilities={x:bool(shutil.which(x)) for x in ('bash','nice','g++','xz','perl')},
    fftw3f=bool(ctypes.util.find_library('fftw3f')),
    avx2='avx2' in flags,avx512f='avx512f' in flags,
    network=[n for _,n in socket.if_nameindex() if int(Path('/sys/class/net',n,'flags').read_text(),16)&1],
    routes=max(0,len(Path('/proc/net/route').read_text().splitlines())-1))))
"""


def docker(*argv):
    r = subprocess.run(["docker", *argv], capture_output=True, timeout=45, text=True)
    if r.returncode:
        raise RuntimeError("Docker command failed. Check the running engine and local image tag.")
    return r.stdout.strip()


def inspect(image):
    if image.startswith("-"):
        raise ValueError("Expected an image name")
    info = docker("image", "inspect", "--format", "{{.Id}}", image)
    cmd = [
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--cap-drop=ALL",
        "--read-only",
        "--security-opt=no-new-privileges",
        "--pids-limit=64",
        "--memory=512m",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--tmpfs=/tmp:rw,nosuid,nodev,size=32m,mode=1777",
        "--entrypoint",
        "python",
        info,
        "-IB",
        "-c",
        PROBE,
    ]
    detail = json.loads(docker(*cmd))
    detail["id"] = info
    return detail


def diagnose(engine, env, free, lean, task):
    problems = []
    notes = []

    def expect(ok, message):
        if not ok:
            problems.append(message)

    expect(engine["os"] == "linux" and env["os"] == "Linux", "Use Linux containers.")
    expect(engine["cpus"] >= 4, "Allocate four CPU cores per solver.")
    expect(engine["bytes"] >= 16 * 1024**3, "Allocate 16 GiB per solver plus host headroom.")
    expect(env["python"].startswith("3.11."), "Build the pinned Python 3.11 image.")
    expect(
        env["network"] == ["lo"] and env["routes"] == 0,
        "Check that only loopback is active and the guest has no routes.",
    )
    expect(all(env["utilities"].values()), "Check the compiler, Bash, nice, Perl and XZ utilities.")
    versions = Path(__file__).resolve().parents[1] / "requirements.lock"
    required = dict(line.split("==") for line in versions.read_text().splitlines() if "==" in line)
    drift = [
        k for k, v in required.items() if env["packages"].get(k.lower().replace("_", "-")) != v
    ]
    expect(not drift, "Rebuild the image. Missing or mismatched packages: " + ", ".join(drift))
    if task in (None, "speech"):
        expect(env["fftw3f"], "The archived speech program needs single-precision FFTW.")
    if env["arch"] not in ("x86_64", "AMD64"):
        notes.append(
            "The published campaign used x86-64 Linux. Some archived programs require x86 intrinsics."
        )
    if task == "compression":
        expect(lean is not None, "Pull the pinned lean Python image for the codec.")
        if lean:
            expect(
                lean["network"] == ["lo"]
                and lean["routes"] == 0
                and lean["utilities"]["g++"]
                and lean["utilities"]["xz"],
                "Verify offline C++ and XZ in the lean image.",
            )
            if not lean["avx2"]:
                notes.append(
                    "The archived codec targets x86-64-v3 or v4. Check your processor before replay."
                )
    if free < 20 * 1024**3:
        notes.append(
            "Less than 20 GiB available in the current filesystem. Check your task and Docker storage."
        )
    if os.getuid() == 0:
        notes.append("Use a non-root operator for participant workloads.")
    return dict(
        ready=not problems,
        problems=problems,
        notes=notes,
        locked_packages=len(required),
        mismatches=drift,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", default=IMAGE, help="Trusted scientific image tag or image ID")
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--json", action="store_true")
    p.add_argument("--strict", action="store_true", help="Exit nonzero if the required checks fail")
    a = p.parse_args()
    try:
        sysname, cpus, mem, version = docker(
            "info", "--format", "{{.OSType}} {{.NCPU}} {{.MemTotal}} {{.ServerVersion}}"
        ).split()
        engine = dict(os=sysname, cpus=int(cpus), bytes=int(mem), version=version)
        env = inspect(a.image)
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired):
        sys.exit(
            "Docker or the trusted image is unavailable. Start Docker and run docker build -t hlbench:1 ."
        )
    lean = None
    if a.task == "compression":
        try:
            lean = inspect(LEAN)
        except RuntimeError:
            pass
    space = shutil.disk_usage(Path.cwd()).free
    report = diagnose(engine, env, space, lean, a.task)
    if a.json:
        print(
            json.dumps(
                dict(engine=engine, image=env, free_bytes=space, lean=lean, **report), indent=2
            )
        )
    else:
        print(
            f"Docker {version} • {env['arch']} • {cpus} logical CPUs • {int(mem) / 1024**3:.1f} GiB engine memory"
        )
        print(
            f"Python {env['python']} • {report['locked_packages'] - len(report['mismatches'])}/{report['locked_packages']} package versions • {space / 1024**3:.1f} GiB free locally"
        )
        print("Image", env["id"])
        if report["ready"]:
            print("Required checks passed. Review data access and host load before a full run.")
        for msg in report["problems"] + report["notes"]:
            print("-", msg)
        if a.task == "compression" and lean is None:
            print("docker pull", LEAN)
    if a.strict and not report["ready"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
