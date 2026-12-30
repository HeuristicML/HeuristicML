"""Unprivileged Docker execution. The only host inputs from the model are JSON data."""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time
import uuid

TASKS = ("compression", "translation", "detection", "vision", "speech", "rain")
IMAGE = "hlbench:1"
CPUS = 4
MEMORY = "16g"
TIMEOUT = 3600

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def tree(directory):
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Expected real directory")
    result = {}
    for p in sorted(directory.rglob("*")):
        info = p.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"Refusing link or special file {p.name}")
        result[p.relative_to(directory).as_posix()] = sha(p)
    return result

def entrypoints(task):
    return {"encode.sh", "decode.sh"} if task == "compression" else {"run.sh"}

def validate_name(name):
    if re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}", name) is None:
        raise ValueError("Use a simple run identifier")
    return name

def freeze(work, files, task):
    if not entrypoints(task).issubset(files):
        raise ValueError("Missing entry point")
    if len(files) > 200:
        raise ValueError("List only the source files needed")
    size = 0
    source = {}
    for file in files:
        path = work
        for part in file.split("/"):
            path = path / validate_name(part)
            if path.is_symlink():
                raise ValueError("Symlink in submission")
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Use regular files")
        size += info.st_size
        if size > 8 * 1024**2:
            raise ValueError("Submit <= 8 MiB of source, generate assets at run time")
        data = path.read_bytes()
        data.decode("utf-8")
        source[file] = base64.b64encode(data).decode("ascii")
    return source

def image_id(tag):
    return subprocess.check_output(["docker", "image", "inspect", "-f", "{{.Id}}", tag],
                                   text=True).strip()

# The container's PID 1 outlives the command. At the wall deadline stop the
# entire workload immediately, leaving only the supervisor to collect counters.
WRAPPER = r"""
import json, os, pathlib, signal, subprocess, sys
command = None
expired = False
def stop(*_):
    global expired
    expired = True
    if command is not None:
        try:
            os.killpg(command.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

signal.signal(signal.SIGTERM, stop)
command = subprocess.Popen(sys.argv[1:], start_new_session=True, stderr=subprocess.STDOUT)
if expired:
    stop()
rc = command.wait()
d = pathlib.Path('/sys/fs/cgroup')
m = {}
try:
    m['cpu_s'] = int(dict(line.split() for line in (d/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    m['peak_bytes'] = int((d/'memory.peak').read_text().strip())
except (OSError, ValueError, KeyError):
    pass
print(json.dumps(m), file=sys.stderr, flush=True)
sys.exit(137 if expired else (rc if rc >= 0 else 128-rc))
"""

def execute(image, args, mounts, seconds, *, cwd="/work", cpus=CPUS, memory=MEMORY):
    name = "hl-" + uuid.uuid4().hex
    cmd = ["docker", "run", "--name", name, "--pull=never", "--network=none",
           "--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only",
           "--tmpfs=/tmp:rw,nosuid,nodev,size=4g,mode=1777", "--shm-size=512m",
           "--user", f"{os.getuid()}:{os.getgid()}", "--pids-limit=256",
           f"--cpus={cpus}", f"--memory={memory}", f"--memory-swap={memory}",
           "--log-driver=none", "--workdir", cwd, "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1"]
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        cmd += ["-e", f"{k}={cpus}"]
    for dst, (src, writable) in mounts.items():
        src = Path(src).resolve(strict=True)
        if "," in str(src):
            raise ValueError("Comma in mount path")
        cmd += ["--mount", f"type=bind,src={src},dst={dst}" + ("" if writable else ",readonly")]
    cmd += [image, "nice", "-n", "10", "python", "-I", "-c", WRAPPER, *args]
    start = time.monotonic()
    timed_out = False
    oom = None
    # Only PID 1 uses stderr. A truncated or participant-supplied log line
    # cannot be mistaken for a resource record.
    with tempfile.TemporaryFile() as log, tempfile.TemporaryFile() as control:
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=control)
            try:
                proc.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                # Docker forces a stop if PID 1 fails to finish accounting.
                subprocess.run(["docker", "stop", "--signal=TERM", "--timeout=1", name],
                               capture_output=True, timeout=30)
                proc.wait(timeout=30)
            state = subprocess.run(["docker", "inspect", "-f", "{{.State.OOMKilled}}", name],
                                   capture_output=True, text=True)
            if not state.returncode:
                oom = state.stdout.strip() == "true"
        finally:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)
        end = log.tell()
        log.seek(max(end-24000, 0))
        out = log.read().decode("utf-8", errors="replace")
        control.seek(max(0, control.tell() - 4096))
        last = control.read().rstrip().rpartition(b"\n")[2]
        try:
            counters = json.loads(last)
        except (ValueError, RecursionError):
            counters = None
        usage = counters if isinstance(counters, dict) else {}
        if proc.returncode in (125, 126, 127) and counters is None:
            out = "docker: container did not return execution metadata"
        return dict(exit=proc.returncode, timeout=timed_out, oom=oom, limit_s=seconds,
                    elapsed_s=round(time.monotonic()-start, 3), usage=usage, image=image,
                    cpus=cpus, memory=memory, output=("[tail only]\n" if end > 24000 else "") + out)

def inputs(data, test=False):
    return {f"/data/{key}": (data / key, False)
            for key in (("train", "dev", "test") if test else ("train", "dev"))}

def develop(req):
    root = Path(req["root"]).resolve()
    task = req["task"]
    if task not in TASKS:
        raise ValueError(task)
    path = root / "work" / validate_name(req["attempt"])
    work, output = path / "src", path / "output"
    data = Path(req["data"]).resolve()
    settings = dict(task=task, data=str(data), image=image_id(req["image"]))
    config = path / "config.json"
    if req["op"] == "start":
        for src, _ in inputs(data).values():
            if not src.is_dir():
                raise FileNotFoundError(src)
        work.mkdir(parents=True)
        output.mkdir()
        config.write_text(json.dumps(settings))
        return settings
    if json.loads(config.read_text()) != settings:
        raise ValueError("Discovery image, task or split changed")
    if req["op"] == "submit":
        return {"source": freeze(work, req["files"], task)}
    if req["op"] != "shell":
        raise ValueError("Unknown operation")
    mounts = inputs(data)
    mounts.update({"/work": (work, True), "/output": (output, True)})
    return execute(settings["image"], ["bash", "-c", req["command"]], mounts,
                   max(1, min(900, req["seconds"])))

if __name__ == "__main__":
    try:
        result = develop(json.load(sys.stdin))
    except (ValueError, FileNotFoundError, PermissionError) as e:
        result = {"error": str(e)}
    print(json.dumps(result))
