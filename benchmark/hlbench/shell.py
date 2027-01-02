"""The participant's Bash contract inside an already provisioned Linux environment."""

import os
import resource
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from . import method_guard, submission
from .feedback import sanitize
from .records import require

FOREGROUND = Path("/sandbox")
BACKGROUND = Path("/background")
OUTPUT_BYTES = 24000
CGROUP = Path("/sys/fs/cgroup")
RUN = Path("/run")
GUARD = "usr/local/lib/python3.11/sitecustomize.py"
SHM_BYTES = 512 * 1024**2
THREAD_LIMITS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def _cpus():
    quota, period = (CGROUP / "cpu.max").read_text().split()
    require(quota != "max", "Missing CPU limit")
    return int(quota) / int(period)


def _thread_default(cpus):
    return max(1, int(cpus))


def _environment():
    threads = str(_thread_default(_cpus()))
    return dict(
        PATH="/usr/local/bin:/usr/bin:/bin",
        HOME="/tmp",
        LANG="C.UTF-8",
        PYTHONDONTWRITEBYTECODE="1",
        **dict.fromkeys(THREAD_LIMITS, threads),
    )


def _chroot(root, uid):
    return ["/usr/sbin/chroot", f"--userspec={uid}:{uid}", f"--groups={uid}", str(root)]


# Inspect automatic startup. Explicitly importing sitecustomize would hide a missing hook.
_PROBE = """
import os, sys
guard = sys.modules.get("sitecustomize")
if (os.getuid() != int(sys.argv[1]) or guard is None or guard.__file__ != sys.argv[2]
        or guard._Guard not in sys.meta_path or os.access(guard.__file__, os.W_OK)):
    sys.exit(1)
from multiprocessing import get_context
get_context("fork").Semaphore()
"""


def check_access():
    """Check the actual mounted view as the guest before admitting timed work."""
    for root, uid in ((FOREGROUND, 21001), (BACKGROUND, 21002)):
        guest = _chroot(root, uid)
        startup = subprocess.run(
            [*guest, "python", "-c", _PROBE, str(uid), "/" + GUARD],
            env=_environment(),
            capture_output=True,
            check=False,
            timeout=15,
        )
        require(startup.returncode == 0, f"Guard or shared memory unavailable to UID {uid}")
        if not (root / "data").exists():
            continue
        probe = subprocess.run(
            [*guest, "/usr/bin/find", "/data", "!", "-readable", "-print", "-quit"],
            capture_output=True,
            check=False,
        )
        require(probe.returncode == 0 and not probe.stdout, "Guest cannot read provisioned inputs")


def conditions():
    cpus = _cpus()
    guard = submission.sha(submission.METHOD_GUARD)
    devices = set()
    for root in (FOREGROUND, BACKGROUND):
        require(submission.sha(root / GUARD) == guard, "Wrong method guard")
        shm = root / "dev/shm"
        size = os.statvfs(shm)
        require(size.f_blocks * size.f_frsize == SHM_BYTES, "Wrong shared memory size")
        devices.add(shm.stat().st_dev)
    require(len(devices) == 2, "Guest roots share /dev/shm")
    result = dict(
        image=os.environ["HML_IMAGE"],
        cpus=cpus,
        thread_default=_thread_default(cpus),
        shm_bytes=SHM_BYTES,
        memory_bytes=int((CGROUP / "memory.max").read_text()),
        swap_bytes=int((CGROUP / "memory.swap.max").read_text()),
        interfaces=sorted(
            p.name
            for p in Path("/sys/class/net").iterdir()
            if (p / "flags").is_file() and int((p / "flags").read_text(), 16) & 1
        ),
        gpus=len(list(Path("/dev").glob("nvidia[0-9]*"))),
        guard_sha256=guard,
    )
    require(
        result["interfaces"] == ["lo"] and not result["swap_bytes"] and not result["gpus"],
        "Unqualified environment",
    )
    return result


def _oom():
    return int(
        dict(line.split() for line in (CGROUP / "memory.events").read_text().splitlines())[
            "oom_kill"
        ]
    )


def _live(uid):
    for path in Path("/proc").glob("[0-9]*/status"):
        try:
            lines = dict(
                v.split(":", 1) for v in path.read_text(errors="replace").splitlines() if ":" in v
            )
        except ProcessLookupError:
            continue
        except FileNotFoundError:
            continue
        if str(uid) in lines["Uid"].split() and not lines["State"].strip().startswith("Z"):
            return True
    return False


def closed():
    return not any(_slot(uid).exists() or _live(uid) for uid in (21001, 21002))


def _slot(uid):
    return RUN / f"shell-{uid}"


@contextmanager
def _activity(uid):
    """Mark both commands on overlap, even if the peer exits before we sample OOM."""
    slot = _slot(uid)
    peer = _slot(21002 if uid == 21001 else 21001)
    with slot.open("xb", buffering=0) as marker:
        try:
            try:
                with peer.open("r+b", buffering=0) as other:
                    other.write(b"1")
                    marker.write(b"1")
            except FileNotFoundError:
                pass
            before = _oom()

            def killed_by_oom(exit_code):
                after = _oom()
                if after == before:
                    return False
                if (
                    after < before
                    or os.fstat(marker.fileno()).st_size
                    or exit_code not in (-9, 137)
                ):
                    raise RuntimeError("Ambiguous shared memory failure")
                return True

            yield killed_by_oom
        finally:
            slot.unlink()


def _reap(proc, uid):
    # Descendants may have a process group of their own. No UID is shared by
    # overlapping commands. Never read a PID out of a persisted workspace.
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=5)
    for _ in range(20):
        if not _live(uid):
            return
        subprocess.run(["pkill", "-KILL", "-u", str(uid)], check=False)
        time.sleep(0.05)
    raise RuntimeError("Participant shutdown unconfirmed")


def develop(request, policy, *, job=None):
    result = bash(request["command"], request["seconds"], deadline=request["deadline_utc"], job=job)
    result["output"], result["feedback_filter"] = sanitize(
        policy, FOREGROUND / "data", result["output"]
    )
    return result


def bash(command, seconds, *, job=None, deadline=None, directory="work"):
    """Run only participant code in an empty-environment, unprivileged chroot."""
    require(directory in ("work", "submission"), "Invalid working directory")
    root, uid = (BACKGROUND, 21002) if job else (FOREGROUND, 21001)
    with _activity(uid) as killed_by_oom:
        return _run(root, uid, killed_by_oom, command, seconds, job, deadline, directory)


def _run(root, uid, killed_by_oom, command, seconds, job, deadline, directory):
    require(not _live(uid), "Previous command unresolved")
    for item in (root / "dev/shm").iterdir():
        if not item.is_symlink() and item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
    for name in (directory, "output", "tmp", "var/tmp"):
        p = root / name
        if name in ("tmp", "var/tmp") and p.exists():
            shutil.rmtree(p)
        p.mkdir(exist_ok=True)
        require(p.is_dir() and not p.is_symlink(), "Invalid shell directory")
        os.chown(p, uid, uid)
    script = root / "command.sh"
    script.write_text(command)
    script.chmod(0o444)
    argv = [*_chroot(root, uid), "/bin/bash", "-c"]
    env = _environment()
    tail = bytearray()

    def drain(stream):
        while data := stream.read(65536):
            tail[:] = (tail + data)[-OUTPUT_BYTES - 1 :]

    prior = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.monotonic()
    if deadline is not None:
        seconds = min(seconds, deadline - time.time())
    reason = None
    if seconds <= 0:
        return dict(
            exit=None,
            timeout=True,
            oom=False,
            cancelled=False,
            elapsed_s=0,
            limit_s=0,
            usage={"cpu_s": 0},
            output="",
        )
    with tempfile.TemporaryFile() as ready, ThreadPoolExecutor(1) as pool:
        # A missing readiness marker is an environment failure even for exits
        # 125 through 127, which are also valid participant exit codes.
        fd = ready.fileno()
        argv.append(
            f"cd /{directory} && printf ready >&{fd} && exec {fd}>&- && exec /bin/bash /command.sh"
        )
        with subprocess.Popen(
            argv,
            pass_fds=(fd,),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            env=env,
            start_new_session=True,
        ) as proc:
            reader = pool.submit(drain, proc.stdout)
            published = b""
            try:
                while proc.poll() is None:
                    left = seconds - (time.monotonic() - start)
                    if left <= 0:
                        reason = "timeout"
                        break
                    if job:
                        if (job / "cancel").exists():
                            reason = "cancelled"
                            break
                        if tail != published:
                            published = bytes(tail)
                            (job / "live.tmp").write_bytes(published)
                            (job / "live.tmp").replace(job / "live.log")
                    try:
                        proc.wait(timeout=min(0.1, left) if job else left)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                # Record the supervised interval separately from mandatory cleanup.
                elapsed = time.monotonic() - start
                _reap(proc, uid)
            reader.result()
        ready.seek(0)
        require(ready.read() == b"ready", "Command did not start")
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = usage.ru_utime + usage.ru_stime - prior.ru_utime - prior.ru_stime
    oom = killed_by_oom(proc.returncode)
    hints = method_guard.notices(root)
    return dict(
        exit=proc.returncode,
        timeout=reason == "timeout",
        cancelled=reason == "cancelled",
        oom=oom,
        elapsed_s=elapsed,
        limit_s=seconds,
        usage=dict(cpu_s=cpu, peak_bytes=usage.ru_maxrss * 1024),
        output=("[tail only]\n" if len(tail) > OUTPUT_BYTES else "")
        + tail[-OUTPUT_BYTES:].decode(errors="replace"),
        **({"method_blocks": hints} if hints else {}),
    )
