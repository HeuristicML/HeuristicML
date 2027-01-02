"""The frozen ML Classics allocation. Placement belongs to the deployment."""

from .suite import RULES

VCPUS = RULES["vcpus"]
CPU_POLICY = RULES["cpu_policy"]
MEMORY_GIB = RULES["memory_gib"]
ENTRY_SECONDS = RULES["entry_point_s"]
JUDGE_SECONDS = RULES["judge_limit_s"]

if CPU_POLICY != "guarantee" or any(
    type(n) is not int or n <= 0 for n in (VCPUS, MEMORY_GIB, ENTRY_SECONDS, JUDGE_SECONDS)
):
    raise ValueError("Invalid ML Classics resource policy")


def budget():
    """The request and ceiling are equal and shared across the whole attempt."""
    return dict(
        cpu_policy=CPU_POLICY,
        reserved_vcpus=VCPUS,
        limit_vcpus=VCPUS,
        memory_bytes=MEMORY_GIB * 1024**3,
        swap_bytes=0,
        gpus=0,
        network_mode="no-network",
        scope="attempt",
    )


def author_budget(conditions=None):
    if conditions is not None:
        cpus = conditions["cpus"]
        memory = conditions["memory_bytes"] / 1024**3
        return (
            f"Your foreground and background commands together share a CPU limit of {cpus:g} "
            f"vCPUs and a memory limit of {memory:g} GiB RAM. CPU capacity is not guaranteed. "
            "Choose your own parallelism. Swap, GPUs and external networking are disabled."
        )
    return (
        f"Your foreground and background commands together share {VCPUS} vCPUs "
        f"(logical CPUs, reserved and capped at {VCPUS}) and {MEMORY_GIB} GiB RAM. "
        "Choose your own parallelism. Swap, GPUs and external networking are disabled."
    )
