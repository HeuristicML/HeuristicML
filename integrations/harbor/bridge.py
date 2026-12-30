"""Harbor plugins for a controller-managed, offline, per-command Docker sandbox."""

import asyncio
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.models.verifier.result import VerifierResult
from harbor.verifier.base import BaseVerifier
from hlbench import box
from hlbench.protocol import RULES
from hlbench.transport import read, write

from .adapter import adapter_identity, check_release
from .operator_run import require, select, verify


class ClassicsEnvironment(BaseEnvironment):
    """One trusted controller endpoint. No general host exec or file transfer port."""

    @staticmethod
    def type():
        return "ml-classics"

    @property
    def capabilities(self):
        return EnvironmentCapabilities(disable_internet=True)

    def __init__(self, *, plan_path, plan_sha256, **kwargs):
        self.plan_path = Path(plan_path)
        self.plan_sha256 = plan_sha256
        self.private = self.plan_path.parent / "private"
        self.incoming = None
        super().__init__(**kwargs)

    def _validate_definition(self):
        cfg = self.task_env_config
        require(
            self._network_disabled
            and not self._host_mounts
            and not self._startup_env()
            and cfg.cpus == RULES["cpu_cores"]
            and cfg.memory_mb == RULES["memory_gib"] * 1024
            and cfg.gpus == 0,
            "Unexpected ML Classics environment",
        )

    async def start(self, force_build):
        require(not force_build and box.sha(self.plan_path) == self.plan_sha256, "Job plan changed")
        self.plan = read(self.plan_path)
        check_release()
        require(
            self.plan["task"] == self.environment_name
            and self.plan["adapter"] == adapter_identity()
            and box.tree(self.environment_dir.parent) == self.plan["package"],
            "Task package or adapter changed",
        )
        self.instruction = (self.environment_dir.parent / "instruction.md").read_text()

    async def stop(self, delete):
        # box.execute already removed each container. Keep private audit records.
        pass

    async def develop(self, instruction):
        require(instruction == self.instruction, "Extra or changed author instructions")
        selection = await asyncio.to_thread(
            select, self.plan, self.private, instruction, str(self.context_id)
        )
        write(self.private / "selection.json", selection)
        return selection

    async def grade(self):
        expected = read(self.private / "selection.json")
        require(
            self.incoming == expected
            and expected["trial"] == str(self.context_id)
            and expected["task"] == self.plan["task"]
            and expected["mode"] == self.plan["mode"],
            "Missing, altered or foreign selection artifact",
        )
        return await asyncio.to_thread(verify, self.plan, self.private, expected)

    async def is_dir(self, path, user=None):
        return str(path) == "/logs/artifacts"

    async def empty_dirs(self, paths, **kwargs):
        require(
            all(str(p) in ("/logs/artifacts", "/logs/verifier") for p in paths),
            "Unexpected sandbox path",
        )

    async def download_dir(self, source_dir, target_dir):
        if str(source_dir) == "/logs/agent":
            return  # The external agent already logs on the host.
        require(str(source_dir) == "/logs/artifacts", "Unexpected export")
        write(Path(target_dir) / "selection.json", read(self.private / "selection.json"))

    async def upload_dir(self, source_dir, target_dir):
        if str(target_dir) == "/logs/agent":
            return  # Never upload logs to a solver.
        require(
            str(target_dir) == "/logs/artifacts"
            and set(box.tree(source_dir)) == {"selection.json"},
            "Unexpected import",
        )
        self.incoming = read(Path(source_dir) / "selection.json")

    async def exec(self, *args, **kwargs):
        raise PermissionError("Use the controller's four tools only")

    upload_file = download_file = exec


class Controller(BaseAgent):
    @staticmethod
    def name():
        return "ml-classics"

    def version(self):
        return RULES["version"]

    async def setup(self, environment):
        require(isinstance(environment, ClassicsEnvironment), "Wrong environment plugin")

    async def run(self, instruction, environment, context):
        selection = await environment.develop(instruction)
        context.metadata = selection
        if selection["mode"] != "replay":
            context.cost_usd = selection["usd"]
            context.n_input_tokens = selection["usage"].get("input_tokens")
            context.n_output_tokens = selection["usage"].get("output_tokens")
            context.n_cache_tokens = selection["usage"].get("cached_tokens")


class IndependentVerifier(BaseVerifier):
    async def verify(self):
        require(isinstance(self.environment, ClassicsEnvironment), "Wrong environment plugin")
        result = await self.environment.grade()
        write(self.trial_paths.verifier_dir / "native.json", result)
        if result["status"] != "scored":
            return VerifierResult(rewards=None)
        rewards = {result["metric"]: result["score"]}
        write(self.trial_paths.verifier_dir / "reward.json", rewards)
        return VerifierResult(rewards=rewards)
