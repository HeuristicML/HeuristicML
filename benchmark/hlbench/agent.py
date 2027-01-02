"""The controlled HeuristicML author. All interactions use the trial's native environment."""

import asyncio
import contextlib
import fcntl
import json
import os
import shlex
import tempfile
import threading
import time
from functools import partial
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.models.task.task import Task

from . import (
    atif,
    audit,
    authoring,
    classics,
    execution,
    linux,
    participant,
    preflight,
    starts,
    submission,
)
from .protocol import prompt
from .providers import api_key
from .records import create, digest, read, require, validate_name
from .suite import RULES, package
from .transport import generate_once


class Tools:
    """The synchronous author loop shares Harbor's event loop for environment operations."""

    def __init__(self, environment, scope):
        self.environment = environment
        self.config = scope
        self.loop = asyncio.get_running_loop()
        self.stopped = threading.Event()

    async def develop(self, author, *args):
        # A cancelled await does not stop a provider call. Keep the controller
        # lock until the author has quiesced.
        worker = asyncio.create_task(asyncio.to_thread(author, *args, self))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            self.stopped.set()
            while not worker.done():
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await asyncio.shield(worker)
            raise

    def guard(self, transport):
        def generate(*args, **kwargs):
            self.check_running()
            result = transport(*args, **kwargs)
            self.check_running()
            return result

        return generate

    def check_running(self):
        if self.stopped.is_set():
            raise authoring.Infrastructure("Controller cancelled")

    async def invoke(self, seq, op):
        request = json.dumps(dict(seq=seq, scope=self.config, **op), allow_nan=False)
        command = "python -B -m hlbench.workspace"
        if len(request) > 48000:
            with tempfile.NamedTemporaryFile(mode="w") as tmp:
                tmp.write(request)
                tmp.flush()
                await self.environment.upload_file(tmp.name, "/request.json")
            command += " < /request.json"
        else:
            command = "printf %s " + shlex.quote(request) + " | " + command
        response = await self.environment.exec(
            command=command, user="root", timeout_sec=RULES["max_command_s"] + 300
        )
        if response.return_code:
            raise authoring.Infrastructure(
                f"Failed {op['op']} operation: {(response.stderr or response.stdout or '')[-1500:]}"
            )
        return json.loads(response.stdout)

    def call(self, seq, op):
        if op["op"] != "collect":
            self.check_running()
        return asyncio.run_coroutine_threadsafe(self.invoke(seq, op), self.loop).result()


@contextlib.contextmanager
def _controller(root, lock, intent, *, resume):
    """Only an acknowledged pause or a terminal author can continue a Start."""
    scope = intent["scope"]
    ident = validate_name(scope["id"])
    folder = root / "attempts" / ident
    folder.mkdir(mode=0o700, parents=True, exist_ok=resume)
    with (folder / "controller.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(
            not execution.grant_path(root, scope["freeze"], ident).exists(),
            "Position already handed off. Inspect the original receipts.",
        )
        state = None
        if resume:
            require(
                digest(read(folder / "intent.json")) == digest(intent),
                "Different registration or runtime",
            )
            require(
                (folder / "state.json").is_file() or not (folder / "turns").exists(),
                "Missing controller state for an existing history",
            )
            if (folder / "state.json").exists():
                state = read(folder / "state.json")
                if state["status"] == "running":
                    require(
                        state.get("paused_request") in ("poll", "rejected")
                        and read(root / "sessions" / ident / "paused.json")["state_sha256"]
                        == digest(state),
                        "Reconcile uncertain provider or workspace state before recovery",
                    )
        else:
            if lock["purpose"] == "diagnostic":
                create(folder / "freeze.json", lock)
            create(folder / "intent.json", intent)
        prompt_file = folder / "prompt.md"
        if not prompt_file.exists() and state is None:
            prompt_file.write_text(prompt(intent["task"], lock["conditions"]))
        require(submission.sha(prompt_file) == intent["prompt_sha256"], "Changed instructions")
        yield folder, state


class HeuristicMLAgent(BaseAgent):
    capabilities = AgentCapabilities(atif=True)

    def __init__(
        self,
        *,
        mode="probe",
        case="valid",
        driver=None,
        effort="none",
        profile=None,
        wave=None,
        resume=False,
        window=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        require(mode in ("probe", "external", "registered"), "Unknown author")
        self.mode, self.case, self.driver, self.effort = mode, case, driver, effort
        self.profile, self.wave, self.resume = profile, wave, resume
        self.window = window or RULES["compaction"]["default_window"]

    @staticmethod
    def name():
        return "heuristicml"

    def version(self):
        return RULES["version"]

    async def setup(self, environment):
        require(
            self.context_id is not None and self.context_id == environment.context_id,
            "Unbound trial",
        )

    async def run(self, instruction, environment, context):
        task = environment.environment_name
        root = Path(os.environ["HML_HOME"]).resolve()
        trial = str(self.context_id)
        paths = environment.trial_paths
        registered = self.mode == "registered"
        if registered:
            lock = read(root / "freeze.json")
            registration = classics.Registration(lock)
            freeze = registration.freeze
            require(
                task in registration.tasks
                and self.profile in registration.models
                and type(self.wave) is int
                and 1 <= self.wave <= RULES["attempts_per_cell"],
                "Unregistered position",
            )
            definition = registration.tasks[task]
            model = self.profile
            profile = registration.models[model]
            require(self.model_name == profile["model"], "Wrong model")
            ident = starts.position(model, task, self.wave)
        else:
            definition = audit.Task(package(task))
        origin = linux.origin(root, paths, trial, definition)
        require(instruction == Task(definition.folder).instruction, "Changed instructions")
        fp = read(root / "inputs" / (task + ".json"))
        deployment = probe = None
        if registered:
            deployment = preflight.deployment(root, lock)
            probe = preflight.require_probe(root, lock, model)
            require(
                deployment["images"][task] == origin["image"], "Runtime differs from approved image"
            )
        else:
            model = "script-v1" if self.mode == "probe" else self.model_name
            require(model and not self.resume and self.wave is None, "Invalid unregistered attempt")
            ident = f"{self.mode}-{trial}"
            author = dict(
                mode=self.mode, model=model, effort=self.effort, context_window=self.window
            )
            if self.mode == "probe":
                author["case"] = self.case
            else:
                author["driver"] = self.driver
            lock = classics.manifest(
                root / "inputs",
                {},
                {task: definition},
                purpose="diagnostic",
                conditions=origin["limits"],
                author=author,
            )
            freeze = digest(lock)
        enrolled = lock["tasks"][task]
        require(
            read(paths.lock_path)["task"]["digest"] == enrolled["package_digest"]
            and digest(fp) == digest(enrolled["data"]),
            "Harbor selected another task revision or input commitment",
        )
        facts = await asyncio.to_thread(
            definition.fingerprint, Path(os.environ["HML_DATA"]) / task, definition.checks()
        )
        require(digest(fp) == digest(facts), "Stale inputs")
        intent = classics.author_intent(
            lock,
            freeze,
            ident,
            task,
            model,
            self.wave,
            environment=digest(deployment) if registered else None,
            preflight=probe,
        )
        tools = Tools(environment, intent["scope"])
        with _controller(root, lock, intent, resume=self.resume) as (folder, state):
            terminal = bool(state and state["status"] != "running")
            before = time.time()
            started = await tools.invoke(0, dict(op="start", handoff=terminal))
            require(
                before <= started["guest_utc"] <= time.time(),
                "Guest clock outside controller interval",
            )
            conditions = started["conditions"]
            execution.require_runtime(origin, conditions)
            if registered:
                preflight.require_conditions(conditions)
                origin["admission_sha256"] = starts.admit(
                    root, freeze, ident, trial, paths.trial_dir, resume=self.resume
                )
            if not terminal:
                try:
                    state = await tools.develop(self.author, folder, intent)
                except (Exception, asyncio.CancelledError):
                    state_path = folder / "state.json"
                    if state_path.exists():
                        await tools.invoke(
                            0, dict(op="pause", state_sha256=digest(read(state_path)))
                        )
                    raise
            require(
                digest(read(folder / "state.json")) == digest(state)
                and submission.sha(folder / "prompt.md") == intent["prompt_sha256"],
                "Changed terminal author evidence",
            )
            trajectory = self.logs_dir / "trajectory.json"
            history = atif.export_trajectory(folder, state, lock, self.mode, trajectory)
            source = execution.closure(
                intent, state, conditions, history, submission.sha(trajectory)
            )
            grant = execution.Grant(source, **origin)
            closed = await tools.invoke(0, dict(op="close", grant=vars(grant)))
            require(closed.get("closed") is True, "Missing author closure")
            grant.seal(root)
            context.metadata = grant.reference()
            for field, key in (
                ("input", "input_tokens"),
                ("output", "output_tokens"),
                ("cache", "cached_tokens"),
            ):
                setattr(context, "n_" + field + "_tokens", state["usage"].get(key))

    def author(self, folder, intent, tools):
        if self.mode == "registered":
            accounts = Path(os.environ["HEURISTICML_ACCOUNTS_FILE"])
            require(
                accounts.is_absolute()
                and not accounts.resolve().is_relative_to(folder.parent.parent),
                "Keep accounts outside the study",
            )
            provider = contextlib.nullcontext(
                partial(generate_once, key=api_key(accounts, intent["model"]))
            )
        else:
            command = (
                ["examples.participant.probes:probe", intent["task"], self.case]
                if self.mode == "probe"
                else [self.driver]
            )
            provider = participant.driver(folder, command, self.effort)
        with provider as transport:
            return authoring.develop(
                link=tools,
                folder=folder,
                intent=intent,
                author_trial=str(self.context_id),
                transport=tools.guard(transport),
            )
