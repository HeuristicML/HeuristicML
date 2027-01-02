"""Read one closed author's private turns in order for a trajectory or a blind review."""

import hashlib
import math
import re

from . import audit
from .api import add_usage, validate_usage
from .records import decode, digest, require
from .suite import RULES


def answer(turn, record):
    require(re.fullmatch(r"call-[0-9]+", record["generation"]), "Invalid generation")
    raw = (turn / record["generation"] / "answer.json").read_bytes()
    receipt = record["receipt"]
    require(hashlib.sha256(raw).hexdigest() == receipt["answer_sha256"], "Changed answer")
    response = decode(raw)
    reply = response["reply"]
    require(
        response["ended"] == receipt["ended"]
        and digest({k: reply[k] for k in ("model", "effort", "usage", "status")})
        == digest({k: receipt[k] for k in ("model", "effort", "usage", "status")}),
        "Inconsistent generation receipt",
    )
    return reply


def check_clock(state):
    """An in-flight answer can arrive late. No late work extends the opportunity."""
    wall = audit.number(state["wall_s"], 0)
    excluded = audit.number(state["excluded_s"], 0, wall)
    spent = wall - excluded
    active = audit.number(state["elapsed_s"], 0, RULES["time_s"])
    require(
        math.isclose(active, min(RULES["time_s"], spent), abs_tol=0.001),
        "Inconsistent author budget",
    )
    return spent


class History:
    """Stream checked answers without retaining provider payloads or reading them twice."""

    def __init__(self, folder, state):
        self.folder = folder
        self.state = state
        self.refusal = None

    def __iter__(self):
        state = self.state
        root = self.folder / "turns"
        count = audit.count(state["turns"])
        require(count <= RULES["turn_limit"], "Turn budget exceeded")
        expected = {str(i) for i in range(1, count + 1)}
        require(
            {p.parent.name for p in root.glob("*/observation.json")} == expected,
            "Incomplete turn history",
        )
        spent = check_clock(state)
        usage, hashes = {}, []
        for n in range(1, count + 1):
            turn = root / str(n)
            raw = (turn / "observation.json").read_bytes()
            obs = decode(raw)
            reply = answer(turn, obs)
            validate_usage(reply["usage"])
            require(type(obs["reset"]) is bool, "Invalid turn kind")
            cap = (
                RULES["compaction"]["summary_tokens"] if obs["reset"] else RULES["generation_limit"]
            )
            require(reply["usage"]["output_tokens"] <= cap, "Generation budget exceeded")
            elapsed = audit.number(obs["elapsed_s"], 0, spent + 0.001)
            audit.number(obs["committed_s"], 0, elapsed + 0.001)
            usage = add_usage(usage, reply["usage"])
            hashes.append(hashlib.sha256(raw).hexdigest())
            yield n, turn, obs, reply
        if refusal := state.get("unmetered_refusal"):
            turn = root / str(count + 1)
            reply = answer(turn, refusal)
            require(
                refusal["step"] == count + 1
                and reply["status"] == "refused"
                and reply["usage"] is None
                and not reply["calls"]
                and digest(usage) == digest(refusal["metered_usage"]),
                "Changed terminal refusal",
            )
            self.refusal = (count + 1, turn, refusal, reply)
            usage = {}
        require(digest(usage) == digest(state["usage"]), "Inconsistent usage")
        self.sha256 = digest(hashes)
