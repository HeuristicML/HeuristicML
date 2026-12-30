"""Standard API profiles. Rates are thousandths of the local unit per million."""

from dataclasses import dataclass
from datetime import datetime, timezone

from . import astra, opus, carbon, chat
from .funding import CNY_PER_USD_10000


@dataclass(frozen=True)
class Profile:
    MODEL: str
    EFFORT: str
    client: object
    account: str
    # new input, cache read, output, cache creation, 1-hour cache creation
    rates: tuple
    threshold: int = 0
    long_rates: tuple = ()
    currency: str = "USD"

    def generate(self, *args, **kwargs):
        return self.client.generate(*args, **kwargs, model=self.MODEL, effort=self.EFFORT)

    def native_nanos(self, usage):
        """Exact cost in billionths of the account's original currency."""
        n, out = usage["input_tokens"], usage["output_tokens"]
        read = usage.get("cached_tokens", 0)
        write = usage.get("cache_write_tokens", n - read)
        hour = usage.get("cache_write_1h_tokens", 0)
        thoughts = usage.get("reasoning_tokens")
        if (
            any(type(x) is not int or x < 0 for x in (n, out, read, write, hour))
            or read + write > n
            or hour > write
            or thoughts is not None
            and (type(thoughts) is not int or not 0 <= thoughts <= out)
        ):
            raise ValueError("Inconsistent model usage")
        rates = self.long_rates if self.threshold and n > self.threshold else self.rates
        # Reserve peak prices when the request time is unknown. A weekday
        # holiday in a nominal peak window is conservatively priced at peak.
        if self.account == "DEEPSEEK" and "created_utc_s" in usage:
            stamp = usage["created_utc_s"]
            if type(stamp) is not int or stamp <= 0:
                raise ValueError("Invalid generation timestamp")
            t = datetime.fromtimestamp(stamp, timezone.utc)
            if t.weekday() >= 5 or not (1 <= t.hour < 4 or 6 <= t.hour < 10):
                rates = tuple(x // 2 for x in rates)
        counts = (n - read - write, read, out, write - hour, hour)
        return sum(a * b for a, b in zip(counts, rates, strict=True))

    def price(self, usage):
        # Fixed reporting basis. Round up once per charge, down for each limit.
        # Both ceilings and holds are enforced conservatively in the same units.
        cost = self.native_nanos(usage)
        if self.currency == "CNY":
            cost, divisor = cost * 100, CNY_PER_USD_10000
        elif self.currency == "USD":
            divisor = 100
        else:
            raise ValueError("Unrecognized funding currency")
        return ((cost + divisor - 1) // divisor) / 10_000_000


# The registered subset, its display labels and the attempt count live in rules.json.
# Retain launch clients for historical records and controlled re-evaluation.
PROVIDERS = {
    "astra": astra,
    "opus": opus,
    "carbon": carbon,
    "luna": Profile(
        "gpt-6-luna", "max", astra, "OPENAI", (100, 10, 500, 125, 250), 272000, (200, 20, 750, 250, 500)
    ),
    "haiku": Profile(
        "claude-haiku-5-5",
        "max",
        opus,
        "ANTHROPIC",
        (100, 10, 500, 125, 200),
        100000,
        (500, 50, 2500, 625, 1000),
    ),
    "helium": Profile("gemini-helium", "xhigh", carbon, "GEMINI", (1500, 75, 7500, 1500, 1500)),
    "flash": Profile("deepseek-flash", "max", chat, "DEEPSEEK", (2000, 40, 8000, 2000, 2000), currency="CNY"),
    "m4": Profile("MiniMax-M4", "max", chat, "MINIMAX", (800, 50, 3100, 800, 800)),
    "qwen": Profile("qwen4-max", "xhigh", chat, "QWEN", (10000, 500, 30000, 12500, 20000), currency="CNY"),
}


def account_label(model):
    provider = PROVIDERS[model]
    if isinstance(provider, Profile):
        return provider.account
    return {"astra": "OPENAI", "opus": "ANTHROPIC", "carbon": "GEMINI"}[model]


def validate_roster(models):
    if not models:
        raise ValueError("Empty model selection")
    for key, spec in models.items():
        p = PROVIDERS.get(key)
        if p is None or (p.MODEL, p.EFFORT) != (spec["model"], spec["effort"]):
            raise ValueError(f"Unknown model or incompatible effort for {key}")
