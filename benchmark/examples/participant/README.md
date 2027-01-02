# Evaluate your own model on ML Classics 0.4.0

Use the [Harbor setup](../../README.md#try-one-job) and prepare the selected task. The [reference deployment](../../CPU.md) supplies private volumes. Use measured paper limits for a matched study.

## Connect a model

Provide a trusted, importable Python factory, for example `my_adapter:make_driver`. Harbor's controller starts a separate [driver process](../../hlbench/_driver.py) for each attempt. The factory takes no arguments and returns a callable. Use only the messages and tools supplied for each request. Declare the verified usable context window with `--window TOKENS` (default 1,000,000). Keep the same model and effort for summaries. Keep credentials, service configuration, continuation handles and authorization in the operator adapter. Never load code supplied by a participant as a host adapter.

```python
def make_driver():
    client = create_authorized_client()  # Operator implementation.

    def generate(event):
        if event["reset"]:
            client.start_fresh()
        elif event["retry"]:
            client.restore_last_valid_parent()
        return client.reply(event["message"], event["tools"], event["limit"])

    return generate
```

[Script](demo.py) is a key-free translation example. With approved translation inputs, use

```sh
python -m hlbench job external --task translation --model script-v1 --effort none \
  --driver examples.participant.demo:Script --out "$HML_HOME/external.json"
harbor run -c "$HML_HOME/external.json"
python -m hlbench result "$HML_HOME/jobs/external"
```

The native trial contains the private grade. The result reader withholds the score until [review](../../README.md#method-review). Preserve `attempts/ID`, `sessions/ID`, the private records and the job together. For a real model supply the operator's driver and served identity. The driver runs on a trusted host. It must never be supplied by an untrusted participant.

### Wire contract · jsonl-v3

1. Wait for a `generate` event. It contains `turn`, `reset`, `retry`, `purpose`, `message`, `tools` and `limit`. On `reset: true`, start fresh without any prior provider state. Otherwise, on `retry: true`, discard the last failed generation and its input and send the supplied replacement input against the last valid parent. Never re-execute a tool. For an ordinary continuation, append the supplied message. For `role: user`, forward `text`. For `role: tool`, forward each `results` item by `id` and `name` with its exact `output` string. That string includes the result and clock. The first message contains the rules and task. For `purpose: action`, expose the five supplied functions. Forward `clock.background_job` and `clock.job_notifications` intact. For `purpose: summary`, expose no tools and return the summary in `text` with `calls: []`. Both the summary request and the subsequent action start fresh. Respect the per-request limit and report usage for both.
2. Request one response, with at most `limit` output tokens including reasoning. Return one JSON-serializable dictionary. The driver adds `turn` and writes one UTF-8 line of at most 8 MiB. This message limit applies to the JSON line only. Pass paths to `nominate` for source and binary parameters already in `/work` (up to 4 GiB combined in 200 regular files). Never put file payloads into a tool response. The following is an illustrative response for a local model.
3. Return control to the driver. It handles the final `end` event and closes the adapter before grading. It never forwards hidden scores.

```json
{"turn":1,"model":"my-model-v1","effort":"high","status":"completed","usage":{"input_tokens":1800,"output_tokens":75,"reasoning_tokens":30},"calls":[{"id":"call-1","name":"shell","arguments":{"command":"wc -l /data/train/source.de","seconds":10,"background":false}}]}
```

Use `shell(command, seconds, background)` and `job(id, action, seconds)` as described in [the author contract](../../suites/ml-classics/participant.md#development-and-delivery). The returned `job_id` identifies a command within the attempt. A provider tool-call ID identifies one exchange. Do not implement background work in the adapter or add polling calls. The controller collects completion automatically.

- `model` and `effort` must match the CLI labels exactly. Use a pinned served model ID and the configured effort, including `none` if applicable. Record whether effort was returned or only requested. Optional `text` holds visible assistant text. Exclude private reasoning, raw service responses and credentials.
- `status` is `completed`, `incomplete`, `failed`, `context_overflow` or `refused`. Send all requested calls, including zero or multiple calls. Each has a string `id`, string `name` and decoded `arguments`. Use `null` for unparseable arguments. A completed response needs one valid action to execute. Invalid model actions still consume a turn. Use `incomplete` for output truncation. Use `context_overflow` only for a confirmed context limit with a usage receipt. Failed actions produce a correction. See the [recovery policy](../../suites/ml-classics/METHODS.md#automatic-context-compaction). A refusal ends the attempt.
- Report nonnegative integer `input_tokens` and `output_tokens`, including cache use in input and reasoning in output. Optional counters are `cached_tokens`, `cache_write_tokens`, `reasoning_tokens` and `context_tokens`. Supply the total context estimate if the provider reports only incremental usage. Otherwise the controller uses input plus output.
- The operator verifies model access and identity. Return token counts without a price.

### Interruptions

A confirmed terminal refusal with no token counts may return `"status": "refused", "usage": null, "calls": []` alongside the usual identity and turn fields. It ends development with the current nomination. Never represent an ambiguous disconnect or a missing response this way.

Never blindly retry a call or tool. Inspect the private state on a missing response, disconnect or invalid envelope. An adapter interruption fails the Harbor trial. The most recent completed nomination remains recorded. This single-session bridge has no automatic retry, resume or excluded downtime.

## What a lab can compare

The [model transport](../../hlbench/participant.py) feeds the same [authoring loop](../../hlbench/authoring.py) as a registered model. Record provider identity, effort, window, generation settings, data and environment evidence. External trials have no registered position. Report all starts, delivery, eligibility, native scores and failures. Use the frozen study protocol for a registered comparison.
