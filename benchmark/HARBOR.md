# Bring a Harbor agent

After [image and data preparation](README.md#prepare-a-public-deployment), run the source directory directly from the repository root.

```sh
harbor run -p benchmark/tasks/translation -a "$AGENT" -m "$MODEL"
```

Use a Harbor name such as `terminus-2` or your existing `module.path:ClassName`. Keep your model connection, tools, context handling and control loop. The public task does not import an agent, implement a provider, generate a job configuration or require a registration. Use a trusted host agent. The Docker deployment provides an offline development shell with train and dev files, an empty `/submission`, a writable `/output` and the rule guide. Only the files under `/submission` become candidates. A sidecar snapshots the closed directory, including executable bits, before Harbor transfers the artifact into its separate verifier.

## Three different claims

| Claim | Required evidence |
|---|---|
| Performance of this submitted program | The measured task and data, program identity, environment, execution outcome and metric. Read Harbor's trial result and `verifier/measurement.json`. The measurement is unreviewed. |
| Compliance of the method | Complete development evidence including discarded computations, origin of fitted assets, allowed information and independent review. A clean final tree and a trajectory file alone cannot establish this. |
| Eligibility for a controlled comparison | Prior registration, the original authorized measurement, comparable opportunity and deployment evidence, all attempts and method decisions. An outside result cannot be promoted retrospectively. |

## Deployment limits

The participant containers have no external network or model credentials. A host-side agent can use its model endpoint. For agents that install tools during setup, preinstall their requirements in a matching offline development image. Agents that need unrestricted network or raw example access are outside this profile. Never add Docker sockets, private references or operator keys to the author image.

**A network-disabled container cannot prevent an agent on the host from transmitting terminal contents.** Require an approved inference boundary for the dataset. Use local inference where necessary. If using external inference, enforce outbound data controls before sending observations and retain the incident record if a rule is breached. Instructions alone cannot enforce the boundary. The public task cannot filter arbitrary agents' provider calls. The controlled reference agent applies its own best-effort feedback filter. No filter demonstrates universal compliance.

The public profile supports cooperative research on a trusted Docker installation. Use a fresh `HML_HOME` and volume prefix for each deployment. Protect job artifacts like the original data, especially compression archives. Other providers need equivalent data isolation, handoff, resource and failure tests.

## Reference harness

The [controlled agent](hlbench/agent.py) separately implements the paper's timed tools and nomination protocol. The [external model driver](examples/participant/README.md) plugs a model into that loop. Use `HML_PROFILE=study` only with the trusted controller, its approved images and its own private storage.
