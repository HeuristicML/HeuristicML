# Running research submissions

Run the evaluator on a dedicated, disposable Linux machine. Keep the repository, orchestration process, provider credentials, private references and Docker socket outside the development container. Treat participant input, shell output, generated files and model responses as untrusted. Review source and dependencies before execution. Do not run submitted shell scripts directly on your machine.

The Docker runner removes capabilities, uses a read-only image, disables container networking, restricts processes, CPU and memory and mounts only the current phase's inputs. Use a non-root operator account. Docker access itself is privileged. The runner assumes a trusted host and inspected research code. It does not provide a public sandbox for arbitrary third-party workloads. Host storage, temporary output, nested mounts and resource contention require operator supervision.

The trusted controller may send filtered development feedback to a hosted model. The filter is best effort. Review [data terms and provider handling](DATA.md) for the exact deployment. Do not send private corpora or allow a participant to access the shell that runs the controller. Keep the entire campaign work directory private. It includes native service handles and model messages.

In protocol 0.1.0 the development filter let some short label arrays and individual annotations through. Protocol 0.2.0 adds annotation checks and an aggregate-only VOC development scorer. The filter can still miss disclosures or suppress legitimate output. See the [review decisions](docs/ELIGIBILITY.md#d014--per-example-development-data). Review provider access before giving an author a real dataset. Keep restricted feedback on an approved local system. Read aggregate `metrics.json` alone when summarizing errors. Never send a scoring directory or raw case records to an external service.

For a suspected leak, stop the affected evaluation, preserve local evidence, revoke any affected credentials and report the issue privately to the maintainers. Do not paste secrets or protected examples into an issue.
