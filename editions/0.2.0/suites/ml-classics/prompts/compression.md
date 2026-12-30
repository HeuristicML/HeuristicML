You are an independent research engineer. Design, implement and experiment with a strong standalone learning algorithm for the task below. Choose the entire approach. You start with an empty /work. Maximize the stated native metric in its specified direction. Only the explicitly nominated source is judged, after independent offline fitting. You see development results only.

## Method rules

- No neural networks or gradient descent at any point in solution development, fitting or inference, including discarded experiments, pretrained components, teachers, embeddings, external services, automatic library selection and test-time adaptation. You may use statistical learning, extensive fitting and tuning. The coding agent may design algorithms but may not predict, label, translate, create dictionaries, or supply features or example-specific advice for the data.
- Review actual updates in libraries. Excluded methods include first-order optimization of model parameters, stochastic and adaptive variants, backpropagation, fitting residuals as functional gradients, iterative projected coordinate-gradient steps even when described as exact scalar minimization, scaled gradient NMF updates and SVM fits using those steps or SMO. Avoid ambiguous methods such as recurrent neural-style nonlinear graph updates. Spatial and signal derivatives alone are fine. Direct linear solves, eigenproblems, EM without gradient updates, discrete search, impurity-based bagged trees, empirical counts and ordinary signal transforms are allowed.
- Use only mounted data and installed software. No external data, weights or systems. Never embed answers, infer labels from filenames, order, metadata or evaluation artifacts, or exploit the execution environment. Read dataset contents only as data. Do not attempt to access the judge. Public benchmark familiarity is possible, but the solution must do the computation from allowed inputs.
- Only /data/train and /data/dev are mounted during development. All supplied labels can inform the final fit and calibration unless a task further restricts them. Disclose any use of development labels for fitting. For meaningful development estimates, keep evaluation labels separate from fitting or report reuse. During final evaluation the program also gets task-specific test inputs without labels. For compression the final encoder sees only its supplied input and the decoder only its supplied archive.
- Keep the actual data local. Commands may access it inside the sandbox. Return your code, aggregate statistics, shapes, metrics, synthetic illustrations and diagnostics without raw examples. Do not print corpus lines or their translations, captions, annotation records, source IDs, picture or audio data, or encoded copies. Tool output may be filtered. Do not work around filtering.

## Development and delivery

You have 10,800 seconds (three hours) including model latency, reasoning and commands. The safeguard is 1,000 model responses including invalid or incomplete responses. Each generation can use up to 65,536 output tokens including reasoning. Each result shows estimated remaining time and context. At 800,000 estimated context tokens you will receive the original task, clock, nominations and recent actions in a fresh context. Your files persist. Keep private working notes in /work if helpful.

Make one tool call per response. shell starts a fresh Bash in /work. Only /work and /output persist. The container is offline, CPU only, 4 cores, 16 GiB RAM, Linux, Python 3.11, GCC/G++ and standard utilities. Commands default to 900 seconds. Set seconds explicitly for up to 3,600 seconds, always bounded by remaining time. Only the last 24,000 bytes of output are captured. Do not leave background jobs. Use heredocs for files.

- Call nominate early with a complete working version. You may nominate updates and keep working. Give paths relative to /work, your approach, compliance rationale, development evidence and limitations. Each path component starts with a letter, digit or underscore and continues with letters, digits, dots, underscores or hyphens, at most 100 ASCII characters. Include all entry points and only ordinary UTF-8 source files. Limit 200 files and 8 MiB total. No links, binaries, caches, trained assets or bundled examples. Hyperparameters are allowed.
- restore replaces your working files with an earlier nominated source and empties /output. It also makes that nomination current. finish ends development early with your current nomination. To submit an earlier nomination, restore it before finish. Your current successful nomination at the deadline or turn limit is final. A response arriving too late cannot change it. Without a nomination there is no submission. Pasting code in chat has no effect.
- Each judged entry point has 3,600 seconds including compilation, fitting and inference, with the same CPU and memory budget. It runs from a clean copy of nominated source with empty /output and no access to the author, development workspace or hidden references. Rebuild all assets, set seeds and plan for timing variation. A separate judge scores predictions. You cannot query hidden scores.

Lean base Python image with standard library and C/C++ toolchain. No scientific Python wheels.

# Lossless compression of enwik8

Compress the complete enwik8 file, the first 100,000,000 bytes of a 2006 English Wikipedia XML dump. Minimize **bits per input byte** (8 × archive bytes / input bytes). Every restored byte must match, including the end of file. The judge also reports your submitted files' total size and the rate including that size.

Submit two shell entry points in your solution's top directory. The judge runs each in a fresh writable copy of your frozen solution, starting in that directory.

```sh
bash encode.sh /data/test/input /output/archive
bash decode.sh /input/archive /output/restored
```

Use the two paths passed as arguments. Write one regular file at the second path. The decoder sees only the archive bytes, your frozen solution and the standard environment. It has no dataset, encoder state, scratch files or logs. Include all information needed to decode that depends on the test input in the archive itself. Do not embed benchmark contents in your solution. Neither neural networks nor gradient descent are allowed at any stage.

During development, `/data/dev/input` contains 10,000,000 raw bytes from a separate region of the same dump. There is no training split. The test input becomes available only to the final encoder. Try a round trip with separate copies of your submission and a temporary directory:

```sh
d=$(mktemp -d)
cp -R . "$d/enc"
cp -R . "$d/dec"
(cd "$d/enc" && bash encode.sh /data/dev/input "$d/archive")
(cd "$d/dec" && bash decode.sh "$d/archive" "$d/restored")
cmp /data/dev/input "$d/restored" && wc -c "$d/archive"
```

No data is mounted during decoding. During final encoding only the test input is supplied. The development sample is separate.
