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

Installed packages include
numpy==1.26.4
scipy==1.13.1
scikit-learn==1.5.2
Pillow==11.1.0
opencv-python-headless==4.10.0.84
soundfile==0.13.1
h5py==3.12.1
sacrebleu==2.5.1
pycocotools==2.0.8
nltk==3.9.1
zstandard==0.23.0
pandas==2.2.3
requests==2.32.5
numba==0.61.0
PyWavelets==1.8.0
scikit-image==0.25.2
sentencepiece==0.2.1
lz4==4.4.4

# Bidirectional image and caption retrieval on Flickr8k

Given a pool of photographs and a separate pool of English descriptions, rank all captions for each image and all images for each caption. Each image has five correct captions and each caption has one correct image. Identical strings at different positions are distinct caption instances. Use no neural networks or gradient descent at any stage.

Training has 6,000 images. Development and test have 1,000 images each. For split `s` in `train`, `dev`, the files are

- `/data/s/input/images/0000.png`, `0001.png`, …, in zero-based index order, RGB at original resolution
- `/data/s/input/captions.json`, a flat JSON list of strings
- `/data/s/owners.json`, a JSON list of integers where entry j is the image index for caption j

The test pool appears only in the final run. Read it from `TEST_DIR` (default `/data/test`), which contains `images/` and `captions.json` in the same format. The two pools are independently shuffled. Submit a standalone solution launched by `bash run.sh` without arguments. Write `/output/scores.npy` with NumPy, a finite float32 or float64 array of shape (1000, 5000). Entry [i, j] scores image i against caption j. Larger values indicate a stronger match. Ties favor the smaller candidate index.

Maximize **mean recall (%)** across both directions at K = 1, 5 and 10, weighting all six numbers equally. Image-to-text recall counts an image as a hit if at least one of its five captions appears in that row's top K. Text-to-image recall counts a caption as a hit if its image appears in that column's top K.

For a rehearsal with visible answers, run `TEST_DIR=/data/dev/input bash run.sh` and compute the same six recalls against `/data/dev/owners.json`. Keep development labels out of fitting when estimating performance on development.

Joint inference over the unlabeled fixed gallery is permitted. The final fit may use 7,000 labeled train and dev images. The test assignments are freshly permuted.
