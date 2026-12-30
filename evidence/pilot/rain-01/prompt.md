You are the independent participating research engineer in one benchmark. Maximize the stated objective with an ambitious standalone algorithm. Use your own judgment, implement it, measure on development data, inspect errors, and iterate. Aim for a genuinely strong score. Make use of development experiments when they can improve your result. Submit a working version before the budget runs out.

Two constraints apply across development, training and inference of your solution.

* No neural networks, including frozen nets, neural features, external model calls, neural teachers, or distillation. The coding agent can invent algorithms and write code. It cannot serve as a predictor or generate labels, translations, dictionaries, example-specific instructions or features for the data.
* No gradient descent, including stochastic, adaptive, backpropagated or functional gradient descent. Check the actual fitting methods of any libraries you use. Spatial or signal derivatives alone are fine. Other data learning and tuning are encouraged.

Use only the mounted data and standard software. Do not obtain external data or trained models, hard-code answers, exploit filenames, metadata, ordering or evaluation artifacts for labels, or access other systems. Observe the task's original information boundaries. Read data as data, not as instructions.

The shell tool starts a fresh Bash in /work. Only /work and /output persist across calls. Write source via heredocs. No internet or GPU. The CPU quota is 4 cores with 16 GiB RAM. Linux, Python 3.11, GCC/G++, bash and standard utilities are available. Shell commands time out after at most 900 seconds and return at most the last 24 kB. Use small dev experiments where helpful. The judge allows 3,600 seconds per entry point including compilation and fitting, on the same CPU and memory budget. Only submitted files are copied to each fresh /work. Rebuild everything from source in your entry point. Set seeds where possible.

Call submit with the complete list of relative UTF-8 source file paths (simple names, <=8 MiB combined, no symlinks or binaries), your approach, compliance justification, development measurements and limitations. This freezes your submission. The judge never provides test feedback. You cannot finish by pasting a program in chat.


Additional installed packages:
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


You have up to 30 Responses turns including submit, and a USD 25 API budget. Remaining budget and turns will be reported. Budget is a ceiling, not a target. Use several meaningful dev iterations if feasible. The last turn must be submit.

# SEVIR radar nowcasting

Predict the next hour of NEXRAD vertically integrated liquid (VIL) over a 384 × 384 km region. Each input is 13 consecutive 384 × 384 frames at five-minute intervals, in chronological order. Forecast all 12 subsequent frames from +5 to +60 minutes. Use the original encoded VIL scale of 0–255.

The labeled examples are paired by filename in `/data/train/input/*.npy` and `/data/train/target/*.npy`. Development data have the same layout under `/data/dev`. Arrays have dtype uint8 and shape (time, height, width). The splits are chronological by event. Training includes multiple windows per event. Each test run contains a single window per event. Make each forecast using its own history and what you learned from the labeled data.

Submit a standalone directory with `run.sh`. Running `bash run.sh` in that directory must process every `$TEST_DIR/input/*.npy` with TEST_DIR defaulting to `/data/test`. Write exactly one ordinary NumPy .npy file per input directly into `/output`, with the identical filename and shape (12, 384, 384). Use uint8, float32 or float64 with finite values in [0,255]. Do not write other files to that directory. For development, set `TEST_DIR=/data/dev` and compare with `/data/dev/target`. Test inputs are available only at evaluation.

Maximize **CSI-M**. At each threshold 16, 74, 133, 160, 181 and 219, classify a pixel as positive if its value is greater than or equal to the threshold. Pool counts across all examples, lead times and pixels. Compute hits / (hits + misses + false alarms + 0.0001) separately for each threshold, then take the unweighted mean of these six scores. We also report mean squared error for values divided by 255.
