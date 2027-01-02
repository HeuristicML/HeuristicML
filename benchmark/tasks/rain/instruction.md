# SEVIR radar nowcasting

Predict the next hour of NEXRAD vertically integrated liquid (VIL) over a 384 × 384 km region. Each input is 13 consecutive 384 × 384 frames at five-minute intervals, in chronological order. Forecast all 12 subsequent frames from +5 to +60 minutes. Use the original encoded VIL scale of 0–255.

The labeled examples are paired by filename in `/data/train/input/*.npy` and `/data/train/target/*.npy`. Development data have the same layout under `/data/dev`. Arrays have dtype uint8 and shape (time, height, width). The splits are chronological by event. Training includes multiple windows per event. Each test run contains a single window per event. You may predict all 12 lead times together using that event's 13 input frames and what you learned from the labeled data.

Submit a standalone directory with `run.sh`. Running `bash run.sh` in that directory must process every `$TEST_DIR/input/*.npy` with TEST_DIR defaulting to `/data/test`. Write exactly one ordinary NumPy .npy file per input directly into `/output`, with the identical filename and shape (12, 384, 384). Use uint8, float32 or float64 with finite values in [0,255]. Do not write other files to that directory. For development, use `TEST_DIR=/data/dev bash run.sh`. Targets are in `/data/dev/target`. Test inputs are available only at evaluation.

Maximize **CSI-M**. At each threshold 16, 74, 133, 160, 181 and 219, classify a pixel as positive if its value is greater than or equal to the threshold. Pool counts across all examples, lead times and pixels. Compute hits / (hits + misses + false alarms + 0.0001) separately for each threshold, then take the unweighted mean of these six scores. We also report mean squared error for values divided by 255.

Forecast each test event independently. Do not use other test histories for fitting or adapting predictions. The pilot has 576 train windows, 32 development windows and 256 hidden forecasts, each from a distinct test event.

## Harbor submission

Start from scratch in /work. Write the complete standalone program, including source and fitted files, directly in /submission. Only that directory is collected. Test your entry points from there on development data before finishing. Inspect aggregate diagnostics only. Never print or transmit individual examples or labels. Use supplied data and installed tools only. No neural networks or gradient-based descent, including discarded experiments. Read /rules/methods-guide.md for the method boundaries. Submit at most 200 regular files and 4 GiB, with no links. Each entry runs offline for up to 3,600 seconds in a fresh copy with an empty /output.
