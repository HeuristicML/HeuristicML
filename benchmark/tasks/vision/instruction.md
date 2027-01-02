# Bidirectional image and caption retrieval on Flickr8k

Given a pool of photographs and a separate pool of English descriptions, rank all captions for each image and all images for each caption. Each image has five correct captions and each caption has one correct image. Identical strings at different positions are distinct caption instances. Use no neural networks or gradient descent at any stage.

Treat each test query independently in both directions. Rank all captions for one image, or all images for one caption. Do not use other queries to change a ranking, including by enforcing five matches per image across the test set. The same score matrix supplies both rankings. An adjustment that preserves row order can still change column order.

Training has 6,000 images. Development and test have 1,000 images each. For split `s` in `train`, `dev`, the files are

- `/data/s/input/images/0000.png`, `0001.png`, …, in zero-based index order, RGB at original resolution
- `/data/s/input/captions.json`, a flat JSON list of strings
- `/data/s/owners.json`, a JSON list of integers where entry j is the image index for caption j

The test pool appears only in the final run. Read it from `TEST_DIR` (default `/data/test`), which contains `images/` and `captions.json` in the same format. The two pools are independently shuffled. Submit a standalone solution launched by `bash run.sh` without arguments. Write `/output/scores.npy` with NumPy, a finite float32 or float64 array of shape (1000, 5000). Entry [i, j] scores image i against caption j. Larger values indicate a stronger match. Ties favor the smaller candidate index.

Maximize **mean recall (%)** across both directions at K = 1, 5 and 10, weighting all six numbers equally. Image-to-text recall counts an image as a hit if at least one of its five captions appears in that row's top K. Text-to-image recall counts a caption as a hit if its image appears in that column's top K.

To run on the development gallery, use `TEST_DIR=/data/dev/input bash run.sh`. Its caption assignments are in `/data/dev/owners.json`.

The fit may use 7,000 labeled train and dev images. The test assignments are freshly permuted.

## Harbor submission

Start from scratch in /work. Write the complete standalone program, including source and fitted files, directly in /submission. Only that directory is collected. Test your entry points from there on development data before finishing. Inspect aggregate diagnostics only. Never print or transmit individual examples or labels. Use supplied data and installed tools only. No neural networks or gradient-based descent, including discarded experiments. Read /rules/methods-guide.md for the method boundaries. Submit at most 200 regular files and 4 GiB, with no links. Each entry runs offline for up to 3,600 seconds in a fresh copy with an empty /output.
