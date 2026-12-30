# Bidirectional image and caption retrieval on Flickr8k

Given a pool of photographs and a separate pool of English descriptions, rank all captions for each image and all images for each caption. Each image has five correct captions and each caption has one correct image. Identical strings at different positions are distinct caption instances. Use no neural networks or gradient descent at any stage.

Training has 6,000 images. Development and test have 1,000 images each. For split `s` in `train`, `dev`, the files are

- `/data/s/input/images/0000.png`, `0001.png`, …, in zero-based index order, RGB at original resolution
- `/data/s/input/captions.json`, a flat JSON list of strings
- `/data/s/owners.json`, a JSON list of integers where entry j is the image index for caption j

The test pool appears only in the final run. Read it from `TEST_DIR` (default `/data/test`), which contains `images/` and `captions.json` in the same format. The two pools are independently shuffled. Submit a standalone solution launched by `bash run.sh` without arguments. Write `/output/scores.npy` with NumPy, a finite float32 or float64 array of shape (1000, 5000). Entry [i, j] scores image i against caption j. Larger values indicate a stronger match. Ties favor the smaller candidate index.

Maximize **mean recall (%)** across both directions at K = 1, 5 and 10, weighting all six numbers equally. Image-to-text recall counts an image as a hit if at least one of its five captions appears in that row's top K. Text-to-image recall counts a caption as a hit if its image appears in that column's top K.

For a rehearsal with visible answers, run `TEST_DIR=/data/dev/input bash run.sh` and compute the same six recalls against `/data/dev/owners.json`. Keep development labels out of fitting when estimating performance on development.
