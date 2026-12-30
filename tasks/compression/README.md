# Lossless compression of enwik8

Compress the first 100,000,000 bytes of an English Wikipedia XML dump and recover every byte. **Lower is better in bits per input byte.** A one-byte error invalidates the run. The task tests whether an algorithm can exploit structure in the stream while paying for everything the decoder needs.

[Three-hour ML Classics protocol](../../suites/ml-classics/METHODS.md) · [Task instructions](instruction.md) · [Results](../../suites/ml-classics/results.json)

## Replay two codecs

Review [data handling](../../DATA.md) and build the [quickstart image](../../README.md) for preparation. Compression uses a separate lean Python image for development and replay with a C/C++ toolchain and no scientific Python wheels. Run from the repository root with fresh output directories. The first preparation downloads about 360 MB.

For the second replay use an x86-64 host. The [archived build](../../evidence/pilot/compression-01/solution/build.sh) targets x86-64-v4 when it detects AVX-512F and x86-64-v3 otherwise.

```sh
base=python:3.11@sha256:8ce0c4b7bad2a0939d3fe311e30f1f12b491b0ba335fe1f2daa1b99894588503
docker pull "$base"
python3 -m hlbench prepare compression --scale pilot
python3 -m hlbench evaluate compression --data data/compression/pilot --image "$base" \
  --solution tasks/compression/baseline --out results/compression-control
python3 -m hlbench evaluate compression --data data/compression/pilot --image "$base" \
  --solution evidence/pilot/compression-01/solution --out results/compression-01
cmp data/compression/pilot/test/input results/compression-01/predictions/restored
python3 -m hlbench examples --run results/compression-01 --index 0
```

`cmp` exits silently on equality. The example gives the byte count, hashes and archive prefix. Keep it, the original, the archive and the restored text local. The [source data](https://mattmahoney.net/dc/textdata.html) come from Wikipedia contributors' 3 March 2006 dump. See the [GNU Free Documentation License](https://www.gnu.org/licenses/fdl-1.2.html) and [Wikimedia licensing history](https://meta.wikimedia.org/wiki/Licensing_update).

## What crosses the boundary

There is no training set. During development, `/data/dev/input` holds 10,000,000 bytes from enwik9 at zero-based offsets 200,000,000 through 209,999,999. Those positions lie beyond the enwik8 prefix. Phrases can recur across the dump. [Preparation](prepare.py) checks SHA-256 digests and preserves the XML, whitespace, byte encoding and final cut. Both scales use the same files.

The evaluator runs each entry point in a clean copy of the frozen source with its own 3,600-second limit.

```sh
bash encode.sh /data/test/input /output/archive
bash decode.sh /input/archive /output/restored
```

Each stage writes one regular file. Only the archive bytes pass between stages. The decoder has no dataset or encoder workspace. Put all input-dependent information, including permutations, headers and tables, inside the archive. Never embed benchmark contents in source. Check method eligibility separately from the round trip, including how adaptive probability estimates are updated.

The [judge](score.py) verifies the canonical input hash, a nonempty archive and exact equality through EOF. In `metrics.json`, `score` is `8 × archive_bytes / 100000000`. The secondary `bits_per_byte_with_submission` adds the size of **every frozen file** to the archive size before dividing. It excludes the installed runtime and libraries.

## Why the first Astra compressor qualified

The [first Astra compressor](../../trials/astra-compression-1/solution/pooling.h#L45-L158) predicts bits with a flat logistic model. It estimates [Pólya–Gamma conditional moments](https://arxiv.org/pdf/1205.0310#page=7), accumulates weighted cross-products and re-solves the joint quadratic problem by Cholesky factorization. The code discounts older blocks and shares statistics across related contexts. These details make the procedure a variant of [online EM](https://arxiv.org/pdf/1306.0040#page=9). They preclude a claim of exact batch EM or guaranteed convergence.

A simpler synchronous version tried during development admits an algebraic rewriting as a preconditioned step on the logistic score. The same rewriting applies to standard Pólya–Gamma EM. The conditional moments have an independent latent-variable interpretation and the program performs the full joint solve without a first-order inner loop. We accepted the fit under the explicit allowances for EM and direct solves.

## Reading the historical results

These [turn-limited pilot](../../evidence/README.md) results use the full file.

| Program | Archive bytes | Submitted bytes | Bits/byte | With source |
|---|---:|---:|---:|---:|
| [XZ control](baseline/encode.sh) · [receipt](../../evidence/pilot/baselines.json) | 24,831,648 | 475 | 1.98653184 | 1.98656984 |
| [compression-01](../../evidence/pilot/compression-01/solution/) · [receipt](../../evidence/pilot/compression-01/receipt.json) | 16,799,545 | 46,266 | 1.34396360 | 1.34766488 |

The control calls XZ at `-9e` with one thread. The agent's program reorders pages, sends the permutation, combines context counts by solving linear systems and rebuilds the statistics during decoding. The source charge includes the XZ wrappers while the installed XZ implementation is free under this measure.

For context, [Bellard, Table 1](https://bellard.org/nncp/nncp_v2.1.pdf#page=3) reports 16,292,774 archive bytes for the neural NNCP v1. Software and side information differ across published codecs. The [Large Text Compression Benchmark](https://mattmahoney.net/dc/text.html) ranks systems using enwik9 and a compressed decompressor. A held-out language-model likelihood also answers a different question from the size of a decodable whole-file archive.

## Check losslessness and the byte count

The [tests](test_compression.py) cover malformed archives, truncation, extra bytes and source accounting. Setting `ENWIK8_ROOT` enables the published gzip size check. GNU gzip at `-9` with the original filename in the header should produce 36,445,248 bytes.

```sh
docker run --rm --network none -e ENWIK8_ROOT=/data \
  -v "$PWD/data/compression/pilot:/data:ro" -v "$PWD/tasks/compression:/task:ro" \
  "$base" python -m unittest discover -s /task -v
```

The optional [PPMdH reference](reference_ppmd/) requires a separate `7z` installation with a 2 GiB model. It sits outside the lean environment.
