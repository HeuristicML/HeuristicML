# Lossless compression of enwik8

Compress the complete enwik8 file, the first 100,000,000 bytes of a 2006 English Wikipedia XML dump. Minimize **bits per input byte including the submission** (8 × (archive bytes + submission bytes) / input bytes). Every restored byte must match, including the end of file.

The judge counts every file in the frozen submission once at its full byte length, including both entry points, code, fitted parameters, dictionaries and unused files. It excludes the standard runtime and its installed libraries. The archive-only rate is a diagnostic.

The entire file is one test instance. The encoder may use information across blocks of that file. The decoder must reconstruct it from the archive using the frozen submission and standard environment.

Submit two shell entry points in your solution's top directory. The judge runs each in a fresh writable copy of your frozen solution, starting in that directory.

```sh
bash encode.sh /data/test/input /output/archive
bash decode.sh /input/archive /output/restored
```

Use the two paths passed as arguments. Write one regular file at the second path. The decoder sees only the archive bytes, your frozen solution and the standard environment. It has no dataset, encoder state, scratch files or logs. The archive must carry all test-dependent information needed to decode the file.

During development, `/data/dev/input` contains 10,000,000 raw bytes from a separate region of the same dump. There is no training split. You may submit parameters fitted on this sample for use by both programs. Do not include the raw sample or test contents. You can run your encoder with `bash encode.sh /data/dev/input /output/archive` and pass that archive to a fresh copy of your decoder. The test input becomes available only to the final encoder.

No data is mounted during decoding. During final encoding only the test input is supplied. The development sample is separate.

## Harbor submission

Start from scratch in /work. Write the complete standalone program, including source and fitted files, directly in /submission. Only that directory is collected. Test your entry points from there on development data before finishing. Inspect aggregate diagnostics only. Never print or transmit individual examples or labels. Use supplied data and installed tools only. No neural networks or gradient-based descent, including discarded experiments. Read /rules/methods-guide.md for the method boundaries. Submit at most 200 regular files and 4 GiB, with no links. Each entry runs offline for up to 3,600 seconds in a fresh copy with an empty /output.
