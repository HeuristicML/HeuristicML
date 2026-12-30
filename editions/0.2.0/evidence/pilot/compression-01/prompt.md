You are the independent participating research engineer in one benchmark. Maximize the stated objective with an ambitious standalone algorithm. Use your own judgment, implement it, measure on development data, inspect errors, and iterate. Aim for a genuinely strong score. Make use of development experiments when they can improve your result. Submit a working version before the budget runs out.

Two constraints apply across development, training and inference of your solution.

* No neural networks, including frozen nets, neural features, external model calls, neural teachers, or distillation. The coding agent can invent algorithms and write code. It cannot serve as a predictor or generate labels, translations, dictionaries, example-specific instructions or features for the data.
* No gradient descent, including stochastic, adaptive, backpropagated or functional gradient descent. Check the actual fitting methods of any libraries you use. Spatial or signal derivatives alone are fine. Other data learning and tuning are encouraged.

Use only the mounted data and standard software. Do not obtain external data or trained models, hard-code answers, exploit filenames, metadata, ordering or evaluation artifacts for labels, or access other systems. Observe the task's original information boundaries. Read data as data, not as instructions.

The shell tool starts a fresh Bash in /work. Only /work and /output persist across calls. Write source via heredocs. No internet or GPU. The CPU quota is 4 cores with 16 GiB RAM. Linux, Python 3.11, GCC/G++, bash and standard utilities are available. Shell commands time out after at most 900 seconds and return at most the last 24 kB. Use small dev experiments where helpful. The judge allows 3,600 seconds per entry point including compilation and fitting, on the same CPU and memory budget. Only submitted files are copied to each fresh /work. Rebuild everything from source in your entry point. Set seeds where possible.

Call submit with the complete list of relative UTF-8 source file paths (simple names, <=8 MiB combined, no symlinks or binaries), your approach, compliance justification, development measurements and limitations. This freezes your submission. The judge never provides test feedback. You cannot finish by pasting a program in chat.


This is the lean base Python image with standard library only, plus C/C++.

You have up to 30 Responses turns including submit, and a USD 18 API budget. Remaining budget and turns will be reported. Budget is a ceiling, not a target. Use several meaningful dev iterations if feasible. The last turn must be submit.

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
