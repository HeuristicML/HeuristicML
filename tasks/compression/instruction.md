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
