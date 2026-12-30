#!/usr/bin/env python3
import sys, re, struct, subprocess
from collections import defaultdict
from pathlib import Path

PAT = re.compile(rb'[A-Za-z0-9]+')
ESC = 0x80
TITLE = 0x81
UPPER = 0x82
BASE = 0x83
C1 = 125
C2 = 224
C3 = 31 * 256  # 7936
C4 = 128 * 256 # 32768
TOTAL_CAP = C1 + C2 + C3 + C4
MAGIC = b'DWT1'
# Tuned on dev bytes for raw/text; reused for header and transformed stream.
LZMA_OPTS = 'dict=64MiB,lc=4,lp=0,pb=0,mode=normal,nice=273,mf=bt4,depth=1000'


def xz_compress_raw(data: bytes) -> bytes:
    cmd = ['xz', '--threads=1', '--format=raw', f'--lzma1={LZMA_OPTS}', '-c']
    return subprocess.run(cmd, input=data, stdout=subprocess.PIPE, check=True).stdout


def xz_decompress_raw(data: bytes) -> bytes:
    cmd = ['xz', '--threads=1', '--format=raw', '-d', f'--lzma1={LZMA_OPTS}', '-c']
    return subprocess.run(cmd, input=data, stdout=subprocess.PIPE, check=True).stdout


def put_varint(arr: bytearray, x: int) -> None:
    while True:
        b = x & 0x7F
        x >>= 7
        if x:
            arr.append(b | 0x80)
        else:
            arr.append(b)
            return


def get_varint(data: bytes, pos: int):
    shift = 0
    x = 0
    while True:
        b = data[pos]
        pos += 1
        x |= (b & 0x7F) << shift
        if not (b & 0x80):
            return x, pos
        shift += 7


def case_class(w: bytes) -> int:
    # Matches bytes.islower/isupper/title-ish semantics used in development.
    if w.islower():
        return 0
    if w[:1].isupper() and w[1:].islower():
        return 1
    if w.isupper():
        return 2
    return 3


def build_counts(data: bytes):
    counts = defaultdict(lambda: [0, 0, 0])  # lower/title/upper only
    for m in PAT.finditer(data):
        w = m.group()
        cls = case_class(w)
        if cls < 3:
            counts[w.lower()][cls] += 1
    return counts


def select_words(counts):
    items = []
    for lw, c in counts.items():
        L = len(lw)
        lo, ti, up = c
        g1 = lo * (L - 1) + ti * (L - 2) + up * (L - 2)
        g2 = lo * (L - 2) + ti * (L - 3) + up * (L - 3)
        g3 = lo * (L - 3) + ti * (L - 4) + up * (L - 4)
        g4 = lo * (L - 4) + ti * (L - 5) + up * (L - 5)
        total = lo + ti + up
        items.append((lw, g1, g2, g3, g4, total))

    # Greedy by code-length tier. Rank order inside tiers matters for body compression,
    # so we keep gain order as developed.
    rem = items
    rem.sort(key=lambda x: (x[1], x[5]), reverse=True)
    cls1 = [x[0] for x in rem[:C1] if x[1] > 0]
    sel = set(cls1)

    rem2 = [x for x in rem if x[0] not in sel]
    rem2.sort(key=lambda x: (x[2], x[5]), reverse=True)
    cls2 = [x[0] for x in rem2[:C2] if x[2] > 0]
    sel.update(cls2)

    rem3 = [x for x in rem2 if x[0] not in sel]
    rem3.sort(key=lambda x: (x[3], x[5]), reverse=True)
    cls3 = [x[0] for x in rem3[:C3] if x[3] > 0]
    sel.update(cls3)

    rem4 = [x for x in rem3 if x[0] not in sel]
    rem4.sort(key=lambda x: (x[4], x[5]), reverse=True)
    cls4 = [x[0] for x in rem4[:C4] if x[4] > 0]

    return cls1 + cls2 + cls3 + cls4, (len(cls1), len(cls2), len(cls3), len(cls4))


def emit_code(out: bytearray, idx: int, n1: int, n2: int, n3: int):
    if idx < n1:
        out.append(BASE + idx)
        return
    idx -= n1
    if idx < n2:
        out.extend((ESC, idx))
        return
    idx -= n2
    if idx < n3:
        out.extend((ESC, 0xE0 + (idx >> 8), idx & 0xFF))
        return
    idx -= n3
    out.extend((ESC, 0xFF, idx >> 8, idx & 0xFF))


def transform(data: bytes, words, sizes):
    n1, n2, n3, n4 = sizes
    d = {w: i for i, w in enumerate(words)}
    out = bytearray()
    pos = 0

    def emit_lit(x: int):
        if x < 0x80:
            out.append(x)
        else:
            out.extend((ESC, 0xFF, x))

    for m in PAT.finditer(data):
        s, e = m.span()
        for x in data[pos:s]:
            emit_lit(x)
        w = m.group()
        idx = d.get(w.lower())
        if idx is not None:
            cls = case_class(w)
            if cls == 0:
                emit_code(out, idx, n1, n2, n3)
            elif cls == 1:
                out.append(TITLE)
                emit_code(out, idx, n1, n2, n3)
            elif cls == 2:
                out.append(UPPER)
                emit_code(out, idx, n1, n2, n3)
            else:
                for x in w:
                    emit_lit(x)
        else:
            for x in w:
                emit_lit(x)
        pos = e
    for x in data[pos:]:
        emit_lit(x)
    return bytes(out)


def uppercase_first(word: bytes) -> bytes:
    if not word:
        return word
    b0 = word[0]
    if 97 <= b0 <= 122:
        return bytes((b0 - 32,)) + word[1:]
    return word


def uppercase_all(word: bytes) -> bytes:
    ba = bytearray(word)
    for i, b in enumerate(ba):
        if 97 <= b <= 122:
            ba[i] = b - 32
    return bytes(ba)


def read_code(data: bytes, pos: int, words, sizes):
    n1, n2, n3, n4 = sizes
    b = data[pos]
    pos += 1
    if b >= BASE:
        idx = b - BASE
        if idx >= n1:
            raise ValueError('bad direct code')
        return words[idx], pos
    if b != ESC:
        raise ValueError('expected code')
    t = data[pos]
    pos += 1
    if t < 0xE0:
        idx = n1 + t
        if idx >= n1 + n2:
            raise ValueError('bad 2-byte code')
        return words[idx], pos
    if t < 0xFF:
        s = data[pos]
        pos += 1
        idx = n1 + n2 + ((t - 0xE0) << 8) + s
        if idx >= n1 + n2 + n3:
            raise ValueError('bad 3-byte code')
        return words[idx], pos
    u = data[pos]
    pos += 1
    if u >= 0x80:
        return bytes((u,)), pos  # raw high literal
    s = data[pos]
    pos += 1
    idx = n1 + n2 + n3 + (u << 8) + s
    if idx >= n1 + n2 + n3 + n4:
        raise ValueError('bad 4-byte code')
    return words[idx], pos


def inverse_transform(data: bytes, words, sizes):
    out = bytearray()
    pos = 0
    n = len(data)
    while pos < n:
        b = data[pos]
        pos += 1
        if b < 0x80:
            out.append(b)
        elif b == TITLE:
            w, pos = read_code(data, pos, words, sizes)
            out.extend(uppercase_first(w))
        elif b == UPPER:
            w, pos = read_code(data, pos, words, sizes)
            out.extend(uppercase_all(w))
        elif b >= BASE:
            idx = b - BASE
            if idx >= sizes[0]:
                raise ValueError('bad direct word')
            out.extend(words[idx])
        elif b == ESC:
            t = data[pos]
            pos += 1
            if t < 0xE0:
                idx = sizes[0] + t
                if idx >= sizes[0] + sizes[1]:
                    raise ValueError('bad 2-byte word')
                out.extend(words[idx])
            elif t < 0xFF:
                s = data[pos]
                pos += 1
                idx = sizes[0] + sizes[1] + ((t - 0xE0) << 8) + s
                if idx >= sizes[0] + sizes[1] + sizes[2]:
                    raise ValueError('bad 3-byte word')
                out.extend(words[idx])
            else:
                u = data[pos]
                pos += 1
                if u >= 0x80:
                    out.append(u)
                else:
                    s = data[pos]
                    pos += 1
                    idx = sizes[0] + sizes[1] + sizes[2] + (u << 8) + s
                    if idx >= sum(sizes):
                        raise ValueError('bad 4-byte word')
                    out.extend(words[idx])
        else:
            raise ValueError('bad byte')
    return bytes(out)


def encode(inp: str, outp: str):
    data = Path(inp).read_bytes()
    counts = build_counts(data)
    words, sizes = select_words(counts)
    transformed = transform(data, words, sizes)

    hdr = bytearray()
    for x in sizes:
        put_varint(hdr, x)
    for w in words:
        put_varint(hdr, len(w))
        hdr.extend(w)

    c_hdr = xz_compress_raw(bytes(hdr))
    c_body = xz_compress_raw(transformed)

    out = bytearray()
    out.extend(MAGIC)
    out.extend(struct.pack('<Q', len(c_hdr)))
    out.extend(c_hdr)
    out.extend(c_body)
    Path(outp).write_bytes(out)


def decode(inp: str, outp: str):
    arc = Path(inp).read_bytes()
    if arc[:4] != MAGIC:
        raise ValueError('bad magic')
    hdr_len = struct.unpack('<Q', arc[4:12])[0]
    c_hdr = arc[12:12 + hdr_len]
    c_body = arc[12 + hdr_len:]

    hdr = xz_decompress_raw(c_hdr)
    pos = 0
    sizes = []
    for _ in range(4):
        x, pos = get_varint(hdr, pos)
        sizes.append(x)
    total = sum(sizes)
    words = []
    for _ in range(total):
        L, pos = get_varint(hdr, pos)
        words.append(hdr[pos:pos + L])
        pos += L

    transformed = xz_decompress_raw(c_body)
    data = inverse_transform(transformed, words, tuple(sizes))
    Path(outp).write_bytes(data)


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ('encode', 'decode'):
        print('usage: codec.py encode|decode input output', file=sys.stderr)
        sys.exit(2)
    if sys.argv[1] == 'encode':
        encode(sys.argv[2], sys.argv[3])
    else:
        decode(sys.argv[2], sys.argv[3])

if __name__ == '__main__':
    main()
