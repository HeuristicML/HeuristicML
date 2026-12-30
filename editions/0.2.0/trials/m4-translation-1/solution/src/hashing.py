import numpy as np
from numba import njit

@njit(inline='always')
def mix(h, w):
    h = (h ^ (w + np.uint64(0x9E3779B97F4A7C15))) * np.uint64(0xBF58476D1CE4E5B9)
    return h ^ (h >> np.uint64(31))

@njit(inline='always')
def hash_seq(arr, a, b):
    h = np.uint64(0)
    for k in range(a, b):
        h = mix(h, np.uint64(arr[k]))
    return h

@njit(inline='always')
def hash_seq_w(arr, a, b, w):
    h = np.uint64(0)
    for k in range(a, b):
        h = mix(h, np.uint64(arr[k]))
    return mix(h, np.uint64(w))

@njit(cache=True)
def hash_rows(rows, out):
    n, m = rows.shape
    for i in range(n):
        h = np.uint64(0)
        for k in range(m):
            h = mix(h, np.uint64(rows[i, k]))
        out[i] = h

@njit(cache=True)
def ht_build(keys, vals, n, cap):
    table_k = np.zeros(cap, np.int64)
    table_v = np.zeros(cap, np.float32)
    mask = np.uint64(cap - 1)
    for i in range(n):
        key = np.uint64(keys[i])
        j = key & mask
        while table_k[j] != 0:
            j = (j + np.uint64(1)) & mask
        table_k[j] = keys[i]
        table_v[j] = vals[i]
    return table_k, table_v

@njit(cache=True)
def ht_build3(keys, v1, v2, n, cap):
    table_k = np.zeros(cap, np.int64)
    table_v1 = np.zeros(cap, np.float32)
    table_v2 = np.zeros(cap, np.float32)
    mask = np.uint64(cap - 1)
    for i in range(n):
        key = np.uint64(keys[i])
        j = key & mask
        while table_k[j] != 0:
            j = (j + np.uint64(1)) & mask
        table_k[j] = keys[i]
        table_v1[j] = v1[i]
        table_v2[j] = v2[i]
    return table_k, table_v1, table_v2

@njit(cache=True)
def ht_build_i(keys, vals, n, cap):
    table_k = np.zeros(cap, np.int64)
    table_v = np.zeros(cap, np.int32)
    mask = np.uint64(cap - 1)
    for i in range(n):
        key = np.uint64(keys[i])
        j = key & mask
        while table_k[j] != 0:
            j = (j + np.uint64(1)) & mask
        table_k[j] = keys[i]
        table_v[j] = vals[i]
    return table_k, table_v

@njit(inline='always')
def ht_find(table_k, mask, key):
    j = np.uint64(key) & mask
    while True:
        k = table_k[j]
        if k == key:
            return np.int64(j)
        if k == 0:
            return np.int64(-1)
        j = (j + np.uint64(1)) & mask
