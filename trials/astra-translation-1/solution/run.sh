#!/bin/bash
set -eu
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_STACKSIZE=32M
make -C engine -j4 translate
exec ./engine/translate
