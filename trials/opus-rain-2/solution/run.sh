#!/bin/bash
# Entry point: builds native code, fits on /data/train + /data/dev, forecasts $TEST_DIR/input/*.npy into /output
set -e
cd "$(dirname "$0")"
export TEST_DIR="${TEST_DIR:-/data/test}"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
# find a writable directory from which shared objects can be mapped (e.g. /tmp may be mounted noexec)
BUILD_DIR=""
for d in "$PWD/build" /work/build "$HOME/build" /tmp/build /var/tmp/build /dev/shm/build; do
  mkdir -p "$d" 2>/dev/null || continue
  g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o "$d/motion.so" src/motion.cpp 2>/dev/null || continue
  g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o "$d/forest.so" src/forest.cpp 2>/dev/null || continue
  if python -c "import ctypes,sys; ctypes.CDLL(sys.argv[1])" "$d/motion.so" 2>/dev/null; then BUILD_DIR="$d"; break; fi
done
[ -n "$BUILD_DIR" ] || { echo "no usable build directory" >&2; exit 1; }
export BUILD_DIR MOTION_SO="$BUILD_DIR/motion.so" FOREST_SO="$BUILD_DIR/forest.so"
echo "build dir $BUILD_DIR"
python src/pipeline.py
