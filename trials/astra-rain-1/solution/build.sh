set -e
flags='-std=c++17 -O3 -march=native -ffast-math -mprefer-vector-width=512 -fno-strict-aliasing -Wall -fPIC -shared'
g++ $flags pipeline.cpp -o pipeline.so
g++ $flags forest.cpp -o forest.so
g++ $flags projection.cpp -o projection.so
