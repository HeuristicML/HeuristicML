set -e
blas=$(echo /usr/local/lib/python*/site-packages/scipy.libs/libopenblas*.so)
g++ -std=c++20 -O3 -fno-strict-aliasing -ffast-math -fno-math-errno -march=native -mprefer-vector-width=512 -fopenmp -fPIC -shared $1.cpp -o lib$1.so $blas -Wl,-rpath,$(dirname "$blas")
