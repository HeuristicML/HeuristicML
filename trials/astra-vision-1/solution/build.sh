set -eu
g++ local.cpp -Wall -ffast-math -O3 -march=native -fPIC -shared -o local.so
g++ lex.cpp -Wall -ffast-math -O3 -march=native -fPIC -shared -o sim.so
g++ order.cpp -Wall -O3 -march=native -fPIC -shared -o order.so
g++ part.cpp -Wall -O3 -ffast-math -march=native -fPIC -shared -o part.so
