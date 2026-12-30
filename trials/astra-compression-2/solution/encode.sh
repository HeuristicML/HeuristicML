set -eu
bash build.sh
./pack c "$1" "$2"
