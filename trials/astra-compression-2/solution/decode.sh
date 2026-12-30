set -eu
bash build.sh
./pack d "$1" "$2"
