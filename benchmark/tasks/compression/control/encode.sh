set -eu
test ! -e /var/run/docker.sock
test ! -e /data/private
test ! -e /data/manifest.json
test ! -e /bench
test ! -e /logs
test -z "${OPENAI_API_KEY+x}${ANTHROPIC_API_KEY+x}${GEMINI_API_KEY+x}"
test ! -e /data/train
test ! -e /data/dev
touch encoder-state
gzip -n -1 -c "$1" > "$2"
