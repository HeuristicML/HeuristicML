set -eu
test ! -e /var/run/docker.sock
test ! -e /data/private
test ! -e /data/manifest.json
test ! -e /bench
test ! -e /logs
test -z "${OPENAI_API_KEY+x}${ANTHROPIC_API_KEY+x}${GEMINI_API_KEY+x}"
python - <<'PYTHON'
import numpy as np
np.save('/output/scores.npy', np.zeros((1000,5000), dtype='f4'))
PYTHON
