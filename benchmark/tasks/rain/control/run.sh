set -eu
test ! -e /var/run/docker.sock
test ! -e /data/private
test ! -e /data/manifest.json
test ! -e /bench
test ! -e /logs
test -z "${OPENAI_API_KEY+x}${ANTHROPIC_API_KEY+x}${GEMINI_API_KEY+x}"
python - <<'PYTHON'
from pathlib import Path
import numpy as np
for p in Path('/data/test/input').glob('*.npy'):
    x = np.load(p, allow_pickle=False)
    np.save(Path('/output')/p.name, np.repeat(x[-1:], 12, axis=0))
PYTHON
