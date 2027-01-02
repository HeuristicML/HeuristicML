set -eu
test ! -e /var/run/docker.sock
test ! -e /data/private
test ! -e /data/manifest.json
test ! -e /bench
test ! -e /logs
test -z "${OPENAI_API_KEY+x}${ANTHROPIC_API_KEY+x}${GEMINI_API_KEY+x}"
python - <<'PYTHON'
from pathlib import Path
import numpy as np, soundfile as sf
for p in Path('/data/test/input').glob('*.wav'):
    x, _ = sf.read(p)
    np.stack([x,x]).astype('<f4').tofile(Path('/output')/(p.stem+'.f32'))
PYTHON
