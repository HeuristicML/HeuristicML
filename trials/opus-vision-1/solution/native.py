"""Compile and load the small C++ helpers."""
import os, ctypes, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
def build(src, flags=()):
    err = None; name = '_' + src.split('.')[0] + '.so'
    for d in [HERE, '/output', os.getcwd(), '/dev/shm', '/tmp', os.path.expanduser('~')]:
        if not os.path.isdir(d) or not os.access(d, os.W_OK): continue
        so = os.path.join(d, name)
        try:
            if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(os.path.join(HERE, src)):
                subprocess.check_call(['g++', '-Ofast', '-march=native', '-mprefer-vector-width=512', '-shared', '-fPIC', '-pthread', '-o', so + '.tmp', os.path.join(HERE, src)]); os.replace(so + '.tmp', so)
            return ctypes.CDLL(so)
        except (OSError, subprocess.CalledProcessError) as e: err = e
    raise RuntimeError('cannot build %s: %r' % (src, err))
