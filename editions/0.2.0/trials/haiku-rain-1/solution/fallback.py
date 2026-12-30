import numpy as np, os, sys
test_dir = sys.argv[1]; out_dir = sys.argv[2]
in_dir = os.path.join(test_dir, 'input')
os.makedirs(out_dir, exist_ok=True)
for f in sorted(os.listdir(in_dir)):
    if not f.endswith('.npy'):
        continue
    x = np.load(os.path.join(in_dir, f))
    out = np.repeat(x[-1:], 12, axis=0).astype(np.uint8)
    np.save(os.path.join(out_dir, f), out)
print('fallback written', flush=True)
