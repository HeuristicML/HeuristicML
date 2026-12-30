"""Two-speaker separation. All the test-side computation in separate()
operates on one mono waveform, with the forests and speaker metric fixed.
"""
from renderer import *
from scipy.signal import resample_poly


def analyze_view(x, pooling):
    data = reanalyze(model.preliminary(x, pooling))
    diff = calibrated(x, data, *outspec(data))
    # indicators for the reliability of assignment and pitch tracking
    sign, p = data[4], data[5]
    quality = np.stack([abs(sign), p[:, :, 1].max(-1), p[:, :, 1].min(-1)])
    return diff, quality


def fuse(x, first, other, p1, p2):
    """Blend views in the signal domain with slowly varying weights.

    Higher local difference power relative to mixture power, and more
    confident tracking, are useful cues to favor one analysis or the other.
    Mixing parameters, like the mask calibration, tuned on dev.
    """
    n = len(x)
    frames = np.arange(p1.shape[1])
    samples = np.minimum(n - 1, HOP * frames)

    def energy(v):
        return ndi.uniform_filter1d((v*v).astype('d'), size=400, mode='nearest')[samples]

    ex, ea, eb = energy(x), energy(first), energy(other)
    contrast = (eb-ea)/(ea+eb+ex+.20*ex.mean()+1.e-12)
    q = np.stack([np.interp(frames*9/8, np.arange(len(v)), v) for v in p2]) - p1
    dq = ndi.uniform_filter1d(q, 11, axis=-1)
    weight = .54 + .35*dq[0] + .42*dq[1] + .14*q[1] + .44*q[2] + 1.25*contrast
    a = np.interp(np.arange(n)/HOP, frames, weight.clip(.05, .95))
    return ((1.-a)*first + a*other).astype('f')


def separate(x):
    # Different analysis grids, changing both the sampling in time and
    # the mapping from physical pitches to frequency bins. The two views
    # also use different time/affinity/energy weighting in local pooling.
    first, p1 = analyze_view(x, (9, 2.65, .73))
    slower, p2 = analyze_view(resample_poly(x, 9, 8), (11, 3.8, .78))
    other = resample_poly(slower, 8, 9)[:len(x)]
    product = np.dot(first, other)
    if product < 0:
        other = -other
    d = fuse(x, first, other, p1, p2)
    # If solutions disagree, consult an intermediate grid too.
    if abs(product) < .97 * np.sqrt(np.dot(first, first) * np.dot(other, other)):
        slower, _ = analyze_view(resample_poly(x, 21, 20), (12, 1.85, .89))
        third = resample_poly(slower, 20, 21)[:len(x)]
        if np.dot(first+other, third) < 0:
            third = -third
        d = .70*d + .30*third
    return np.stack([x+d, x-d]) * .5


def infer(path):
    pred = separate(read(path))
    outpath = '/output/' + os.path.basename(path)[:-4] + '.f32'
    pred.astype('<f4').tofile(outpath)


def main():
    fitfront()
    fitgroup()
    fitfinal()
    paths = files(os.environ.get('TEST_DIR', '/data/test'))
    with Pool(4) as pool:
        for i, _ in enumerate(pool.imap_unordered(infer, paths)):
            if (i+1) % 250 == 0:
                log('processed', i+1, '/', len(paths))
    log('done')


if __name__ == '__main__':
    main()
