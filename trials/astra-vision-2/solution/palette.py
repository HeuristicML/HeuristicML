from fisher import *
lib.palettes.argtypes=[ptr,ptr,ptr,c_int,c_int,c_int,ptr,ptr]
lib.palettes.restype=None

def compute(path):
    im=image(path);h,w=im.shape[:2]
    t=14;H=round(20*math.sqrt(h/w))*t;W=round(20*math.sqrt(w/h))*t
    a=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
    b=cv2.cvtColor(a,cv2.COLOR_BGR2LAB);c=cv2.cvtColor(a,cv2.COLOR_BGR2HSV)
    d=cv2.boxFilter(b,cv2.CV_32F,(57,57))
    hist=np.zeros((7*9*9+20*5*4,12),'f');context=np.zeros((7*9*9,10),'f')
    lib.palettes(b.ctypes.data,c.ctypes.data,d.ctypes.data,W,H,t,hist.ctypes.data,context.ctypes.data)
    return hist,context

def run_palette(files=None):
    if files is None:files=image_files()
    log('palette')
    with ThreadPoolExecutor(4) as p:
        h,c=[np.stack(a) for a in zip(*p.map(compute,files))]
    log('palette kernels')
    kern=gram(np.sqrt(c.reshape(len(files),-1)))
    save('palC',kern)
    for a,name in [(h[:,:7*9*9],'L'),(h[:,7*9*9:],'H')]:
        a=a**np.array([.43,.43,.6,.6,.65,.65,.42,.42,.42,.42,.32,.32],'f')
        a=unit(a,axis=1)
        save('pal'+name,gram(a.reshape(len(files),-1)))
    log('palette done')
