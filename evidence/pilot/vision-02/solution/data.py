import json, os
import numpy as np

def load():
    test=os.path.realpath(os.environ.get('TEST_DIR','/data/test'))
    # Fit on both public splits for blind evaluation, only train for rehearsal.
    train=['/data/train']
    if test!=os.path.realpath('/data/dev/input'):
        train.append('/data/dev')
    images=[]; raw=[]; labels=[]
    for folder in train+[None]:
        data=folder+'/input' if folder else test
        captions=json.load(open(data+'/captions.json'))
        n=len(captions)//5
        if folder:
            labels.append(np.array(json.load(open(folder+'/owners.json')),np.int32)+len(images))
        images.extend([f'{data}/images/{i:04d}.png' for i in range(n)])
        raw+=captions
    return images,raw,np.concatenate(labels)
