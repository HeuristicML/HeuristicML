from prop import *
def gen(tr,ts,t=None,n=180,cn=941,save=False):
    if t is None:t=edge.trainforest(tr,12,160000)
    if save:os.makedirs('emap',exist_ok=True)
    ps=pmap(lambda m:propose(t,m,cn,save),tr+ts,500)
    say('all',np.mean(list(map(len,ps))))
    out=rank(tr,ts,ps,n)
    return out
