from common import *
ss=ct.CDLL('./ss.so')
def ssboxes(im,size=344,m=1):
 H,W=im.shape[:2];w,h=(np.array([W,H])*(size/max(H,W))+.5).astype(int)
 r=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)
 rgb=cv2.GaussianBlur(r,(5,5),.76)
 lab=cv2.cvtColor(rgb,cv2.COLOR_BGR2Lab);hsv=cv2.cvtColor(rgb,cv2.COLOR_BGR2HSV)
 p=np.empty((6000,9),np.float32)
 n=call(ss.ss,int(w),int(h),rgb,hsv,lab,p,len(p),m)
 p=p[:n].copy();p[:,:4]*=[W/w,H/h,W/w,H/h]
 return p
