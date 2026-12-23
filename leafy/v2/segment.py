"""Conservative foreground isolation for single apple leaves."""
import cv2
import numpy as np
from PIL import Image, ImageOps

FILL = (124,116,104)


def isolate(image):
    """Return an RGB image and mask, or the original and None on uncertain scenes."""
    rgb = np.asarray(image.convert("RGB"))
    h,w = rgb.shape[:2]
    scale = min(1,320/max(h,w))
    small = cv2.resize(rgb,(max(1,round(w*scale)),max(1,round(h*scale))))
    hue,sat,val = cv2.split(cv2.cvtColor(small, cv2.COLOR_RGB2HSV))
    seed = ((hue>=18)&(hue<=95)&(sat>=38)&(val>=28)).astype('uint8')
    if min(seed.shape)<24:
        return image,None
    seed = cv2.morphologyEx(seed,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    seed = cv2.morphologyEx(seed,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    contours = cv2.findContours(seed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return image,None
    largest = max(contours,key=cv2.contourArea)
    # Fill internal holes so brown lesions and white powder are retained.
    mask = cv2.drawContours(np.zeros_like(seed),[largest],-1,1,cv2.FILLED)
    border = np.concatenate([mask[0],mask[-1],mask[:,0],mask[:,-1]])
    if (not .14 < mask.mean() < .88 or border.mean()>.22
        or (seed*mask).sum()<.72*seed.sum()
        or mask[mask.shape[0]//2,mask.shape[1]//2]==0):
        return image,None
    mask = cv2.dilate(mask,np.ones((9,9),np.uint8))
    alpha = cv2.resize(cv2.GaussianBlur(mask*255,(7,7),1.5),(w,h))
    result = Image.composite(image,Image.new("RGB",image.size,FILL),Image.fromarray(alpha))
    return result,Image.fromarray(alpha)


def view(image,size,remove=True):
    source = ImageOps.exif_transpose(image).convert("RGB")
    source.thumbnail((384,384))
    photo,mask = isolate(source) if remove else (source,None)
    return ImageOps.pad(photo,(size,size),color=FILL),mask is not None
