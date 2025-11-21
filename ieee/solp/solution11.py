# pip install torch numpy pillow tifffile opencv-python
import torch
import torch.nn as nn
import numpy as np
import os
import re
import tifffile
import cv2

class SimpleUNet(nn.Module):
    def __init__(self, in_channels=7, out_channels=1, base=64):
        super().__init__()
        def conv_block(ic, oc):
            return nn.Sequential(
                nn.Conv2d(ic, oc, 3, padding=1),
                nn.BatchNorm2d(oc),
                nn.ReLU(inplace=True),
                nn.Conv2d(oc, oc, 3, padding=1),
                nn.BatchNorm2d(oc),
                nn.ReLU(inplace=True),
            )
        self.enc1 = conv_block(in_channels, base)
        self.enc2 = conv_block(base, base*2)
        self.enc3 = conv_block(base*2, base*4)
        self.pool = nn.MaxPool2d(2,2)
        self.bottleneck = conv_block(base*4, base*8)
        self.up3 = nn.ConvTranspose2d(base*8, base*4, 2, 2)
        self.dec3 = conv_block(base*8, base*4)
        self.up2 = nn.ConvTranspose2d(base*4, base*2, 2, 2)
        self.dec2 = conv_block(base*4, base*2)
        self.up1 = nn.ConvTranspose2d(base*2, base, 2, 2)
        self.dec1 = conv_block(base*2, base)
        self.final = nn.Conv2d(base, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.up3(b)
        d3 = torch.cat([d3,e3],1)
        d3 = self.dec3(d3)
        d2 = self.up2(d3)
        d2 = torch.cat([d2,e2],1)
        d2 = self.dec2(d2)
        d1 = self.up1(d2)
        d1 = torch.cat([d1,e1],1)
        d1 = self.dec1(d1)
        return self.final(d1)

def percentile_normalize(band, low=2, high=98):
    band = band.astype(np.float32)
    p2, p98 = np.percentile(band, (low, high))
    if p98 > p2:
        band = np.clip((band - p2) / (p98 - p2), 0, 1)
    else:
        mn, mx = band.min(), band.max()
        band = (band - mn)/(mx-mn+1e-8) if mx>mn else band*0
    return band.astype(np.float32)

def add_indices_stack(b2, b3, b4, swir, tir):
    eps = 1e-6
    ndwi = (b3 - swir) / (b3 + swir + eps)
    sx = cv2.Sobel(swir, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(swir, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.sqrt(sx*sx + sy*sy)
    edge = (edge - edge.min())/(edge.max()-edge.min()+1e-8)
    return [ndwi.astype(np.float32), edge.astype(np.float32)]

def get_tile_id(filename):
    m = re.search(r"img(\d+)\.tif", filename, re.IGNORECASE)
    if m: return m.group(1)
    m = re.search(r"(\d{2}_\d{2})\.tif$", filename)
    return m.group(1) if m else filename

def load_7ch(imagepath, fname, H=None, W=None):
    bands = []
    for bn in ["Band1","Band2","Band3","Band4","Band5"]:
        if bn not in imagepath:
            if H and W: bands.append(np.zeros((H,W), np.float32))
            continue
        p = os.path.join(imagepath[bn], fname)
        if not os.path.exists(p):
            if H and W: bands.append(np.zeros((H,W), np.float32))
            continue
        im = tifffile.imread(p)
        if im.ndim==3: im = im[...,0]
        if H is None or W is None:
            H,W = im.shape
        im = percentile_normalize(im)
        bands.append(im)
    while len(bands)<5 and H and W:
        bands.append(np.zeros((H,W), np.float32))
    b2,b3,b4,swir,tir = bands[:5]
    extra = add_indices_stack(b2,b3,b4,swir,tir)
    arr = np.stack([b2,b3,b4,swir,tir]+extra, axis=0).astype(np.float32)
    return arr

def tta_predict(model, x):
    preds = []
    logits = model(x)
    preds.append(torch.sigmoid(logits))
    xf = torch.flip(x, dims=[-1])
    pf = torch.sigmoid(model(xf))
    pf = torch.flip(pf, dims=[-1])
    preds.append(pf)
    xg = torch.flip(x, dims=[-2])
    pg = torch.sigmoid(model(xg))
    pg = torch.flip(pg, dims=[-2])
    preds.append(pg)
    xh = torch.flip(x, dims=[-2,-1])
    ph = torch.sigmoid(model(xh))
    ph = torch.flip(ph, dims=[-2,-1])
    preds.append(ph)
    return torch.stack(preds,0).mean(0)

def post_morph(mask):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    return m

def maskgeration(imagepath, model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_thr = 0.5
    model = SimpleUNet(in_channels=7, out_channels=1, base=64)
    try:
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            model.load_state_dict(ckpt['state_dict'])
            if 'best_thr' in ckpt: best_thr = float(ckpt['best_thr'])
        else:
            model.load_state_dict(ckpt)
        print(f'Model loaded. Thr={best_thr:.2f}')
    except Exception as e:
        print('Error loading model:', e)
        return {}
    model.to(device)
    model.eval()

    ref = 'Band1' if 'Band1' in imagepath else sorted(imagepath.keys())[0]
    ref_files = sorted([f for f in os.listdir(imagepath[ref]) if f.lower().endswith('.tif')])
    masks = {}
    for fname in ref_files:
        tile_id = get_tile_id(fname)
        arr = load_7ch(imagepath, fname)
        H, W = arr.shape[1], arr.shape[2]
        if np.sum(arr) == 0:
            masks[tile_id] = np.zeros((H,W), dtype=np.uint8)
            continue
        x = torch.from_numpy(arr).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = tta_predict(model, x)
        probs = probs.squeeze().cpu().numpy()
        mask = (probs > best_thr).astype(np.uint8)*255
        try:
            mask = post_morph(mask)
        except:
            pass
        masks[tile_id] = mask
    return masks