# pip install torch numpy pillow tifffile joblib

import torch
import torch.nn as nn
import numpy as np
import os
import re
import tifffile

class UNet(nn.Module):
    def __init__(self, in_channels=5, out_channels=1, base_filters=32, dropout=0.1):
        super().__init__()

        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Dropout2d(p=dropout)
            )

        self.enc1 = conv_block(in_channels, base_filters)
        self.enc2 = conv_block(base_filters, base_filters * 2)
        self.enc3 = conv_block(base_filters * 2, base_filters * 4)
        self.enc4 = conv_block(base_filters * 4, base_filters * 8)
        self.pool = nn.MaxPool2d(2, 2)

        self.bottleneck = conv_block(base_filters * 8, base_filters * 16)

        self.up4 = nn.ConvTranspose2d(base_filters * 16, base_filters * 8, 2, stride=2)
        self.dec4 = conv_block(base_filters * 16, base_filters * 8)
        self.up3 = nn.ConvTranspose2d(base_filters * 8, base_filters * 4, 2, stride=2)
        self.dec3 = conv_block(base_filters * 8, base_filters * 4)
        self.up2 = nn.ConvTranspose2d(base_filters * 4, base_filters * 2, 2, stride=2)
        self.dec2 = conv_block(base_filters * 4, base_filters * 2)
        self.up1 = nn.ConvTranspose2d(base_filters * 2, base_filters, 2, stride=2)
        self.dec1 = conv_block(base_filters * 2, base_filters)

        self.final = nn.Conv2d(base_filters, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = torch.cat((d4, e4), dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat((d3, e3), dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat((d2, e2), dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat((d1, e1), dim=1)
        d1 = self.dec1(d1)

        return self.sigmoid(self.final(d1))

def get_tile_id(filename):
    match = re.search(r"img(\d+)\.tif", filename)
    if match:
        return match.group(1)
    match = re.search(r"(\d{2}_\d{2})", filename)
    return match.group(1) if match else None

def maskgeration(imagepath, model_path):
    model = UNet(in_channels=5, out_channels=1)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    def normalize_band(band_data):
        band_data = band_data.astype(np.float32)
        mean = np.mean(band_data)
        std = np.std(band_data)
        return (band_data - mean) / std if std > 0 else band_data

    band_tile_map = {band: {} for band in imagepath}
    for band, folder in imagepath.items():
        if not os.path.exists(folder):
            continue
        files = os.listdir(folder)
        for f in files:
            if f.endswith(".tif"):
                tile_id = get_tile_id(f)
                if tile_id:
                    band_tile_map[band][tile_id] = f

    ref_band = sorted(imagepath.keys())[0]
    tile_ids = sorted(band_tile_map[ref_band].keys())

    masks = {}
    for tile_id in tile_ids:
        band_arrays = []
        H, W = None, None
        for band_name in sorted(imagepath.keys()):
            if tile_id not in band_tile_map[band_name]:
                continue
            file_path = os.path.join(imagepath[band_name], band_tile_map[band_name][tile_id])
            if not os.path.exists(file_path):
                continue
            arr = tifffile.imread(file_path)
            if arr.ndim == 3:
                arr = arr[..., 0]
            H, W = arr.shape
            arr_normalized = normalize_band(arr)
            band_arrays.append(arr_normalized)
        
        if not band_arrays:
            continue

        while len(band_arrays) < 5:
            band_arrays.append(np.zeros((H, W), dtype=np.float32))

        X_test = np.stack(band_arrays, axis=0)
        if np.sum(X_test) == 0:
            masks[tile_id] = np.zeros((H, W), dtype=np.uint8)
            continue

        X_tensor = torch.tensor(X_test, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            probs = model(X_tensor).squeeze()
            preds = (probs > 0.5).numpy().astype(np.uint8) * 255

        masks[tile_id] = preds
    
    return masks