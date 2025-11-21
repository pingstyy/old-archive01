import os
import re
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from tifffile import imwrite

class GlacierUNet(nn.Module):
    def __init__(self):
        super(GlacierUNet, self).__init__()

        # VGG16 Encoder
        self.encoder = nn.ModuleDict({
            'features': nn.Sequential(
                nn.Conv2d(5, 64, kernel_size=3, padding=1),  # Modified for 5 channels
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Conv2d(256, 512, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            ),
            'avgpool': nn.AdaptiveAvgPool2d((7, 7))  # Unused in U-Net forward
        })

        # Center
        self.decoder = nn.ModuleDict({
            'center': nn.Sequential(
                nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True)
            ),
            'blocks': nn.ModuleList([
                # Decoder blocks
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                    nn.Conv2d(1024, 256, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True)
                ),
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                    nn.Conv2d(768, 128, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True)
                ),
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                    nn.Conv2d(384, 64, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True)
                ),
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                    nn.Conv2d(192, 32, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True)
                ),
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                    nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(16),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(16),
                    nn.ReLU(inplace=True)
                )
            ])
        })

        self.segmentation_head = nn.Sequential(
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Encoder
        enc_features = []
        for i, layer in enumerate(self.encoder.features):
            x = layer(x)
            if isinstance(layer, nn.MaxPool2d):
                enc_features.append(x)

        # Center
        x = self.decoder.center(x)

        # Decoder
        for i, block in enumerate(self.decoder.blocks):
            x = block[0](x)  # Upsample
            if i < 4:
                x = torch.cat([x, enc_features[-(i+1)]], dim=1)
            x = block[1:](x)  # Convs + BN + ReLU

        # Segmentation head
        x = self.segmentation_head(x)
        return x


def get_tile_id(filename):
    match = re.search(r"img(\d+)\.tif", filename)
    if match:
        return match.group(1)
    match = re.search(r"(\d{2}_\d{2})", filename)
    return match.group(1) if match else None


def maskgeration(imagepath, out_dir):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = GlacierUNet().to(device)
    model.load_state_dict(torch.load("model.pth", map_location=device))
    model.eval()

    os.makedirs(out_dir, exist_ok=True)
    band_folders = sorted([b for b in os.listdir(imagepath) if b.startswith("Band")])
    band_paths = {band: os.path.join(imagepath, band) for band in band_folders}

    ref_band = band_folders[0]
    file_names = sorted([f for f in os.listdir(band_paths[ref_band]) if f.endswith(".tif")])

    def normalize_band(arr):
        arr = arr.astype(np.float32)
        mean, std = np.mean(arr), np.std(arr)
        return (arr - mean) / std if std > 0 else arr

    masks = {}
    for fname in file_names:
        tile_id = get_tile_id(fname)
        if not tile_id:
            continue

        band_arrays = []
        for band in band_folders:
            fpath = os.path.join(band_paths[band], fname)
            if not os.path.exists(fpath):
                break
            arr = np.array(Image.open(fpath))
            if arr.ndim == 3:
                arr = arr[..., 0]
            band_arrays.append(normalize_band(arr))
        if len(band_arrays) != len(band_folders):
            continue

        img = np.stack(band_arrays, axis=-1)  # (H, W, 5)
        tensor = torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(tensor)[0, 0].cpu().numpy()
        mask = (pred > 0.5).astype(np.uint8) * 255

        imwrite(os.path.join(out_dir, fname), mask)
        masks[tile_id] = mask

    return masks
