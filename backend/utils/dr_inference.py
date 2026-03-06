# backend/utils/dr_inference.py
import os
from collections import OrderedDict

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2

# ============================================================
# UNet Architecture (UPDATED to match your checkpoint keys)
# ============================================================

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1):
        super().__init__()

        # Encoder
        self.dconv_down1 = DoubleConv(in_ch, 64)
        self.dconv_down2 = DoubleConv(64, 128)
        self.dconv_down3 = DoubleConv(128, 256)
        self.dconv_down4 = DoubleConv(256, 512)

        self.maxpool = nn.MaxPool2d(2)

        # Decoder — MATCHING your checkpoint shapes (768 → 256 etc.)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.dconv_up3 = DoubleConv(512 + 256, 256)  # 768 → 256
        self.dconv_up2 = DoubleConv(256 + 128, 128)  # 384 → 128
        self.dconv_up1 = DoubleConv(128 + 64, 64)    # 192 → 64

        self.conv_last = nn.Conv2d(64, out_ch, 1)

    def forward(self, x):
        # Down path
        conv1 = self.dconv_down1(x)
        x = self.maxpool(conv1)

        conv2 = self.dconv_down2(x)
        x = self.maxpool(conv2)

        conv3 = self.dconv_down3(x)
        x = self.maxpool(conv3)

        conv4 = self.dconv_down4(x)

        # Up path
        x = self.upsample(conv4)
        x = torch.cat([x, conv3], dim=1)
        x = self.dconv_up3(x)

        x = self.upsample(x)
        x = torch.cat([x, conv2], dim=1)
        x = self.dconv_up2(x)

        x = self.upsample(x)
        x = torch.cat([x, conv1], dim=1)
        x = self.dconv_up1(x)

        return torch.sigmoid(self.conv_last(x))

# ============================================================
# Model Loading
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "unet_dr_best_collab.pt")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model(model, path):
    """Load the .pt checkpoint and fix mismatched keys."""
    checkpoint = torch.load(path, map_location=DEVICE)

    if isinstance(checkpoint, dict):
        state = checkpoint.get("state_dict", checkpoint)
    else:
        raise ValueError("Invalid checkpoint format.")

    # REMOVE unwanted prefixes
    fixed = {k.replace("module.", "").replace("model.", ""): v for k, v in state.items()}

    # Load checkpoint
    model.load_state_dict(fixed, strict=False)
    return model


# Initialize & Load Model
unet_model = UNet(in_ch=3, out_ch=1)

try:
    unet_model = _load_model(unet_model, MODEL_PATH)
    unet_model.to(DEVICE).eval()
    print("🔥 DR-UNet Loaded Successfully")
except Exception as e:
    raise RuntimeError(f"❌ Failed to load DR U-Net model: {e}")

# ============================================================
# Inference with Bounding Box Counting
# ============================================================

def run_dr_unet(image_path, save_folder, out_name_prefix="dr_result"):
    """Runs UNet for DR lesion detection + draws bounding boxes."""

    os.makedirs(save_folder, exist_ok=True)

    img = Image.open(image_path).convert("RGB")
    orig_w, orig_h = img.size

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])

    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = unet_model(tensor).squeeze().cpu().numpy()

    mask = (pred > 0.5).astype(np.uint8) * 255
    mask_resized = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    orig_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    overlay = orig_bgr.copy()
    bbox_count = 0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)

        if w > 15 and h > 15 and area > 40:  # filter noise
            bbox_count += 1
            cv2.rectangle(overlay, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(overlay, "Lesion", (x, y-3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    blended = cv2.addWeighted(orig_bgr, 0.8, overlay, 0.4, 0)

    out_filename = f"{out_name_prefix}_bbox.png"
    save_path = os.path.join(save_folder, out_filename)
    cv2.imwrite(save_path, blended)

    return out_filename, bbox_count
