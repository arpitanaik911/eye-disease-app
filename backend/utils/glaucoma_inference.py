import os
import cv2
import torch
import numpy as np
from torchvision import transforms
import torch.nn as nn
from PIL import Image

# =====================================================
# Correct UNet Architecture (Matches your checkpoint)
# =====================================================

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, n_classes=3):
        super().__init__()

        # Encoder
        self.down1 = DoubleConv(3, 64)
        self.pool1 = nn.MaxPool2d(2)

        self.down2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.down3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(256, 512)

        # Decoder (matches checkpoint)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.conv3 = DoubleConv(256 + 256, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv2 = DoubleConv(128 + 128, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv1 = DoubleConv(64 + 64, 64)

        self.out = nn.Conv2d(64, n_classes, 1)

    def forward(self, x):
        # Down
        d1 = self.down1(x)
        p1 = self.pool1(d1)

        d2 = self.down2(p1)
        p2 = self.pool2(d2)

        d3 = self.down3(p2)
        p3 = self.pool3(d3)

        b = self.bottleneck(p3)

        # Up
        u3 = self.up3(b)
        u3 = torch.cat([u3, d3], dim=1)
        u3 = self.conv3(u3)

        u2 = self.up2(u3)
        u2 = torch.cat([u2, d2], dim=1)
        u2 = self.conv2(u2)

        u1 = self.up1(u2)
        u1 = torch.cat([u1, d1], dim=1)
        u1 = self.conv1(u1)

        return self.out(u1)


# =====================================================
# Load Glaucoma Model
# =====================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "unet_glaucoma_with_metrics.pt")

DEVICE = torch.device("cpu")
torch.backends.cudnn.enabled = False


glaucoma_model = UNet(n_classes=3).to(DEVICE)

# Load checkpoint safely
state_dict = torch.load(MODEL_PATH, map_location=DEVICE)

# Remove prefix if needed
cleaned = {k.replace("module.", ""): v for k, v in state_dict.items()}

glaucoma_model.load_state_dict(cleaned, strict=True)
glaucoma_model.eval()


# =====================================================
# CDR computation
# =====================================================
def calculate_cdr(mask):
    cup = (mask == 1).astype(np.uint8)
    disc = (mask == 2).astype(np.uint8)

    cup_area = np.sum(cup)
    disc_area = np.sum(disc)
    area_cdr = cup_area / disc_area if disc_area > 0 else 0

    # Vertical CDR height ratio
    y_cup = np.any(cup, axis=1)
    y_disc = np.any(disc, axis=1)
    h_cup = np.sum(y_cup)
    h_disc = np.sum(y_disc)
    vertical_cdr = h_cup / h_disc if h_disc > 0 else 0

    return area_cdr, vertical_cdr, max(area_cdr, vertical_cdr)


# =====================================================
# Inference Function
# =====================================================
def run_glaucoma_unet(image_path, save_folder, out_name_prefix="glaucoma_result"):

    os.makedirs(save_folder, exist_ok=True)

    img_bgr = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    H, W = img_rgb.shape[:2]

    # Resize
    INPUT_SIZE = (256, 256)
    resized = cv2.resize(img_rgb, INPUT_SIZE)

    inp = transforms.ToTensor()(resized).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = glaucoma_model(inp)
        mask = torch.argmax(pred.squeeze(0), dim=0).cpu().numpy()

    # Compute CDR
    area_cdr, vert_cdr, cdr_value = calculate_cdr(mask)

    # Create color mask
    color_mask = np.zeros((H, W, 3), dtype=np.uint8)
    mask_resized = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)

    color_mask[mask_resized == 1] = [0, 255, 0]    # cup = green
    color_mask[mask_resized == 2] = [0, 0, 255]    # disc = red

    overlay = cv2.addWeighted(img_rgb, 0.7, color_mask, 0.3, 0)
    out_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)

    # Save result
    out_path = os.path.join(save_folder, f"{out_name_prefix}.png")
    cv2.imwrite(out_path, out_bgr)

    return cdr_value, os.path.basename(out_path)
