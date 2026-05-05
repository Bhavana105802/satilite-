import torch
import torch.nn as nn
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from scipy import fftpack
import torchvision.transforms as transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224

# ===========================
# FFT + DCT
# ===========================
def apply_fft(img):
    gray = np.mean(img, axis=2) / 255.0
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    return np.log1p(np.abs(fshift))

def apply_dct(img):
    gray = np.mean(img, axis=2) / 255.0
    dct = fftpack.dct(fftpack.dct(gray, axis=0), axis=1)
    return np.log1p(np.abs(dct))

# ===========================
# MODEL
# ===========================
class SCAF(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(2.0))

    def forward(self, x):
        blur1 = nn.functional.avg_pool2d(x, 3, 1, 1)
        blur2 = nn.functional.avg_pool2d(x, 5, 1, 2)
        low = (blur1 + blur2) / 2
        residual = x - low
        weight = torch.sigmoid(self.alpha * residual)
        return low + residual * weight


class Branch(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch,32,3,padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32,64,3,padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64,128,3,padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((4,4))
        )

    def forward(self,x):
        feat = self.net(x)
        return feat, feat.view(x.size(0),-1)


class DCAF(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim * 6, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim)
        )

    def forward(self, f1, f2, f3):
        diff12 = torch.abs(f1 - f2)
        diff13 = torch.abs(f1 - f3)
        diff23 = torch.abs(f2 - f3)

        fused = torch.cat([f1, f2, f3], dim=1)
        diff = torch.cat([diff12, diff13, diff23], dim=1)

        x = torch.cat([fused, diff], dim=1)
        return self.fc(x), diff12


class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.scaf = SCAF()
        self.fft = Branch(1)
        self.dct = Branch(1)
        self.rgb = Branch(3)
        self.dcaf = DCAF(128*4*4)

        self.fc = nn.Sequential(
            nn.Linear(128*4*4,256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256,2)
        )

    def forward(self, fft, dct, rgb):
        rgb = self.scaf(rgb)

        fmap_rgb, f3 = self.rgb(rgb)
        fmap_fft, f1 = self.fft(fft)
        fmap_dct, f2 = self.dct(dct)

        x, d12 = self.dcaf(f1, f2, f3)

        out = self.fc(x)

        return out, fmap_rgb, d12


# ===========================
# GRAD-CAM (FIXED)
# ===========================
class GradCAM:
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None

        target_layer = self.model.rgb.net[8]  # last conv

        target_layer.register_forward_hook(self.forward_hook)
        target_layer.register_backward_hook(self.backward_hook)

    def forward_hook(self, module, input, output):
        self.activations = output

    def backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def generate(self):
        weights = torch.mean(self.gradients, dim=(2,3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze()

        cam = cam.cpu().detach().numpy()
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (224,224))
        cam = cam / cam.max()
        return cam


# ===========================
# LOAD IMAGE
# ===========================
def load_image(path):
    img = Image.open(path).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    img_np = np.array(img)

    transform = transforms.ToTensor()
    rgb = transform(img).unsqueeze(0)

    fft = apply_fft(img_np)
    dct = apply_dct(img_np)

    fft = torch.tensor(fft).unsqueeze(0).unsqueeze(0).float()
    dct = torch.tensor(dct).unsqueeze(0).unsqueeze(0).float()

    fft = nn.functional.interpolate(fft, size=(IMAGE_SIZE, IMAGE_SIZE))
    dct = nn.functional.interpolate(dct, size=(IMAGE_SIZE, IMAGE_SIZE))

    return img_np, fft.to(DEVICE), dct.to(DEVICE), rgb.to(DEVICE)


# ===========================
# MAIN
# ===========================
def explain(image_path):

    model = Model().to(DEVICE)
    model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
    model.eval()

    gradcam = GradCAM(model)

    img_np, fft, dct, rgb = load_image(image_path)

    output, fmap_rgb, d12 = model(fft, dct, rgb)

    pred = output.argmax()

    model.zero_grad()
    output[0, pred].backward()

    cam = gradcam.generate()

    # DCAF map
    d12 = d12.view(-1,128,4,4).mean(1).cpu().detach().numpy()[0]
    d12 = cv2.resize(d12, (224,224))

    fft_img = fft.cpu().numpy()[0,0]
    dct_img = dct.cpu().numpy()[0,0]

    # ===========================
    # PLOT
    # ===========================
    plt.figure(figsize=(12,8))

    plt.subplot(2,3,1)
    plt.title("Original")
    plt.imshow(img_np)

    plt.subplot(2,3,2)
    plt.title("Grad-CAM")
    plt.imshow(img_np)
    plt.imshow(cam, cmap='jet', alpha=0.5)

    plt.subplot(2,3,3)
    plt.title("FFT")
    plt.imshow(fft_img, cmap='gray')

    plt.subplot(2,3,4)
    plt.title("DCT")
    plt.imshow(dct_img, cmap='gray')

    plt.subplot(2,3,5)
    plt.title("DCAF Discrepancy")
    plt.imshow(d12, cmap='jet')

    plt.tight_layout()
    plt.show()


# ===========================
if __name__ == "__main__":
    explain("16094.jpg")