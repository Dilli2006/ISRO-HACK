from __future__ import annotations


def require_torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required. Install with: "
            "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
        ) from exc
    return torch, nn


def build_colorizer(base_channels: int = 24):
    torch, nn = require_torch()

    class ConvBlock(nn.Module):
        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.net(x)

    class SmallUNet(nn.Module):
        def __init__(self):
            super().__init__()
            c = base_channels
            self.enc1 = ConvBlock(1, c)
            self.enc2 = ConvBlock(c, c * 2)
            self.enc3 = ConvBlock(c * 2, c * 4)
            self.pool = nn.MaxPool2d(2)
            self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
            self.dec2 = ConvBlock(c * 4, c * 2)
            self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
            self.dec1 = ConvBlock(c * 2, c)
            self.out = nn.Sequential(nn.Conv2d(c, 3, 1), nn.Sigmoid())

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            d2 = self.up2(e3)
            d2 = self.dec2(torch.cat([d2, e2], dim=1))
            d1 = self.up1(d2)
            d1 = self.dec1(torch.cat([d1, e1], dim=1))
            return self.out(d1)

    return SmallUNet()


class VGGPerceptualLoss:
    """Perceptual loss using VGG16 features (relu1_2, relu2_2, relu3_3).

    Expects model output in [0, 1] BGR and target in [0, 1] RGB.
    Both are converted to ImageNet-normalized RGB internally.
    """

    # ImageNet normalization (applied to RGB order)
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    def __init__(self, device: str = "cuda"):
        torch, nn = require_torch()
        import torchvision.models as models

        self.torch = torch
        self.device = torch.device(device)

        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        vgg.to(self.device).eval()

        # Freeze all VGG parameters
        for p in vgg.parameters():
            p.requires_grad = False

        # Extract feature maps at relu1_2 (idx 3), relu2_2 (idx 8), relu3_3 (idx 15)
        self.slice1 = nn.Sequential(*list(vgg.children())[:4]).to(self.device)
        self.slice2 = nn.Sequential(*list(vgg.children())[4:9]).to(self.device)
        self.slice3 = nn.Sequential(*list(vgg.children())[9:16]).to(self.device)

        self.mse = nn.MSELoss()

        # Pre-compute normalization tensors
        mean = torch.tensor(self.IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(self.IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self.register = mean, std

    def _to_imagenet_rgb(self, bgr_01):
        """Convert [0,1] BGR to ImageNet-normalized RGB tensor."""
        torch = self.torch
        # BGR [0,1] -> RGB [0,1]
        rgb = torch.flip(bgr_01, dims=[1])
        # Normalize
        mean, std = self.register
        return (rgb - mean) / std

    def __call__(self, pred_bgr, target_rgb):
        """
        Args:
            pred_bgr: model output, shape (B, 3, H, W), range [0, 1], BGR order
            target_rgb: ground truth, shape (B, 3, H, W), range [0, 1], RGB order
        Returns:
            Scalar perceptual loss
        """
        pred = self._to_imagenet_rgb(pred_bgr)
        target = self._to_imagenet_rgb(target_rgb)

        # Extract multi-scale features
        p1 = self.slice1(pred)
        t1 = self.slice1(target)
        p2 = self.slice2(p1)
        t2 = self.slice2(t1)
        p3 = self.slice3(p2)
        t3 = self.slice3(t2)

        # Feature matching loss at each scale
        loss = self.mse(p1, t1) + self.mse(p2, t2) + self.mse(p3, t3)
        return loss

