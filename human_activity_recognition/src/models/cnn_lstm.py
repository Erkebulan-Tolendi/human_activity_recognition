"""CNN + LSTM: a 2D CNN describes every frame, an LSTM reads the sequence of descriptions."""
import torch
from torch import nn
from torchvision import models

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_backbone(name: str, pretrained: bool = True) -> tuple:
    """Returns (network without its classifier, embedding size)."""
    if name == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        net.fc = nn.Identity()
        return net, 512
    if name == "mobilenet_v2":
        net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        net.classifier = nn.Identity()
        return net, 1280
    raise ValueError(name)


class TemporalHead(nn.Module):
    """(B, T, D) embeddings -> class scores.

    ``kind='lstm'`` is the proposed model; ``kind='mean'`` averages the frames and is the
    order-blind control used to measure what the LSTM adds.
    """

    def __init__(self, in_dim, n_classes, hidden=128, dropout=0.5, kind="lstm"):
        super().__init__()
        self.kind = kind
        self.norm = nn.LayerNorm(in_dim)
        self.drop_in = nn.Dropout(dropout)
        if kind == "lstm":
            self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)
        elif kind == "mean":
            self.project = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        else:
            raise ValueError(kind)
        self.drop_out = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, n_classes)

    def forward(self, x):
        x = self.drop_in(self.norm(x))
        x = self.lstm(x)[0][:, -1] if self.kind == "lstm" else self.project(x.mean(1))
        return self.classifier(self.drop_out(x))


class CNNLSTM(nn.Module):
    """End-to-end CNN + LSTM. ``trainable``: 'none', 'last' (final CNN stage) or 'all'."""

    def __init__(self, n_classes, backbone="resnet18", pretrained=True, trainable="last",
                 hidden=128, dropout=0.5):
        super().__init__()
        self.backbone, dim = build_backbone(backbone, pretrained)
        self.head = TemporalHead(dim, n_classes, hidden, dropout)
        # Pretrained batch-norm statistics are kept: 8 clips per batch are too few to re-estimate them.
        self.freeze_bn = pretrained
        last = self.backbone.layer4 if backbone == "resnet18" else self.backbone.features[-4:]
        for p in self.backbone.parameters():
            p.requires_grad = trainable == "all"
        if trainable == "last":
            for p in last.parameters():
                p.requires_grad = True

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn:
            self.backbone.eval()
        return self

    def forward(self, clips):
        b, t = clips.shape[:2]
        return self.head(self.backbone(clips.flatten(0, 1)).view(b, t, -1))

    def param_groups(self, lr, backbone_lr):
        return [{"params": self.head.parameters(), "lr": lr},
                {"params": [p for p in self.backbone.parameters() if p.requires_grad], "lr": backbone_lr}]


@torch.no_grad()
def embed_frames(backbone, clips):
    """(B, T, 3, H, W) -> (B, T, D)."""
    return backbone(clips.flatten(0, 1)).view(*clips.shape[:2], -1)
