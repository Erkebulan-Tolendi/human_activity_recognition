"""3D CNNs, which convolve over time and space together."""
from torch import nn
from torchvision.models.video import R3D_18_Weights, r3d_18

KINETICS_MEAN, KINETICS_STD = [0.43216, 0.394666, 0.37645], [0.22803, 0.22145, 0.216989]


class Small3DCNN(nn.Module):
    """Lightweight 3D CNN trained from scratch (~1.2 M parameters). The first
    block reduces the spatial resolution by four, which keeps the memory and time cost low."""

    def __init__(self, n_classes, dropout=0.5, width=32):
        super().__init__()

        def block(i, o, pool, stride=1):
            return nn.Sequential(nn.Conv3d(i, o, 3, stride=stride, padding=1, bias=False), nn.BatchNorm3d(o),
                                 nn.ReLU(inplace=True), nn.MaxPool3d(pool))

        w = width
        self.features = nn.Sequential(
            block(3, w, (1, 2, 2), (1, 2, 2)), block(w, 2 * w, 2), block(2 * w, 4 * w, 2), block(4 * w, 8 * w, 2),
            nn.AdaptiveAvgPool3d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(8 * w, n_classes))

    def forward(self, clips):                       # clips: (B, T, C, H, W)
        return self.head(self.features(clips.transpose(1, 2)))

    def param_groups(self, lr, backbone_lr=None):
        return [{"params": self.parameters(), "lr": lr}]


class R3D18(nn.Module):
    """R3D-18 pretrained on Kinetics-400. ``trainable``: 'none' (new classifier only), 'last' or 'all'."""

    def __init__(self, n_classes, pretrained=True, trainable="last", dropout=0.5):
        super().__init__()
        self.net = r3d_18(weights=R3D_18_Weights.KINETICS400_V1 if pretrained else None)
        self.net.fc = nn.Identity()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, n_classes))
        self.freeze_bn = pretrained
        for p in self.net.parameters():
            p.requires_grad = trainable == "all"
        if trainable == "last":
            for p in self.net.layer4.parameters():
                p.requires_grad = True

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn:
            self.net.eval()
        return self

    def forward(self, clips):
        return self.head(self.net(clips.transpose(1, 2)))

    def param_groups(self, lr, backbone_lr):
        return [{"params": self.head.parameters(), "lr": lr},
                {"params": [p for p in self.net.parameters() if p.requires_grad], "lr": backbone_lr}]


class R3D18Tail(nn.Module):
    """The last stage + classifier of an ``R3D18``, fed with cached stage-3 activations.

    It shares its modules with the full network, so training the tail trains that network.
    """

    def __init__(self, full: R3D18):
        super().__init__()
        self.layer4, self.pool, self.head = full.net.layer4, full.net.avgpool, full.head

    def train(self, mode=True):
        super().train(mode)
        self.layer4.eval()                          # keep the pretrained batch-norm statistics
        return self

    def forward(self, x):
        return self.head(self.pool(self.layer4(x)).flatten(1))

    def param_groups(self, lr, backbone_lr):
        return [{"params": self.head.parameters(), "lr": lr},
                {"params": [p for p in self.layer4.parameters() if p.requires_grad], "lr": backbone_lr}]


def r3d18_prefix(full: R3D18) -> nn.Module:
    """Everything before the last stage (never trained in the 'none' and 'last' settings)."""
    return nn.Sequential(full.net.stem, full.net.layer1, full.net.layer2, full.net.layer3)
