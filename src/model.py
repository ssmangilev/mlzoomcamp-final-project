import torch.nn as nn
import timm


class HierCarNet(nn.Module):
    def __init__(self, n_brand, n_model, n_year):
        super().__init__()
        self.backbone = timm.create_model(
            "resnet50",
            pretrained=False,  # ВАЖНО
            num_classes=0
        )
        d = self.backbone.num_features

        self.brand_fc = nn.Linear(d, n_brand)
        self.model_fc = nn.Linear(d, n_model)
        self.year_fc = nn.Linear(d, n_year)

    def forward(self, x):
        f = self.backbone(x)
        return (
            self.brand_fc(f),
            self.model_fc(f),
            self.year_fc(f),
        )
