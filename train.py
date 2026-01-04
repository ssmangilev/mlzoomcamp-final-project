from pathlib import Path

import torch
import torch.nn as nn
import timm
from torch.utils.data import Dataset
from PIL import Image
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import transforms


def evaluate(model, loader, maps):
    model.eval()
    total_loss = 0
    n = 0

    with torch.no_grad():
        for imgs, b, m, y in loader:
            imgs = imgs.cuda()
            b = b.cuda()
            m = m.cuda()
            y = y.cuda()

            blog, mlog, ylog = model(imgs)
            loss = hierarchical_loss(
                blog, mlog, ylog,
                b, m, y,
                maps[3], maps[4]
            )

            total_loss += loss.item() * imgs.size(0)
            n += imgs.size(0)

    return total_loss / n


def build_hierarchy(root):
    brands = sorted(p.name for p in root.iterdir())
    brand2id = {b: i for i, b in enumerate(brands)}

    model2id = {}
    year2id = {}

    brand_to_models = {}
    model_to_years = {}

    model_counter = 0
    year_counter = 0

    for brand in brands:
        brand_path = root / brand
        brand_to_models[brand2id[brand]] = set()

        for model in sorted(p.name for p in brand_path.iterdir()):
            model2id[(brand, model)] = model_counter
            brand_to_models[brand2id[brand]].add(model_counter)

            model_path = brand_path / model
            model_to_years[model_counter] = set()

            for year in sorted(p.name for p in model_path.iterdir()):
                year2id[(brand, model, year)] = year_counter
                model_to_years[model_counter].add(year_counter)
                year_counter += 1

            model_counter += 1

    return brand2id, model2id, year2id, brand_to_models, model_to_years


class CarDataset(Dataset):
    def __init__(self, root, transform, maps):
        self.samples = []
        self.transform = transform
        self.brand2id, self.model2id, self.year2id = maps[:3]

        for img in root.rglob("*.jpg"):
            rel = img.relative_to(root)
            parts = rel.parts

            brand = parts[0]
            model = parts[1]
            year = parts[2]

            if brand not in self.brand2id:
                print("❌ Unknown brand:", brand)
                continue

            if (brand, model) not in self.model2id:
                print("❌ Unknown model:", brand, model)
                continue

            if (brand, model, year) not in self.year2id:
                print("❌ Unknown year:", brand, model, year)
                continue

            self.samples.append((
                img,
                self.brand2id[brand],
                self.model2id[(brand, model)],
                self.year2id[(brand, model, year)],
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        img_path, b, m, y = self.samples[i]
        img = Image.open(img_path).convert("RGB")
        return self.transform(img), b, m, y


class HierCarNet(nn.Module):
    def __init__(self, n_brand, n_model, n_year):
        super().__init__()
        self.backbone = timm.create_model(
            "resnet50",
            pretrained=True,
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


def masked_ce(logits, targets, valid_ids):
    mask = torch.full_like(logits, float("-inf"))
    mask[:, valid_ids] = 0
    return F.cross_entropy(logits + mask, targets)


def hierarchical_loss(
    brand_logits, model_logits, year_logits,
    brand_gt, model_gt, year_gt,
    brand_to_models, model_to_years
):
    Lb = F.cross_entropy(brand_logits, brand_gt)

    Lm = sum(
        masked_ce(
            model_logits[i:i+1],
            model_gt[i:i+1],
            list(brand_to_models[brand_gt[i].item()])
        )
        for i in range(len(brand_gt))
    ) / len(brand_gt)

    Ly = sum(
        masked_ce(
            year_logits[i:i+1],
            year_gt[i:i+1],
            list(model_to_years[model_gt[i].item()])
        )
        for i in range(len(model_gt))
    ) / len(model_gt)

    return Lb + Lm + 0.5 * Ly


def train(model, train_loader, val_loader, brand2id, model2id, year2id, maps):
    best_val = float("inf")
    opt = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 1e-5},
            {"params": model.brand_head.parameters(), "lr": 1e-4},
            {"params": model.model_head.parameters(), "lr": 1e-4},
            {"params": model.year_head.parameters(), "lr": 1e-4},
        ],
        weight_decay=1e-4
    )

    for epoch in range(30):
        model.train()

        for imgs, b, m, y in train_loader:
            imgs = imgs.cuda()
            b = b.cuda()
            m = m.cuda()
            y = y.cuda()

            blog, mlog, ylog = model(imgs)
            loss = hierarchical_loss(
                blog, mlog, ylog,
                b, m, y,
                maps[3], maps[4]
            )

            opt.zero_grad()
            loss.backward()
            opt.step()

        val_loss = evaluate(model, val_loader, maps)
        print(f"Epoch {epoch}: val_loss={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            print("best_val is:", best_val)
            torch.save({
                "model_state": model.state_dict(),
                "brand2id": brand2id,
                "model2id": model2id,
                "year2id": year2id,
                "epoch": epoch,
                "val_loss": val_loss,
            }, "best_model.pth")

            print("✅ Saved best model")


def main():
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])

    train_root = Path("./data/by_brand_model_year")
    maps = build_hierarchy(train_root)
    full_train_ds = CarDataset(train_root, transform, maps)
    brand2id, model2id, year2id = maps[:3]
    train_size = int(0.8 * len(full_train_ds))
    val_size = len(full_train_ds) - train_size
    train_ds, val_ds = random_split(
        full_train_ds,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=32,
        shuffle=True,
        num_workers=6,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=32,
        shuffle=False,
        num_workers=6,
        pin_memory=True
    )
    model = HierCarNet(
        n_brand=len(maps[0]),
        n_model=len(maps[1]),
        n_year=len(maps[2])
    ).cuda()
    train(model, train_loader, val_loader, brand2id, model2id, year2id, maps)


if __name__ == "__main__":
    main()
