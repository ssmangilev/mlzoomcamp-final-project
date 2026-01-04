import torch
from PIL import Image
from io import BytesIO

from model import HierCarNet


class ModelService:
    def __init__(self, checkpoint_path: str, transform):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.transform = transform

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        print("=== CHECKPOINT BRAND2ID ===", checkpoint["brand2id"])
        print("=== CHECKPOINT MODEL2ID ===", checkpoint["model2id"])
        print("=== CHECKPOINT YEAR2ID ===", checkpoint["year2id"])

        self.brand2id = checkpoint["brand2id"]
        self.model2id = checkpoint["model2id"]
        self.year2id = checkpoint["year2id"]

        self.id2brand = {v: k for k, v in self.brand2id.items()}
        self.id2model = {v: k for k, v in self.model2id.items()}
        self.id2year = {v: k for k, v in self.year2id.items()}

        self.model = HierCarNet(
            n_brand=len(self.brand2id),
            n_model=len(self.model2id),
            n_year=len(self.year2id),
        )

        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_image(self, image_bytes: bytes) -> dict:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        x = self.transform(image).unsqueeze(0).to(self.device)

        brand_logits, model_logits, year_logits = self.model(x)

        brand_id = brand_logits.argmax(dim=1).item()
        model_id = model_logits.argmax(dim=1).item()
        year_id = year_logits.argmax(dim=1).item()
        return {
            "brand": self.id2brand[brand_id],
            "model": self.id2model[model_id],
            "year":  self.id2year[year_id],
        }
