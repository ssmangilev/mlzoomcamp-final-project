import scipy.io as sio

from pathlib import Path
import scipy.io as sio
import pandas as pd
import shutil


def parse_class_name(name: str):
    """
    'AM General Hummer SUV 2000'
    → ('AM General', 'Hummer SUV', 2000)
    """
    parts = name.split()
    year = int(parts[-1])
    brand = parts[0] if parts[0] != "AM" else " ".join(parts[:2])
    model = name.replace(brand, "").replace(str(year), "").strip()
    return brand, model, year


def load_meta(devkit_path: Path):
    meta = sio.loadmat(str(devkit_path / "cars_meta.mat"))
    class_names = [c[0] for c in meta["class_names"][0]]
    return class_names


def parse_split(
    split_name: str,
    images_dir: Path,
    annos_path: Path,
    class_names: list[str],
):
    annos = sio.loadmat(str(annos_path))["annotations"][0]
    records = []

    for ann in annos:
        try:
            class_id = int(ann["class"].item())
            class_name = class_names[class_id - 1]
        except ValueError:
            continue
        brand, model, year = parse_class_name(class_name)
        records.append({
            "split": split_name,
            "filename": ann["fname"].item(),
            "class_id": class_id,
            "class_name": class_name,
            "brand": brand,
            "model": model,
            "year": year,
            "x1": int(ann["bbox_x1"].item()),
            "y1": int(ann["bbox_y1"].item()),
            "x2": int(ann["bbox_x2"].item()),
            "y2": int(ann["bbox_y2"].item()),
            "image_path": images_dir / ann["fname"].item(),
        })
    return pd.DataFrame(records)


def materialize_hierarchy(
    df: pd.DataFrame,
    output_root: Path,
    symlink: bool = True,
):
    for _, row in df.iterrows():
        dst_dir = (
            output_root
            / row["split"]
            / row["brand"]
            / row["model"]
            / str(row["year"])
        )
        dst_dir.mkdir(parents=True, exist_ok=True)

        dst_img = dst_dir / row["image_path"].name

        if dst_img.exists():
            continue

        if symlink:
            dst_img.symlink_to(row["image_path"].resolve())
        else:
            shutil.copy(row["image_path"], dst_img)


def build_car_datasets(
    data_root: str = Path.cwd() / "data",
    create_folders: bool = True,
    symlink: bool = True,
):
    data_root = Path(data_root)

    devkit = data_root / "car_devkit" / "devkit"
    train_dir = data_root / "cars_train" / "cars_train"

    class_names = load_meta(devkit)

    train_df = parse_split(
        "train",
        train_dir,
        devkit / "cars_train_annos.mat",
        class_names,
    )
    if create_folders:
        materialize_hierarchy(
            train_df,
            output_root=data_root / "by_brand_model_year" / "train",
            symlink=symlink,
        )

    return train_df


def main():
    df = build_car_datasets(
        data_root=Path.cwd() / "data",
        create_folders=True,
        symlink=True,
    )
    df.to_csv("./recatalog_df.csv")


if __name__ == "__main__":
    main()
