"""Навчання ResNet-класифікатора та вилучення латентних ознак."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = ROOT / "datasets"
MODEL_CONFIGS_DIR = ROOT / "model_configs"
DATASET_NAME = "AwA2"
MODEL_NAME = "resnet18"
DATASETS = ("AwA2", "CUB_200_2011", "SUN_Attribute")
MODELS = ("resnet18", "resnet50")
IMAGE_SIZE = 224
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
MAX_TRAIN_IMAGES = 1000


@dataclass
class Sample:
    """Зображення з міткою класу, семантичним вектором та ідентифікатором."""

    path: Path
    sample_id: str
    class_id: int
    semantics: np.ndarray


class ImageSamples(Dataset):
    """Уніфікований адаптер зображень і їхніх міток."""

    def __init__(
        self,
        samples: list[Sample],
        transform: transforms.Compose,
        class_to_target: dict[int, int],
    ) -> None:
        self.samples = samples
        self.transform = transform
        self.class_to_target = class_to_target

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        with Image.open(sample.path) as image:
            tensor = self.transform(image.convert("RGB"))
        return {
            "image": tensor,
            "class_id": sample.class_id,
            "target": self.class_to_target.get(sample.class_id, -1),
            "semantics": torch.from_numpy(sample.semantics.astype(np.float32)),
            "sample_id": sample.sample_id,
        }


def read_classes(path: Path) -> list[str]:
    """Зчитати список класів із файла, у якому перед назвою вказано номер."""
    return [line.split(maxsplit=1)[1] for line in path.read_text(encoding="utf-8").splitlines()]


def read_awa2(root: Path) -> tuple[list[Sample], list[str], dict[str, Any]]:
    """Зчитати AwA2 та приєднати класовий бінарний вектор атрибутів."""
    classes = read_classes(root / "classes.txt")
    attributes = np.loadtxt(root / "predicate-matrix-binary.txt", dtype=np.float32)
    samples = [
        Sample(image, image.relative_to(root).as_posix(), class_id, attributes[class_id])
        for class_id, name in enumerate(classes)
        for image in sorted((root / "JPEGImages" / name).glob("*"))
        if image.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    train = (root / "trainclasses.txt").read_text(encoding="utf-8").splitlines()
    test = (root / "testclasses.txt").read_text(encoding="utf-8").splitlines()
    if (
        attributes.shape[0] != len(classes)
        or set(train) & set(test)
        or set(train + test) != set(classes)
    ):
        raise ValueError("Файли класів або матриця атрибутів AwA2 не узгоджені.")
    if not samples:
        raise FileNotFoundError(f"Не знайдено зображень AwA2 у {root / 'JPEGImages'}.")
    return samples, classes, {"train_classes": train, "test_classes": test}


def read_cub(root: Path) -> tuple[list[Sample], list[str], dict[str, Any]]:
    """Зчитати офіційне розбиття CUB і бінарні атрибути окремих зображень."""
    classes = read_classes(root / "classes.txt")
    image_paths = {
        int(key): value
        for key, value in (
            line.split(maxsplit=1)
            for line in (root / "images.txt").read_text(encoding="utf-8").splitlines()
        )
    }
    labels = {
        int(key): int(value) - 1
        for key, value in (
            line.split()
            for line in (root / "image_class_labels.txt").read_text(encoding="utf-8").splitlines()
        )
    }
    official_train = {
        int(key): value == "1"
        for key, value in (
            line.split()
            for line in (root / "train_test_split.txt").read_text(encoding="utf-8").splitlines()
        )
    }
    attribute_count = len((root / "attributes.txt").read_text(encoding="utf-8").splitlines())
    attribute_ids = {image_id: row for row, image_id in enumerate(image_paths)}
    semantics = np.zeros((len(image_paths), attribute_count), dtype=np.float32)
    seen = np.zeros_like(semantics, dtype=bool)
    annotation_path = root / "attributes" / "image_attribute_labels.txt"
    for line in annotation_path.read_text(encoding="utf-8").splitlines():
        image_id, attribute_id, present, *_ = line.split()
        row, column = attribute_ids[int(image_id)], int(attribute_id) - 1
        if not 0 <= column < attribute_count or present not in {"0", "1"} or seen[row, column]:
            raise ValueError(f"Некоректна або повторна анотація CUB: {line}")
        semantics[row, column] = float(present)
        seen[row, column] = True
    if (
        not seen.all()
        or set(labels) != set(image_paths)
        or set(official_train) != set(image_paths)
    ):
        raise ValueError("Файли зображень, розбиття та атрибутів CUB не узгоджені.")

    samples = [
        Sample(
            root / "images" / image_paths[image_id],
            image_paths[image_id],
            labels[image_id],
            semantics[attribute_ids[image_id]],
        )
        for image_id in sorted(image_paths)
    ]
    return samples, classes, {
        "train_ids": [image_paths[i] for i in image_paths if official_train[i]],
        "cub_attribute_encoding": "binary_presence_only",
    }


def read_sun(root: Path) -> tuple[list[Sample], list[str], dict[str, Any]]:
    """Зчитати SUN із готовими агрегованими неперервними оцінками атрибутів."""
    image_entries = loadmat(root / "images.mat")["images"].reshape(-1)
    semantics = loadmat(root / "attributeLabels_continuous.mat")["labels_cv"]
    paths = []
    for entry in image_entries:
        while isinstance(entry, np.ndarray):
            entry = entry.item()
        paths.append(str(entry))
    if len(paths) != len(semantics):
        raise ValueError("Кількість зображень і векторів атрибутів SUN не збігається.")
    classes = sorted({PurePosixPath(path).parent.name for path in paths})
    class_ids = {name: index for index, name in enumerate(classes)}
    samples = [
        Sample(
            root / "images" / Path(*PurePosixPath(path).parts),
            path,
            class_ids[PurePosixPath(path).parent.name],
            semantics[index].astype(np.float32),
        )
        for index, path in enumerate(paths)
    ]
    missing = next((sample.path for sample in samples if not sample.path.is_file()), None)
    if missing:
        raise FileNotFoundError(f"Зображення SUN не знайдено: {missing}")
    return samples, classes, {"sun_attribute_encoding": "official_aggregated_continuous_values"}


def make_splits(
    dataset: str,
    samples: list[Sample],
    classes: list[str],
    metadata: dict[str, Any],
    validation_fraction: float,
    seed: int,
    awa2_closed_set: bool = False,
) -> tuple[dict[str, list[Sample]], list[str]]:
    """Створити розбиття з урахуванням офіційних train/test для AwA2 та CUB."""
    if awa2_closed_set and dataset != "AwA2":
        raise ValueError("awa2_closed_set можна використовувати лише з набором AwA2.")
    rng = np.random.default_rng(seed)
    train_candidates, test = [], []
    if dataset == "AwA2":
        train_ids = {classes.index(name) for name in metadata["train_classes"]}
        train_candidates = [sample for sample in samples if sample.class_id in train_ids]
        if not awa2_closed_set:
            test_ids = {classes.index(name) for name in metadata["test_classes"]}
            test = [sample for sample in samples if sample.class_id in test_ids]
        classifier_classes = metadata["train_classes"]
    else:
        official_train = set(metadata.get("train_ids", []))
        train_candidates = [
            sample for sample in samples
            if dataset == "SUN_Attribute" or sample.sample_id in official_train
        ]
        test = [
            sample for sample in samples
            if dataset == "CUB_200_2011" and sample.sample_id not in official_train
        ]
        classifier_classes = classes

    by_class: dict[int, list[Sample]] = defaultdict(list)
    for sample in train_candidates:
        by_class[sample.class_id].append(sample)
    train, validation = [], []
    for class_samples in by_class.values():
        if len(class_samples) < 2:
            raise ValueError("Кожному класу потрібно щонайменше два навчальні зображення.")
        order = rng.permutation(len(class_samples))
        validation_count = max(1, round(len(class_samples) * validation_fraction))
        if dataset == "AwA2" and awa2_closed_set:
            if len(class_samples) < 3:
                raise ValueError(
                    "Кожному класу AwA2 потрібно щонайменше три зображення "
                    "для train, validation і test."
                )
            test_count = max(1, round(len(class_samples) * 0.2))
            if validation_count + test_count >= len(class_samples):
                raise ValueError(
                    "Недостатньо зображень AwA2 для непорожніх train, validation і test."
                )
            validation.extend(class_samples[i] for i in order[:validation_count])
            test.extend(
                class_samples[i]
                for i in order[validation_count : validation_count + test_count]
            )
            train.extend(
                class_samples[i] for i in order[validation_count + test_count :]
            )
        elif dataset == "SUN_Attribute":
            if len(class_samples) < 3:
                raise ValueError("Кожному класу SUN потрібно щонайменше три зображення.")
            validation_count = min(validation_count, len(class_samples) - 2)
            test_count = min(
                max(1, round(len(class_samples) * 0.2)),
                len(class_samples) - validation_count - 1,
            )
            test.extend(
                class_samples[i]
                for i in order[validation_count : validation_count + test_count]
            )
            validation.extend(class_samples[i] for i in order[:validation_count])
            train.extend(class_samples[i] for i in order[validation_count + test_count:])
        else:
            validation.extend(class_samples[i] for i in order[:validation_count])
            train.extend(class_samples[i] for i in order[validation_count:])
    if not train or not validation or not test:
        raise ValueError("Розбиття повинне містити train, validation і test.")
    return {"train": train, "val": validation, "test": test}, classifier_classes


class Classifier:
    """Навчає ResNet, завантажує конфігурацію та вилучає латентні ознаки."""

    def __init__(self, dataset: str = DATASET_NAME, model_name: str = MODEL_NAME) -> None:
        if dataset not in DATASETS or model_name not in MODELS:
            raise ValueError(f"Непідтримувана конфігурація: {dataset}/{model_name}.")
        self.dataset = dataset
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: nn.Module | None = None
        self.config: dict[str, Any] = {}
        self.transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(IMAGE_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
            ]
        )

    @classmethod
    def load_configuration(cls, config_path: Path) -> Classifier:
        """Завантажити JSON-конфігурацію та відповідні ваги класифікатора."""
        config_path = Path(config_path)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        classifier = cls(config["dataset"], config["model"])
        model = classifier._build_model(config["num_classes"], pretrained=False)
        checkpoint_path = config_path.parent / config["checkpoint"]
        checkpoint = torch.load(
            checkpoint_path, map_location=classifier.device, weights_only=True
        )
        model.load_state_dict(checkpoint["state_dict"])
        classifier.model = model.to(classifier.device).eval()
        classifier.config = config
        return classifier

    def train_model(
        self,
        epochs: int = 10,
        batch_size: int = 32,
        learning_rate: float = 1e-4,
        validation_fraction: float = 0.1,
        seed: int = 42,
        num_workers: int = 0,
        pretrained: bool = True,
        awa2_closed_set: bool = False,
    ) -> Path:
        """Навчити модель, обрати її за валідацією та зберегти конфігурацію й ознаки."""
        if epochs < 1 or batch_size < 1 or num_workers < 0:
            raise ValueError("Кількість епох і batch size мають бути додатніми.")
        if not 0 < validation_fraction < 0.8:
            raise ValueError("Частка валідації повинна бути між 0 та 0.8.")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        readers = {"AwA2": read_awa2, "CUB_200_2011": read_cub, "SUN_Attribute": read_sun}
        samples, classes, metadata = readers[self.dataset](DATASETS_DIR / self.dataset)
        splits, classifier_classes = make_splits(
            self.dataset,
            samples,
            classes,
            metadata,
            validation_fraction,
            seed,
            awa2_closed_set=awa2_closed_set,
        )

        #-----
        if MAX_TRAIN_IMAGES is not None:
            splits["train"] = random.sample(
                splits["train"],
                k=min(MAX_TRAIN_IMAGES, len(splits["train"])),
            )
        #-----

        class_to_target = {
            classes.index(name): index for index, name in enumerate(classifier_classes)
        }
        augmentation = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.RandomResizedCrop(IMAGE_SIZE),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
            ]
        )
        train_loader = self._loader(
            splits["train"], augmentation, class_to_target, batch_size, True, num_workers
        )
        validation_loader = self._loader(
            splits["val"], self.transform, class_to_target, batch_size, False, num_workers
        )
        self.model = self._build_model(len(classifier_classes), pretrained).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        best_accuracy, best_state, best_epoch = -1.0, None, 0

        for epoch in range(1, epochs + 1):
            self._train_epoch(train_loader, optimizer, criterion)
            metrics = self._evaluate(validation_loader)
            print(f"Епоха {epoch}/{epochs}: val_accuracy={metrics['accuracy']:.4f}")
            if metrics["accuracy"] > best_accuracy:
                best_accuracy, best_epoch = metrics["accuracy"], epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }
        if best_state is None:
            raise RuntimeError("Не вдалося отримати контрольну точку моделі.")
        self.model.load_state_dict(best_state)
        self.model.eval()

        output_dir = MODEL_CONFIGS_DIR / self.model_name / self.dataset
        output_dir.mkdir(parents=True, exist_ok=True)
        if self.dataset == "AwA2":
            split_strategy = (
                "within_class_train_validation_test"
                if awa2_closed_set
                else "official_class_holdout"
            )
        elif self.dataset == "CUB_200_2011":
            split_strategy = "official_image_split"
        else:
            split_strategy = "random_class_stratified"
        config = {
            "dataset": self.dataset,
            "model": self.model_name,
            "pretrained": pretrained,
            "image_size": IMAGE_SIZE,
            "image_mean": IMAGE_MEAN,
            "image_std": IMAGE_STD,
            "latent_dimension": self.model.fc.in_features,
            "latent_extraction_point": "after_global_average_pooling_before_fc",
            "num_classes": len(classifier_classes),
            "classifier_classes": classifier_classes,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "best_epoch": best_epoch,
            "best_validation_accuracy": best_accuracy,
            "validation_fraction": validation_fraction,
            "seed": seed,
            "split_sizes": {name: len(part) for name, part in splits.items()},
            "split_strategy": split_strategy,
            "dataset_metadata": {
                key: value for key, value in metadata.items() if key != "train_ids"
            },
            "checkpoint": "best_model.pt",
            "test_accuracy": None,
        }
        torch.save({"state_dict": best_state}, output_dir / config["checkpoint"])
        if self.dataset != "AwA2" or awa2_closed_set:
            test_loader = self._loader(
                splits["test"], self.transform, class_to_target, batch_size, False, num_workers
            )
            config["test_accuracy"] = self._evaluate(test_loader)["accuracy"]

        config_path = output_dir / "config.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        self.config = config
        for split_name, split_samples in splits.items():
            loader = self._loader(
                split_samples, self.transform, {}, batch_size, False, num_workers
            )
            self._save_latents(loader, output_dir / f"latent_{split_name}.npz")

        return config_path

    def extract_features(self, image_path: Path) -> torch.Tensor:
        """Вилучити ознаки після глобального усереднення та перед повнозв'язним шаром."""
        if self.model is None:
            raise RuntimeError("Спочатку навчіть модель або завантажте її конфігурацію.")
        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            return self._latent(self.model, tensor)

    def _build_model(self, class_count: int, pretrained: bool) -> nn.Module:
        """Створити обрану ResNet і замінити класифікаційний шар."""
        constructor, weights = {
            "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
            "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
        }[self.model_name]
        model = constructor(weights=weights if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, class_count)
        return model

    def _loader(
        self,
        samples: list[Sample],
        transform: transforms.Compose,
        class_to_target: dict[int, int],
        batch_size: int,
        shuffle: bool,
        workers: int,
    ) -> DataLoader:
        return DataLoader(
            ImageSamples(samples, transform, class_to_target),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=workers,
            pin_memory=self.device.type == "cuda",
        )

    def _train_epoch(
        self, loader: DataLoader, optimizer: torch.optim.Optimizer, criterion: nn.Module
    ) -> None:
        assert self.model is not None
        self.model.train()
        for batch in loader:
            images = batch["image"].to(self.device)
            labels = batch["target"].to(self.device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(self.model(images), labels)
            loss.backward()
            optimizer.step()

    def _evaluate(self, loader: DataLoader) -> dict[str, float]:
        assert self.model is not None
        self.model.eval()
        correct = total = 0
        with torch.inference_mode():
            for batch in loader:
                images = batch["image"].to(self.device)
                labels = batch["target"].to(self.device)
                correct += (self.model(images).argmax(1) == labels).sum().item()
                total += labels.numel()
        return {"accuracy": correct / total}

    def _save_latents(self, loader: DataLoader, path: Path) -> None:
        assert self.model is not None
        latents, labels, semantics, ids = [], [], [], []
        self.model.eval()
        with torch.inference_mode():
            for batch in loader:
                images = batch["image"].to(self.device)
                latents.append(self._latent(self.model, images).cpu().numpy())
                labels.append(batch["class_id"].numpy())
                semantics.append(batch["semantics"].numpy())
                ids.extend(batch["sample_id"])
        np.savez_compressed(
            path,
            latent_vectors=np.concatenate(latents),
            class_labels=np.concatenate(labels),
            semantic_targets=np.concatenate(semantics),
            sample_ids=np.asarray(ids),
        )

    @staticmethod
    def _latent(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
        """Обчислити вектор після avgpool, не передаючи його до model.fc."""
        features = images
        for layer in (
            "conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool"
        ):
            features = getattr(model, layer)(features)
        return torch.flatten(features, start_dim=1)


def main() -> None:
    """Запустити навчання для вибраної пари набору даних і моделі."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default=DATASET_NAME)
    parser.add_argument("--model", choices=MODELS, default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    classifier = Classifier(args.dataset, args.model)
    config_path = classifier.train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        num_workers=args.num_workers,
        pretrained=not args.no_pretrained,
    )
    print(f"Конфігурацію збережено: {config_path}")


if __name__ == "__main__":
    main()
