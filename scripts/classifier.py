from __future__ import annotations

import json
import random
import numpy as np
import torch

from typing import Any
from PIL import Image
from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from scripts.dataset import (
    Sample,
    make_splits,
    read_awa2,
    read_cub,
    read_sun
)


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
        output_dir: Path,
        epochs: int = 10,
        batch_size: int = 32,
        learning_rate: float = 1e-4,
        validation_fraction: float = 0.15,
        seed: int = 42,
        num_workers: int = 0,
        pretrained: bool = True,
    ) -> None:
        """Навчити модель із ранньою зупинкою та зберегти найкращу за валідацією."""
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
            split_file=DATASETS_DIR / "splits" / f"{self.dataset}.json",
        )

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
        best_accuracy, best_validation_loss = -1.0, float("inf")
        best_state, best_epoch = None, 0
        epochs_without_improvement = 0
        patience = 2

        for epoch in range(1, epochs + 1):
            self._train_epoch(train_loader, optimizer, criterion)
            metrics = self._evaluate(validation_loader)
            print(
                f"Епоха {epoch}/{epochs}: "
                f"val_accuracy={metrics['accuracy']:.4f}, "
                f"val_loss={metrics['loss']:.4f}"
            )
            if metrics["accuracy"] > best_accuracy:
                best_accuracy, best_epoch = metrics["accuracy"], epoch
                best_validation_loss = metrics["loss"]
                epochs_without_improvement = 0
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    print(
                        "Рання зупинка: val_accuracy не покращувалася "
                        f"протягом {patience} епох."
                    )
                    break
        if best_state is None:
            raise RuntimeError("Не вдалося отримати контрольну точку моделі.")
        self.model.load_state_dict(best_state)
        self.model.eval()

        output_dir.mkdir(parents=True, exist_ok=True)
        config = {
            "dataset": self.dataset,
            "model": self.model_name,
            "pretrained": pretrained,
            "image_size": IMAGE_SIZE,
            "image_mean": IMAGE_MEAN,
            "image_std": IMAGE_STD,
            "latent_dimension": self.model.fc.in_features,
            "num_classes": len(classifier_classes),
            "classifier_classes": classifier_classes,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "best_epoch": best_epoch,
            "best_validation_accuracy": best_accuracy,
            "best_validation_loss": best_validation_loss,
            "validation_fraction": validation_fraction,
            "seed": seed,
            "checkpoint": "model_checkpoint.pt",
        }
        torch.save({"state_dict": best_state}, output_dir / config["checkpoint"])
        test_loader = self._loader(
            splits["test"], self.transform, class_to_target, batch_size, False, num_workers
        )
        test_metrics = self._evaluate(test_loader)
        config["test_accuracy"] = test_metrics["accuracy"]
        config["test_loss"] = test_metrics["loss"]

        config_path = output_dir / "model_config.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        self.config = config
        for split_name, split_samples in splits.items():
            loader = self._loader(
                split_samples, self.transform, {}, batch_size, False, num_workers
            )
            self._save_latents(loader, output_dir / f"latent_{split_name}.npz")

    def save_latents(
        self,
        output_dir: Path,
        split_names: set[str],
        batch_size: int = 32,
        num_workers: int = 0,
    ) -> None:
        """Зберегти латентні дані вибраних частин завантаженою моделлю."""
        if self.model is None:
            raise RuntimeError("Спочатку навчіть модель або завантажте її конфігурацію.")
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size < 1
            or isinstance(num_workers, bool)
            or not isinstance(num_workers, int)
            or num_workers < 0
        ):
            raise ValueError(
                "batch_size має бути додатнім цілим числом, "
                "а num_workers — невід'ємним."
            )
        if not split_names.issubset({"train", "val", "test"}):
            raise ValueError("Набір split має містити лише train, val або test.")

        output_dir.mkdir(parents=True, exist_ok=True)
        readers = {"AwA2": read_awa2, "CUB_200_2011": read_cub, "SUN_Attribute": read_sun}
        samples, classes, metadata = readers[self.dataset](DATASETS_DIR / self.dataset)
        splits, classifier_classes = make_splits(
            self.dataset,
            samples,
            classes,
            metadata,
            self.config.get("validation_fraction", 0.15),
            self.config.get("seed", 42),
            split_file=DATASETS_DIR / "splits" / f"{self.dataset}.json",
        )
        if classifier_classes != self.config["classifier_classes"]:
            raise ValueError("Класи датасету не збігаються з конфігурацією класифікатора.")

        for split_name in split_names:
            if split_name not in splits:
                raise ValueError(f"Непідтримуваний split: {split_name}.")
            loader = self._loader(
                splits[split_name],
                self.transform,
                {},
                batch_size,
                False,
                num_workers,
            )
            self._save_latents(loader, output_dir / f"latent_{split_name}.npz")

    def extract_features(self, image_path: Path) -> torch.Tensor:
        """Вилучити латентних ознак 1 зображення."""
        if self.model is None:
            raise RuntimeError("Спочатку навчіть модель або завантажте її конфігурацію.")
        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            return self._latent(self.model, tensor)

    def _build_model(self, class_count: int, pretrained: bool) -> nn.Module:
        """Створити обрану ResNet."""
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
        loss_sum = 0.0
        criterion = nn.CrossEntropyLoss(reduction="sum")
        with torch.inference_mode():
            for batch in loader:
                images = batch["image"].to(self.device)
                labels = batch["target"].to(self.device)
                outputs = self.model(images)
                loss_sum += criterion(outputs, labels).item()
                correct += (outputs.argmax(1) == labels).sum().item()
                total += labels.numel()
        return {"accuracy": correct / total, "loss": loss_sum / total}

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
        split_name = path.stem.removeprefix("latent_")
        output_dir = path.parent

        np.savez_compressed(
            path,
            latent_vectors=np.concatenate(latents),
        )
        np.save(output_dir / f"class_labels_{split_name}.npy", np.concatenate(labels))
        np.save(
            output_dir / f"semantic_targets_{split_name}.npy",
            np.concatenate(semantics),
        )
        np.save(output_dir / f"sample_ids_{split_name}.npy", np.asarray(ids))

    @staticmethod
    def _latent(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
        """Обчислити вектор після avgpool, не передаючи його до model.fc."""
        features = images
        for layer in (
            "conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool"
        ):
            features = getattr(model, layer)(features)
        return torch.flatten(features, start_dim=1)