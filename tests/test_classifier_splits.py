import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.dataset import Sample, make_splits


class ClassifierSplitTests(unittest.TestCase):
    def _samples(self, classes: list[str], images_per_class: int) -> list[Sample]:
        return [
            Sample(
                Path(name) / f"image_{image_index}.jpg",
                f"{name}/image_{image_index}.jpg",
                class_index,
                np.zeros(2, dtype=np.float32),
            )
            for class_index, name in enumerate(classes)
            for image_index in range(images_per_class)
        ]

    def test_awa2_splits_all_50_classes_at_70_15_15(self) -> None:
        classes = [f"class_{index}" for index in range(50)]
        samples = self._samples(classes, 20)
        metadata = {
            "train_classes": classes[:40],
            "test_classes": classes[40:],
        }

        splits, classifier_classes = make_splits(
            "AwA2",
            samples,
            classes,
            metadata,
            validation_fraction=0.15,
            seed=42,
        )

        self.assertEqual(classifier_classes, classes)
        self.assertEqual(
            {name: len(split) for name, split in splits.items()},
            {"train": 700, "val": 150, "test": 150},
        )
        for split in splits.values():
            self.assertEqual(
                {sample.class_id for sample in split},
                set(range(len(classes))),
            )
        split_ids = [{sample.sample_id for sample in split} for split in splits.values()]
        self.assertFalse(split_ids[0] & split_ids[1])
        self.assertFalse(split_ids[0] & split_ids[2])
        self.assertFalse(split_ids[1] & split_ids[2])

    def test_awa2_splits_uneven_class_sizes_proportionally(self) -> None:
        classes = ["small", "ten", "large"]
        counts = (3, 10, 101)
        samples = [
            Sample(
                Path(class_name) / f"image_{index}.jpg",
                f"{class_name}/image_{index}.jpg",
                class_id,
                np.zeros(2, dtype=np.float32),
            )
            for class_id, (class_name, count) in enumerate(zip(classes, counts))
            for index in range(count)
        ]

        splits, _ = make_splits(
            "AwA2",
            samples,
            classes,
            {},
            validation_fraction=0.15,
            seed=42,
        )

        expected_counts = {
            0: {"train": 1, "val": 1, "test": 1},
            1: {"train": 7, "val": 2, "test": 1},
            2: {"train": 71, "val": 15, "test": 15},
        }
        for class_id, expected in expected_counts.items():
            self.assertEqual(
                {
                    split_name: sum(sample.class_id == class_id for sample in split)
                    for split_name, split in splits.items()
                },
                expected,
            )

    def test_legacy_awa2_split_is_regenerated(self) -> None:
        classes = ["class_0"]
        samples = self._samples(classes, 10)

        with tempfile.TemporaryDirectory() as temporary_directory:
            split_file = Path(temporary_directory) / "AwA2.json"
            split_file.write_text(
                json.dumps(
                    {
                        "dataset": "AwA2",
                        "seed": 42,
                        "validation_fraction": 0.15,
                        "splits": {
                            "train": [f"class_0/image_{index}.jpg" for index in range(6)],
                            "val": [f"class_0/image_{index}.jpg" for index in range(6, 8)],
                            "test": [f"class_0/image_{index}.jpg" for index in range(8, 10)],
                        },
                    }
                ),
                encoding="utf-8",
            )

            splits, _ = make_splits(
                "AwA2",
                samples,
                classes,
                {},
                validation_fraction=0.15,
                seed=42,
                split_file=split_file,
            )

            self.assertEqual(
                {name: len(split) for name, split in splits.items()},
                {"train": 7, "val": 2, "test": 1},
            )
            saved_data = json.loads(split_file.read_text(encoding="utf-8"))
            self.assertNotIn("split_algorithm_version", saved_data)

    def test_cached_splits_are_saved_and_reused(self) -> None:
        classes = ["class_0", "class_1"]
        samples = self._samples(classes, 20)

        with tempfile.TemporaryDirectory() as temporary_directory:
            split_file = Path(temporary_directory) / "AwA2.json"
            original, _ = make_splits(
                "AwA2",
                samples,
                classes,
                {},
                validation_fraction=0.15,
                seed=42,
                split_file=split_file,
            )
            saved_data = json.loads(split_file.read_text(encoding="utf-8"))
            self.assertEqual(saved_data["seed"], 42)
            self.assertEqual(set(saved_data["splits"]), {"train", "val", "test"})

            repeated, _ = make_splits(
                "AwA2",
                samples,
                classes,
                {},
                validation_fraction=0.15,
                seed=42,
                split_file=split_file,
            )
            self.assertEqual(
                {
                    name: [sample.sample_id for sample in split]
                    for name, split in original.items()
                },
                {
                    name: [sample.sample_id for sample in split]
                    for name, split in repeated.items()
                },
            )
            with self.assertRaisesRegex(ValueError, "Видаліть цей файл"):
                make_splits(
                    "AwA2",
                    samples,
                    classes,
                    {},
                    validation_fraction=0.15,
                    seed=7,
                    split_file=split_file,
                )

    def test_cub_split_respects_official_test_and_stratifies_validation(self) -> None:
        classes = ["class_0", "class_1"]
        samples = self._samples(classes, 20)
        official_train_ids = {
            f"{class_name}/image_{image_index}.jpg"
            for class_name in classes
            for image_index in range(16)
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            split_file = Path(temporary_directory) / "CUB_200_2011.json"
            splits, classifier_classes = make_splits(
                "CUB_200_2011",
                samples,
                classes,
                {"train_ids": list(official_train_ids)},
                validation_fraction=0.15,
                seed=42,
                split_file=split_file,
            )
            repeated_splits, _ = make_splits(
                "CUB_200_2011",
                samples,
                classes,
                {"train_ids": list(official_train_ids)},
                validation_fraction=0.15,
                seed=42,
                split_file=split_file,
            )

        self.assertEqual(classifier_classes, classes)
        self.assertEqual(
            {
                name: [sample.sample_id for sample in split]
                for name, split in splits.items()
            },
            {
                name: [sample.sample_id for sample in split]
                for name, split in repeated_splits.items()
            },
        )
        self.assertEqual(len(splits["test"]), 8)
        self.assertEqual(len(splits["val"]), 5)
        self.assertEqual(len(splits["train"]), 27)
        self.assertEqual(
            {sample.sample_id for sample in splits["test"]},
            {sample.sample_id for sample in samples} - official_train_ids,
        )
        validation_counts = {
            class_id: sum(sample.class_id == class_id for sample in splits["val"])
            for class_id in range(len(classes))
        }
        self.assertEqual(sum(validation_counts.values()), 5)
        self.assertTrue(all(count in {2, 3} for count in validation_counts.values()))
        self.assertEqual(
            {
                class_id: sum(sample.class_id == class_id for sample in splits["train"])
                for class_id in range(len(classes))
            },
            {class_id: 16 - count for class_id, count in validation_counts.items()},
        )

    def test_sun_split_is_70_15_15_with_every_class_in_each_split(self) -> None:
        classes = ["small", "ten", "large"]
        counts = (3, 10, 101)
        samples = [
            Sample(
                Path(class_name) / f"image_{index}.jpg",
                f"{class_name}/image_{index}.jpg",
                class_id,
                np.zeros(2, dtype=np.float32),
            )
            for class_id, (class_name, count) in enumerate(zip(classes, counts))
            for index in range(count)
        ]

        splits, classifier_classes = make_splits(
            "SUN_Attribute",
            samples,
            classes,
            {},
            validation_fraction=0.15,
            seed=42,
        )

        self.assertEqual(classifier_classes, classes)
        split_ids = {
            name: {sample.sample_id for sample in split}
            for name, split in splits.items()
        }
        self.assertEqual(
            set().union(*split_ids.values()),
            {sample.sample_id for sample in samples},
        )
        self.assertFalse(split_ids["train"] & split_ids["val"])
        self.assertFalse(split_ids["train"] & split_ids["test"])
        self.assertFalse(split_ids["val"] & split_ids["test"])
        for split in splits.values():
            self.assertEqual({sample.class_id for sample in split}, {0, 1, 2})

        expected_counts = {
            0: {"train": 1, "val": 1, "test": 1},
            1: {"train": 7, "val": 2, "test": 1},
            2: {"train": 71, "val": 15, "test": 15},
        }
        for class_id, expected in expected_counts.items():
            self.assertEqual(
                {
                    split_name: sum(sample.class_id == class_id for sample in split)
                    for split_name, split in splits.items()
                },
                expected,
            )

    def test_sun_legacy_split_is_regenerated(self) -> None:
        classes = ["class_0"]
        samples = self._samples(classes, 20)
        with tempfile.TemporaryDirectory() as temporary_directory:
            split_file = Path(temporary_directory) / "SUN_Attribute.json"
            split_file.write_text(
                json.dumps(
                    {
                        "dataset": "SUN_Attribute",
                        "seed": 42,
                        "validation_fraction": 0.15,
                        "splits": {
                            "train": [f"class_0/image_{index}.jpg" for index in range(13)],
                            "val": [f"class_0/image_{index}.jpg" for index in range(13, 16)],
                            "test": [f"class_0/image_{index}.jpg" for index in range(16, 20)],
                        },
                    }
                ),
                encoding="utf-8",
            )

            splits, _ = make_splits(
                "SUN_Attribute",
                samples,
                classes,
                {},
                validation_fraction=0.15,
                seed=42,
                split_file=split_file,
            )

        self.assertEqual(
            {name: len(split) for name, split in splits.items()},
            {"train": 14, "val": 3, "test": 3},
        )

if __name__ == "__main__":
    unittest.main()
