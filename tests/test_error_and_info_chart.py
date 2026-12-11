import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from error_and_info_chart import build_plot, calculate_attribute_information


class ErrorAndInfoChartTests(unittest.TestCase):
    def test_json_split_loads_dataset_semantics_in_split_order(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset_dir = root / "datasets" / "AwA2"
            for class_name in ("class_a", "class_b"):
                image_dir = dataset_dir / "JPEGImages" / class_name
                image_dir.mkdir(parents=True)
                (image_dir / f"{class_name}.jpg").touch()
            (dataset_dir / "classes.txt").write_text(
                "0 class_a\n1 class_b\n",
                encoding="utf-8",
            )
            (dataset_dir / "predicate-matrix-binary.txt").write_text(
                "1 0\n0 1\n",
                encoding="utf-8",
            )
            (dataset_dir / "trainclasses.txt").write_text(
                "class_a\nclass_b\n",
                encoding="utf-8",
            )
            (dataset_dir / "testclasses.txt").write_text("", encoding="utf-8")
            split_file = root / "datasets" / "splits" / "AwA2.json"
            split_file.parent.mkdir()
            split_file.write_text(
                json.dumps(
                    {
                        "dataset": "AwA2",
                        "splits": {
                            "val": [
                                "JPEGImages/class_b/class_b.jpg",
                                "JPEGImages/class_a/class_a.jpg",
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            errors_path = root / "attribute_errors.txt"
            np.savetxt(errors_path, [0.2, 0.4])

            quality, information = calculate_attribute_information(
                errors_path,
                split_file,
            )

        np.testing.assert_allclose(quality, [0.8, 0.6])
        self.assertGreater(information[0], 0)
        self.assertGreater(information[1], 0)

    def test_information_uses_matching_split_semantics_and_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            split_dir = Path(temp_dir)
            errors_path = split_dir / "attribute_errors.txt"
            labels_path = split_dir / "class_labels_val.npy"
            np.savetxt(errors_path, [0.2, 0.6, 0.4])
            np.save(labels_path, [0, 0, 0, 1, 1, 1])
            np.save(
                split_dir / "semantic_targets_val.npy",
                [
                    [0, 1, 0.0],
                    [0, 1, 0.2],
                    [0, 1, 0.4],
                    [1, 1, 0.6],
                    [1, 1, 0.8],
                    [1, 1, 1.0],
                ],
            )

            quality, information = calculate_attribute_information(
                errors_path,
                labels_path,
            )

        np.testing.assert_allclose(quality, [0.8, 0.4, 0.6])
        self.assertGreater(information[0], 0)
        self.assertEqual(information[1], 0)
        self.assertGreater(information[2], 0)

    def test_build_plot_saves_png_and_reports_attribute_indices(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            split_dir = Path(temp_dir)
            errors_path = split_dir / "attribute_errors.txt"
            labels_path = split_dir / "class_labels_test.npy"
            output_path = split_dir / "chart.png"
            np.savetxt(errors_path, [0.2])
            np.save(labels_path, [0, 0, 1, 1])
            np.save(split_dir / "semantic_targets_test.npy", [[0], [0], [1], [1]])

            result = build_plot(errors_path, labels_path, output_path)

            self.assertEqual(result, output_path)
            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)

    def test_rejects_mismatched_error_and_semantic_attribute_counts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            split_dir = Path(temp_dir)
            errors_path = split_dir / "attribute_errors.txt"
            labels_path = split_dir / "class_labels_val.npy"
            np.savetxt(errors_path, [0.2, 0.4])
            np.save(labels_path, [0, 1])
            np.save(split_dir / "semantic_targets_val.npy", [[0], [1]])

            with self.assertRaisesRegex(ValueError, "не збігається"):
                calculate_attribute_information(errors_path, labels_path)


if __name__ == "__main__":
    unittest.main()
