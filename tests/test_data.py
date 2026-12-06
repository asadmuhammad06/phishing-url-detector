import unittest

import pandas as pd

from phishing_detector.data import clean_dataset
from phishing_detector.features import (
    FEATURE_COLUMNS,
    extract_feature_frame,
    extract_url_features,
)
from phishing_detector.modeling import evaluate_predictions, split_by_url


class CleanDatasetTests(unittest.TestCase):
    def test_trims_text_removes_exact_duplicates_and_keeps_distinct_url_records(self):
        data = pd.DataFrame(
            [
                {"URL": " https://example.com ", "Title": " Example ", "label": 1},
                {"URL": "https://example.com", "Title": "Example", "label": 1},
                {"URL": "https://example.com", "Title": "Different record", "label": 1},
            ]
        )

        cleaned = clean_dataset(data)

        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned.loc[0, "URL"], "https://example.com")
        self.assertEqual(cleaned.loc[0, "Title"], "Example")
        self.assertEqual(cleaned["label"].tolist(), [1, 1])

    def test_rejects_missing_values(self):
        data = pd.DataFrame(
            [{"URL": "https://example.com", "feature": None, "label": 1}]
        )

        with self.assertRaisesRegex(ValueError, "missing values"):
            clean_dataset(data)

    def test_rejects_labels_outside_binary_domain(self):
        data = pd.DataFrame([{"URL": "https://example.com", "label": 2}])

        with self.assertRaisesRegex(ValueError, "only 0 and 1"):
            clean_dataset(data)


class UrlFeatureTests(unittest.TestCase):
    def test_extracts_lexical_features_without_network_access(self):
        features = extract_url_features("https://192.0.2.1/login?account=user")

        self.assertEqual(features["has_https"], 1)
        self.assertEqual(features["has_ip_hostname"], 1)
        self.assertEqual(features["path_segment_count"], 1)
        self.assertEqual(features["has_suspicious_keyword"], 1)
        self.assertEqual(set(features), set(FEATURE_COLUMNS))

    def test_accepts_hostnames_without_scheme_and_preserves_series_index(self):
        urls = pd.Series(["example.com/path", "example.org"], index=[4, 9])

        features = extract_feature_frame(urls)

        self.assertEqual(features.index.tolist(), [4, 9])
        self.assertEqual(features.columns.tolist(), list(FEATURE_COLUMNS))
        self.assertEqual(features["has_https"].tolist(), [0, 0])

    def test_rejects_empty_or_malformed_urls(self):
        for url in (" ", "https://[broken"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                extract_url_features(url)


class ModelEvaluationTests(unittest.TestCase):
    def test_metrics_use_phishing_label_zero_as_positive(self):
        metrics = evaluate_predictions([0, 0, 1, 1], [0, 1, 0, 1])

        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)

    def test_split_keeps_repeated_urls_together(self):
        data = pd.DataFrame(
            [
                {"URL": f"https://site-{i}.com", "label": i % 2}
                for i in range(20)
                for _ in range(2 if i == 0 else 1)
            ]
        )

        train_indices, test_indices = split_by_url(data, random_state=3)
        train_urls = set(data.iloc[train_indices]["URL"])
        test_urls = set(data.iloc[test_indices]["URL"])

        self.assertFalse(train_urls & test_urls)
        self.assertEqual(set(data.iloc[train_indices]["label"]), {0, 1})
        self.assertEqual(set(data.iloc[test_indices]["label"]), {0, 1})

    def test_split_rejects_urls_with_conflicting_labels(self):
        data = pd.DataFrame(
            [
                {"URL": "https://same.example", "label": 0},
                {"URL": "https://same.example", "label": 1},
            ]
        )

        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            split_by_url(data)


if __name__ == "__main__":
    unittest.main()
