import unittest

import pandas as pd

from phishing_detector.data import clean_dataset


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


if __name__ == "__main__":
    unittest.main()
