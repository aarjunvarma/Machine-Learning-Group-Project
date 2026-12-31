import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Web App" / "ML_app_code"))
from predict import load_model, predict  # noqa: E402

BANNED = ["Mental Illness", "Serious Mental Illness", "Principal Diagnosis Class", "Additional Diagnosis Class"]


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = load_model()

    def test_diagnosis_columns_are_not_inputs(self):
        self.assertFalse(set(BANNED) & set(self.saved["columns"]))

    def test_one_raw_row_gives_one_prediction(self):
        row = pd.DataFrame([{c: "UNKNOWN" for c in self.saved["columns"]}])
        self.assertIn(predict(self.saved, row).iloc[0], {"YES", "NO"})

    def test_app_predictions_match_the_scored_model(self):
        encoder = self.saved["pipeline"].steps[0][1].named_transformers_["onehot"]
        categories = dict(zip(self.saved["columns"], encoder.categories_))
        rows = pd.DataFrame({c: [v[i % len(v)] for i in range(200)] for c, v in categories.items()})
        direct = self.saved["pipeline"].predict_proba(rows)[:, 1] > self.saved["threshold"]
        self.assertEqual(list(predict(self.saved, rows) == "NO"), list(direct))

    def test_missing_columns_are_named(self):
        with self.assertRaisesRegex(ValueError, "Age Group"):
            predict(self.saved, pd.DataFrame({"Sex": ["MALE"]}))


if __name__ == "__main__":
    unittest.main()
