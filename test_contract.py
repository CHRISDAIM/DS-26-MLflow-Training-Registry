import json
from pathlib import Path
import unittest

class PublishedReport(unittest.TestCase):
    def test_machine_readable_evidence(self):
        report=json.loads(Path("docs/results.json").read_text())
        self.assertIn("data_sha256",report)
        for digest in report["data_sha256"].values():
            self.assertRegex(digest,r"^[a-f0-9]{64}$")
        self.assertIn("decision",report)
        self.assertIn("validation",report)
    def test_api_validation_and_guard(self):
        from pydantic import ValidationError
        from fastapi import HTTPException
        from unittest.mock import patch
        from service import Observation, load
        with self.assertRaises(ValidationError):
            Observation(Temperature=18.0,Humidity=125.0,Light=200.0,CO2=550.0)
        with patch.dict("os.environ",{"MODEL_PATH":"missing-artifact.joblib"}):
            load.cache_clear()
            with self.assertRaises(HTTPException) as error: load()
            self.assertEqual(error.exception.status_code,503)
    def test_promoted_model_can_score_an_observation(self):
        import os
        from unittest.mock import patch
        from service import Observation,load,score
        if not Path("artifacts/occupancy.joblib").is_file():
            self.skipTest("Train once to test real artifact round trip")
        with patch.dict(os.environ,{"MODEL_PATH":"artifacts/occupancy.joblib"}):
            load.cache_clear()
            out=score(Observation(Temperature=22,Humidity=28,Light=420,CO2=650))
            self.assertTrue(0<=out["occupancy_probability"]<=1)
            self.assertEqual(out["release"]["name"],"room-occupancy")
            self.assertIsInstance(out["release"]["version"],int)
        load.cache_clear()
