import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

class Model:
    def predict(self, data):
        assert data.shape == (1, 4)
        return [1]

class LabQuality(unittest.TestCase):
    def test_clustering_validation(self):
        cls = load('kmeans', ROOT/'Lab 6 ML/lab6_starter.py').MyKMeans
        data = [[1, 1], [2, 1], [9, 9], [9, 8]]
        with self.assertRaises(ValueError):
            cls(k=0)
        with self.assertRaises(ValueError):
            cls(k=5).fit(data)
        with self.assertRaises(ValueError):
            cls(k=2).fit([[float('nan'), 1], [2, 1]])
        model = cls(k=2).fit(data)
        self.assertEqual(len(model.predict(data)), 4)
        with self.assertRaises(ValueError):
            model.predict([[1, 2, 3]])

    def test_flask_contract(self):
        with patch('joblib.load', return_value=Model()):
            app = load('lab12', ROOT/'Lab 12/app.py').app
        client = app.test_client()
        self.assertEqual(client.post('/predict', json={'features':[1,2,3,4]}).json, {'prediction':1})
        for payload in [[], None, {'features':None}, {'features':[True,2,3,4]}, {'features':['nan',2,3,4]}, {'features':[[1],2,3,4]}]:
            res = client.post('/predict', json=payload) if payload is not None else client.post('/predict', data='null', content_type='application/json')
            self.assertEqual(res.status_code, 422, str(payload))
