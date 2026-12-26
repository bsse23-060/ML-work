import importlib.util
import json
import subprocess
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

    def test_browser_real_iris_distance_parity(self):
        # Public Fisher/Anderson Iris dataset, via scikit-learn's bundled copy.
        # Petal length/width for the first 100 observations; no labels or rows committed.
        from sklearn.datasets import load_iris
        points = load_iris().data[:100, 2:4]
        model_cls = load('kmeans_real', ROOT/'Lab 6 ML/lab6_starter.py').MyKMeans
        code = """
import { parsePoints, initialCentres, assignmentDetails } from './docs/engine.mjs';
import { readFileSync } from 'node:fs';
const pts = parsePoints(readFileSync(0,'utf8'));
const centres = initialCentres(pts);
console.log(JSON.stringify({centres, result:Object.fromEntries(['euclidean','manhattan','cosine'].map(m=>[m,assignmentDetails(pts,centres,m)]))}));
"""
        raw = '\n'.join(','.join(str(x) for x in p) for p in points)
        js = json.loads(subprocess.check_output(['node','--input-type=module','-e',code], input=raw, text=True,cwd=ROOT))
        centres=np.array(js['centres'])
        for metric, rows in js['result'].items():
            model=model_cls(k=2, metric=metric)
            self.assertEqual(len(rows), 100)
            for point,row in zip(points,rows):
                distances=[model._distance(point,c) for c in centres]
                self.assertAlmostEqual(row['distance'], min(distances), places=10)
                self.assertAlmostEqual(row['distance'], distances[row['cluster']], places=10)

    def test_flask_contract(self):
        with patch('joblib.load', return_value=Model()):
            app = load('lab12', ROOT/'Lab 12/app.py').app
        client = app.test_client()
        self.assertEqual(client.post('/predict', json={'features':[1,2,3,4]}).json, {'prediction':1})
        for payload in [[], None, {'features':None}, {'features':[True,2,3,4]}, {'features':['nan',2,3,4]}, {'features':[[1],2,3,4]}]:
            res = client.post('/predict', json=payload) if payload is not None else client.post('/predict', data='null', content_type='application/json')
            self.assertEqual(res.status_code, 422, str(payload))
