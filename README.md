# Machine Learning Coursework

[Launch the interactive clustering demo](https://bsse23-060.github.io/ML-work/)

A collection of academic Python exercises from individual machine learning labs. The web demo shows Lab 6's cluster assignment and mean-based centroid update with synthetic 2D points and selectable distance metrics. It keeps an empty centroid unchanged for a deterministic illustration; the Python assignment reinitializes it from the data. It does not expose original datasets or model files.

## Local use
Use Python 3.11 or 3.12, create a fresh virtual environment, and install the requirements for the lab you are running. Historical virtual environments are present in the repository; do not activate or redistribute them. For Lab 6:

```sh
pip install numpy matplotlib scikit-learn pytest
cd "Lab 6 ML"
python -m pytest lab6_test_kmeans.py
```

For Lab 12, install its requirements in a fresh environment, then run `python app.py` inside that directory and open http://127.0.0.1:5000. Only load trusted locally trained model artifacts; joblib deserialization is executable. Lab 12's leak_feature is an educational leakage example, not a suitable production predictor. The browser demo does not use that model.

The coursework is not a production ML service. Its results, deployment and dependencies should be evaluated independently for each lab.

The interactive demo provides a non-colour cluster marker distinction and a point-by-point accessible assignment table with total assigned distance. The diagnostic is a sum of raw selected-metric distances, not an objective the mean-update educational variant guarantees to minimize.

The browser experiment now accepts 2–100 custom x,y coordinate pairs (optional x,y header), including negative coordinates and decimals. Initial centres select the first point and its farthest point, and the scatter plot uses equal axis scaling. Invalid input is rejected without replacing the last valid experiment. No input leaves the browser. Run `node --test tests/demo.test.mjs` for parser, distance, centroid and plot regression checks.

January 2027 browser demo improvement (AI-assisted): cosine similarity normalizes vectors before their dot product, so tiny nonzero vectors retain their direction rather than silently underflowing. The scatter chart scales even very small nonzero spans to its plotting area, and the assignment table preserves input coordinate precision with scientific notation for small nonzero distances. These changes affect the browser demo only; original coursework remains unchanged.
