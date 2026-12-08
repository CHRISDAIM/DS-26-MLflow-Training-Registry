# MLflow Training and Model Registry

Version and serve a reproducible room occupancy model with an explicit release gate.

**Evidence:** [UCI Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection). The raw data and fitted artifacts are not in version control. The pipeline downloads the named snapshots, prints a report and creates `docs/index.html` and `docs/results.json`. An existing archive with the same filename can be passed via `--data-dir`.

```bash
python -m venv .venv
# Activate the environment first (.venv/bin/activate or Windows Scripts/activate).
pip install -r requirements.txt
python main.py
python -m unittest -v
```

## Decision and limits

Room occupancy, not employee monitoring. Do not operate building systems based on this demo alone.

See [method notes](METHOD.md) and the [analysis report](docs/results.json). To view the interface offline, open `docs/index.html` in a browser.

Inspect runs and registry with `mlflow ui --backend-store-uri sqlite:///artifacts/registry.db`.
Serve the gated artifact with `uvicorn service:app`, then visit `http://localhost:8000/docs`.
Container option: `docker build -t occupancy-demo .` then `docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/artifacts:/artifacts:ro" occupancy-demo`.

Dataset citation: Candanedo, L. (2016), [Occupancy Detection](https://doi.org/10.24432/C5X01N), UCI Machine Learning Repository (CC BY 4.0).
