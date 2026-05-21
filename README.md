# MLOps Batch Signal Job

Minimal deterministic batch job for the Task 0 ML/MLOps technical assessment.

The job loads YAML config, reads OHLCV CSV data, computes a rolling mean over `close`, generates a binary signal, writes machine-readable metrics, and records detailed logs.

For the first `window - 1` rows, rolling mean is undefined. This implementation excludes those rows from signal-rate computation while reporting `rows_processed` as the full number of loaded rows.

## Local Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the job:

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Docker Run

Build the image:

```bash
docker build -t mlops-task .
```

Run the container:

```bash
docker run --rm mlops-task
```

The container includes `data.csv` and `config.yaml`, writes `metrics.json` and `run.log` inside the container, prints the final metrics JSON to stdout, and exits with status code `0` on success.

## Example Metrics

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 40,
  "seed": 42,
  "status": "success"
}
```
