import json
import logging
from dataclasses import asdict
from backend.app.observability.models import RequestMetrics

# Configure standard logger
logger = logging.getLogger("graphmind.observability")
logger.setLevel(logging.INFO)

# Avoid adding multiple handlers if already added
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)

def log_request_metrics(metrics: RequestMetrics):
    """
    Logs structured metrics as JSON without sensitive data.
    """
    metrics_dict = asdict(metrics)
    # Output to stdout/stderr in a structured format
    logger.info(json.dumps(metrics_dict))
