# prometheus_exporter.py
from prometheus_client import start_http_server, Summary
import random
import time

# Create a metric to track model prediction time
MODEL_PREDICTION_TIME = Summary('model_prediction_duration_seconds', 'Time spent processing model prediction')

# Decorator to record the time taken by the model's predict function
@MODEL_PREDICTION_TIME.time()
def model_predict():
    # Simulate a prediction with a random delay
    time.sleep(random.random())

if __name__ == '__main__':
    # Start the Prometheus client server on port 8000
    start_http_server(8000)
    while True:
        model_predict()
