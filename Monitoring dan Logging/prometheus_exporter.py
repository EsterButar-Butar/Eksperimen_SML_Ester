from prometheus_client import start_http_server
from prometheus_client import Counter
from prometheus_client import Gauge

import psutil
import time

request_counter = Counter(
    "http_requests_total",
    "Total HTTP Requests"
)

cpu_usage = Gauge(
    "system_cpu_usage",
    "CPU Usage"
)

ram_usage = Gauge(
    "system_ram_usage",
    "RAM Usage"
)

start_http_server(8000)

print("Exporter berjalan pada port 8000")

while True:

    request_counter.inc()

    cpu_usage.set(
        psutil.cpu_percent()
    )

    ram_usage.set(
        psutil.virtual_memory().percent
    )

    time.sleep(5)