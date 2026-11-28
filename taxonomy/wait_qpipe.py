"""Wait up to five minutes for the local inference service."""
import time
from urllib.error import URLError
from urllib.request import urlopen

for attempt in range(150):
    try:
        with urlopen('http://127.0.0.1:8813/health', timeout=2) as response:
            if response.status == 200:
                break
    except (URLError, TimeoutError):
        pass
    time.sleep(2)
else:
    raise SystemExit('qpipe did not become healthy within five minutes')
