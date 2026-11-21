"""Poll a server's Prometheus /metrics during a run.

Metric names differ between SGLang and vLLM and between versions, so this
does not hard-code them: it keeps every sample whose name matches a keyword
(KV cache usage, running/waiting requests, preemption/retraction) and
summarizes gauges by max and counters by increase. Check the printed names
once per framework version and pin them if needed.
"""
import re
import threading
import time

import requests

KEYWORDS = re.compile(r"(cache_usage|token_usage|kv_cache|num_running|"
                      r"num_requests_running|num_queue|waiting|preempt|"
                      r"retract|spec|accept|draft)", re.I)  # spec*: P2 acceptance metrics
SAMPLE = re.compile(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)")


def parse(text):
    vals = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        m = SAMPLE.match(line)
        if m and KEYWORDS.search(m.group(1)):
            name = m.group(1) + (m.group(2) or "")
            try:
                vals[name] = float(m.group(3))
            except ValueError:
                pass
    return vals


class Scraper:
    def __init__(self, base_url, interval_s=1.0):
        self.url = f"{base_url}/metrics"
        self.interval = interval_s
        self.samples = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            try:
                r = requests.get(self.url, timeout=2)
                self.samples.append((time.time(), parse(r.text)))
            except requests.RequestException:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=5)

    def summary(self):
        """{name: value}: max for gauges, increase for *_total counters."""
        if not self.samples:
            return {}
        names = set().union(*(s for _, s in self.samples))
        out = {}
        for name in sorted(names):
            series = [s[name] for _, s in self.samples if name in s]
            base = name.split("{")[0]
            if base.endswith("_total") or "preempt" in base or "retract" in base:
                out[name] = series[-1] - series[0]
            else:
                out[name] = max(series)
        return out
