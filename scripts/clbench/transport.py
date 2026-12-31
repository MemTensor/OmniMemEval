"""Minimal local HTTP transport for the native MemOS product routes."""

import http.client
import json
import socket
import urllib.parse
from pathlib import Path

root = Path(__file__).resolve().parent
project = "clbench-db"


class HTTP(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        # Keep AF_UNIX paths short even in deeply nested checkouts.
        import os

        fd = os.open(root / "state/product/uds", os.O_DIRECTORY)
        try:
            self.sock.connect(f"/proc/self/fd/{fd}/product.sock")
        finally:
            os.close(fd)


def call(path, **body):
    """Use an unprefixed operation name. Never replay an add on network failure."""
    h = HTTP("localhost", timeout=1500)
    try:
        url = "/product/" + path
        if path == "scheduler/status":
            h.request("GET", url + "?" + urllib.parse.urlencode(body))
        else:
            h.request(
                "POST",
                url,
                json.dumps(body, ensure_ascii=False).encode(),
                {"Content-Type": "application/json"},
            )
        response = h.getresponse()
        try:
            obj = json.loads(response.read())
        except ValueError as error:
            raise RuntimeError((path, response.status, "non-json reply")) from error
        if response.status != 200 or obj.get("code") != 200:
            message = str(obj.get("message") or obj.get("detail"))[:200]
            raise RuntimeError((path, response.status, message))
        result = obj["data"]
        if path in ("add", "scheduler/status"):
            if not isinstance(result, list) or len(result) != 1:
                raise RuntimeError((path, "bad envelope"))
            result = result[0]
        return result
    finally:
        h.close()
