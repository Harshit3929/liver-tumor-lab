"""Run the local website and Python model API."""
from __future__ import annotations
import argparse
import http.client
import json
import threading
import webbrowser


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", args.port, timeout=1)
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        existing = json.loads(response.read())
        connection.close()
        if response.status == 200 and existing.get("application") == "Liver Tumor Lab website":
            print(f"Website is already running: http://127.0.0.1:{args.port}", flush=True)
            if not args.no_browser:
                try:
                    webbrowser.open(f"http://127.0.0.1:{args.port}")
                except OSError:
                    pass
            return
    except (OSError, ValueError, http.client.HTTPException):
        pass
    import uvicorn
    if not args.no_browser:
        # Opening is best effort; the printed URL always remains usable.
        def open_browser():
            try:
                webbrowser.open(f"http://127.0.0.1:{args.port}")
            except OSError:
                pass
        threading.Timer(2, open_browser).start()
    print(f"Liver Tumor Lab website: http://127.0.0.1:{args.port}", flush=True)
    uvicorn.run("liver_tumor.web:app", host="127.0.0.1", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
