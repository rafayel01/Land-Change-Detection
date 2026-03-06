"""
LandSense — Frontend Static Server
====================================
Serves land_change_detector.html (and any other static files in this folder)
on http://localhost:3000

Run:
    python serve.py
    python serve.py --port 5000    # custom port

Then open: http://localhost:3000
"""

import argparse
import os
from pathlib import Path
from http.server import HTTPServer, SimpleHTTPRequestHandler


class NoCacheHandler(SimpleHTTPRequestHandler):
    """Serve files with no-cache headers so edits reload instantly."""

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def log_message(self, format, *args):
        print(f"  [{self.address_string()}] {format % args}")


def main():
    parser = argparse.ArgumentParser(description="LandSense frontend server")
    parser.add_argument("--port", type=int, default=3000, help="Port to serve on (default: 3000)")
    parser.add_argument("--host", type=str, default="localhost", help="Host to bind (default: localhost)")
    args = parser.parse_args()

    # Serve from the directory where this script lives
    serve_dir = Path(__file__).parent.resolve()
    os.chdir(serve_dir)

    server = HTTPServer((args.host, args.port), NoCacheHandler)

    print()
    print("  ╔══════════════════════════════════════════╗")
    print(f"  ║  🌍 LandSense Frontend                   ║")
    print(f"  ║  http://{args.host}:{args.port}                    ║")
    print(f"  ║  Serving: {serve_dir}  ║")
    print("  ║  Ctrl+C to stop                          ║")
    print("  ╚══════════════════════════════════════════╝")
    print()
    print(f"  → Open: http://{args.host}:{args.port}/land_change_detector.html")
    print(f"  → Backend must be running on: http://localhost:8000")
    print()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Server stopped.")


if __name__ == "__main__":
    main()
