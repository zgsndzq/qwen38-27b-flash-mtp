#!/usr/bin/env bash
# Config file to load. To run the older Bonsai 2 model, change this line to server.v1.json.
CONFIG="llmserver.json"
set -e
cd "$(dirname "$(readlink -f "$0")")"
exec python3 run_server.py "$CONFIG"
