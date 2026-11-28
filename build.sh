#!/usr/bin/env bash
# Builds the Windows executable (works from Windows, Linux or macOS with Go 1.24+).
set -euo pipefail
cd "$(dirname "$0")"
GOOS=windows GOARCH=amd64 go build -trimpath -ldflags "-H windowsgui -s -w" -o dist/3DModelBuilder.exe .
echo "Built dist/3DModelBuilder.exe"
