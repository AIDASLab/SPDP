#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/../build"

make -C "${BUILD_DIR}" clean && make -C "${BUILD_DIR}" -j "$@"
make -C "${SCRIPT_DIR}" clean && make -C "${SCRIPT_DIR}" -j "$@"
