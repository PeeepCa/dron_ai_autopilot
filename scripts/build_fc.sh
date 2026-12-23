#!/usr/bin/env bash
# Downloads and builds the ArduPilot and Betaflight simulators into $FC_DIR (default ../fc).
# Needs git, uv, make and a C/C++ compiler.
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "${FC_DIR:-$repo/../fc}"
fc=$(cd "${FC_DIR:-$repo/../fc}" && pwd)
jobs=3

# fetch <name> <url> <tag> <submodule>...; the folder only appears once complete.
fetch() {
    local name=$1 url=$2 tag=$3
    shift 3
    [ -d "$fc/$name" ] && return
    rm -rf "$fc/$name.part"
    git clone --depth 1 --branch "$tag" "$url" "$fc/$name.part"
    git -C "$fc/$name.part" submodule update --init --recursive --depth 1 -- "$@"
    mv "$fc/$name.part" "$fc/$name"
}

if [ ! -x "$fc/ardupilot/build/sitl/bin/arducopter" ]; then
    fetch ardupilot https://github.com/ArduPilot/ardupilot Copter-4.7.3 \
        modules/waf modules/mavlink modules/lwip modules/littlefs \
        modules/DroneCAN/DSDL modules/DroneCAN/libcanard \
        modules/DroneCAN/dronecan_dsdlc modules/DroneCAN/pydronecan
    uv venv --allow-existing "$fc/venv"
    uv pip install --python "$fc/venv/bin/python" \
        empy==3.3.4 pexpect==4.9.0 future==1.0.0
    (
        cd "$fc/ardupilot"
        export PATH="$fc/venv/bin:$PATH"
        ./waf configure --board sitl --disable-tests --no-submodule-update
        ./waf copter -j "$jobs"
    )
fi

if [ ! -x "$fc/betaflight/obj/main/betaflight_SITL.elf" ]; then
    fetch betaflight https://github.com/betaflight/betaflight 2026.12.2 \
        lib/modules/mavlink lib/modules/dronecan/libcanard src/config
    make -C "$fc/betaflight" -j "$jobs" TARGET=SITL
fi
