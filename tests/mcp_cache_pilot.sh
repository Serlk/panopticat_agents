#!/usr/bin/env bash
# Manual operator test. Run in the audited source checkout with its test venv active.
set -euo pipefail
umask 077
py=$(command -v python3)
export PATH=/usr/bin
cd "$(dirname "$0")/.."
[[ $py = /* && $EUID != 0 && -f tests/mcp_cache_pilot.py ]] || exit 77
registered=0
if [[ ${1-} == --registered || ${2-} == --registered ]]; then
  [[ ($# == 3 && $1 == --registered) ||
     ($# == 4 && $1 == --local-npu && $2 == --registered) ]] || exit 64
  [[ ${@: -2:1} =~ ^[0-9a-f]{32}$ && ${@: -1} =~ ^[0-9a-f]{64}$ ]] || exit 64
  registered=1
elif (( $# == 1 )); then
  case "$1" in
    --control-only|--local-npu|--serial) ;;
    *) exit 64 ;;
  esac
elif (( $# == 2 )); then
  [[ ($1 == --local-npu && ($2 == --serial || $2 == --sharing)) ||
     ($1 == --control-only && $2 == --serial) ]] || exit 64
elif (( $# != 0 )); then
  exit 64
fi

launch() (
  tmp=$(mktemp -d /tmp/mcp-replay.XXXXXXXX) || exit 1
  trap 'rm -rf -- "$tmp"' EXIT
  systemd-run --user --pipe --collect --wait --quiet \
    -p MemoryMax=200000000 -p MemorySwapMax=0 -p LimitCORE=0 -p UMask=0077 \
    -p NoNewPrivileges=yes -p 'RestrictAddressFamilies=AF_UNIX AF_NETLINK' \
    -p TasksMax=72 -p CPUQuota=200% -p RuntimeMaxSec=10800 -p OOMPolicy=kill \
    -p "WorkingDirectory=$PWD" --setenv=TEST_ISOLATION=1 --setenv=PYTHONHASHSEED=0 \
    --setenv="TMPDIR=$tmp" "$py" -B -s -m tests.mcp_cache_pilot "$@"
)
device_guard() {
  [[ $(systemctl show panopticat-npu.service -p MemoryMax --value) == 1800000000 &&
     $(systemctl show panopticat-npu.service -p MemorySwapMax --value) == 0 &&
     $(systemctl show panopticat-npu.service -p PrivateNetwork --value) == yes ]]
}
# Registered launches check the same device policy inside the guarded unit,
# after resolving any existing receipt but before the one-time claim.
if (( !registered )) && [[ ${1-} == --local-npu ]] && ! device_guard; then
  echo 'NPU guard unavailable, running offline control only' >&2
elif launch "$@"; then
  exit 0
elif (( registered )); then
  exit 1
elif [[ ${1-} == --control-only ]]; then
  exit 1
fi
echo 'Experiment stopped, replaying offline control in a fresh unit' >&2
launch --control-only
exit 1
