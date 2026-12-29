#!/usr/bin/bash
# Manual operator probe. Launch from a reviewed panopticat_agents root.
set -euo pipefail
export PATH=/usr/bin
if [[ $# != 1 || "$1" != "--local-npu" || "$EUID" == 0 ]]; then
  echo "Run as the device owner with --local-npu" >&2
  exit 64
fi
# The unit parser treats spaces, specifiers and colons in bind paths specially.
for dir in "$HOME" "$PWD"; do
  [[ "$dir" =~ ^/[A-Za-z0-9._/-]+$ && "$(realpath "$dir")" == "$dir" ]] || exit 77
done
[ "$(systemctl show panopticat-npu.service -p ActiveState --value)" = inactive ] || { echo "existing service active"; exit 75; }
assets="$HOME/.local/share/panopticat-npu"
for file in "$assets" "$PWD/tests/npu_session_pilot.py" "$PWD/worker/local_encoder.py";do
 [[ "$(realpath "$file")" == "$file" && -O "$file" ]] || exit 77
done
args=(/usr/bin/systemd-run --system --unit="panopticat-probe-$(date +%s)" --pipe --collect --wait --uid="$(id -u)" --gid="$(id -g)"
  -p Type=exec
  -p WorkingDirectory=/tmp
  -p UMask=0077
  -p MemoryAccounting=yes
  -p MemoryMax=1800000000
  -p MemoryHigh=1610612736
  -p MemorySwapMax=0
  -p LimitMEMLOCK=1600M
  -p LimitCORE=0
  -p TasksMax=128
  -p CPUQuota=150%
  -p Nice=10
  -p TimeoutStopSec=5
  -p RuntimeMaxSec=135
  -p KillMode=control-group
  -p OOMPolicy=kill
  -p NoNewPrivileges=yes
  -p CapabilityBoundingSet=
  -p RestrictSUIDSGID=yes
  -p DevicePolicy=closed
  -p "DeviceAllow=/dev/accel/accel0 rw"
  -p PrivateNetwork=yes
  -p PrivateTmp=yes
  -p ProtectHome=tmpfs
  -p ProtectSystem=strict
  -p TemporaryFileSystem=/opt
  -p "BindReadOnlyPaths=$assets:/opt/panopticat-npu $PWD/tests/npu_session_pilot.py:/opt/probe/pilot.py $PWD/worker/local_encoder.py:/opt/probe/local_encoder.py"
  -p ProtectKernelTunables=yes
  -p ProtectKernelModules=yes
  -p ProtectControlGroups=yes
  -p "RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX AF_NETLINK"
  -p RestrictNamespaces=yes
  -p ProtectHostname=yes
  -p LockPersonality=yes
  -p ProtectProc=invisible
  --setenv=HOME=/tmp
  --setenv=FLM_MODEL_PATH=/opt/panopticat-npu/models
  --setenv=XILINX_XRT=/opt/panopticat-npu/usr
  --setenv=LD_LIBRARY_PATH=/opt/panopticat-npu/usr/lib
  --setenv=OMP_NUM_THREADS=1
  --setenv=OPENBLAS_NUM_THREADS=1
  /usr/bin/python3 -I -B /opt/probe/pilot.py --local-npu)
exec "${args[@]}"
