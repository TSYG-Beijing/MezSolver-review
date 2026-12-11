#!/usr/bin/env bash
# Run once per Pod with the same fresh HYPERTRAIN_RUN_ID and a shared campaign directory.
set -euo pipefail
die() { echo "hypertrain: $*" >&2; exit 2; }

[[ $# == 0 ]] || die "Use environment variables; this entry runs check followed by all three stages."
[[ -z ${LOCAL_RANK+x} && -z ${TORCHELASTIC_RUN_ID:-} ]] \
    || die "Launch once per Pod, outside torchrun."
export PYTHONDONTWRITEBYTECODE=1
id=${HYPERTRAIN_RUN_ID:-r08-s3-e749-1211a}
[[ $id == r08-s3-e749-1211a ]] || die "Unexpected Stage3 run ID."
[[ $id =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}$ ]] || die "Set a fresh HYPERTRAIN_RUN_ID shared by both Pods."

port=${HYPERTRAIN_PORT:-${master_port:-${MASTER_PORT:-29500}}}
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] && (( port + 15 <= 65535 )) || die "Reserve 16 consecutive TCP ports from MASTER_PORT."
timeout=${HYPERTRAIN_JOIN_TIMEOUT:-300}
[[ $timeout =~ ^[1-9][0-9]{0,5}$ ]] || die "HYPERTRAIN_JOIN_TIMEOUT must be positive seconds."

recipe=$(cd -- "$(dirname -- "$0")" && pwd)
campaign=$(cd -- "$recipe/../.." && pwd)
source "$campaign/runtime/environment.sh"
base="$campaign/runs/hypertrain"
export OUTPUT_DIR="$base/$id"
pod=$(hostname)
[[ $pod =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]{0,252}$ ]] || die "Cannot identify this Pod."
# Both Pods elect from the same shared volume, regardless of platform rank hints.
# A repeated process on one Pod cannot consume the slot for the second Pod.
claims="$base/.launches"
mkdir -p -- "$claims/$id.pods"
[[ ! -e "$claims/$id.1" ]] || die "Run ID $id already has two reservations; use a new ID."
mkdir -- "$claims/$id.pods/$pod" || die "This Pod already entered run $id."
if mkdir -- "$claims/$id.0" 2>/dev/null; then
    rank=0
    mkdir -- "$OUTPUT_DIR" || die "Output directory already exists: $OUTPUT_DIR"
else
    [[ -d "$claims/$id.0" ]] || die "Cannot reserve rank 0."
    rank=1
    mkdir -- "$claims/$id.1" || die "Rank 1 is already reserved; use a new run ID."
fi
mine="$claims/$id.$rank"
peer="$claims/$id.$((1-rank))"
addr=peer
if (( rank == 0 )); then
    # Prefer the Kubernetes Pod IP, then a bound hostname or default-route IP.
    addr=$("$PYTHON" - <<'PY'
import ipaddress, os, socket
choices = [os.environ.get("POD_IP")]
try:
    choices.extend(x[4][0] for x in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
except OSError:
    pass
try:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
        route.connect(("192.0.2.1", 9))  # Local route lookup; no data sent.
        choices.append(route.getsockname()[0])
except OSError:
    pass
for candidate in choices:
    try:
        ip = ipaddress.IPv4Address(candidate)
        if ip.is_loopback or ip.is_unspecified or ip.is_multicast or ip.is_link_local:
            continue
        with socket.socket() as probe:
            probe.bind((str(ip), 0))
        print(ip)
        break
    except (ValueError, OSError):
        continue
else:
    raise SystemExit("Cannot find a non-loopback IPv4 address bound to this Pod.")
PY
)
fi
hello_tmp=$(mktemp -- "$mine/.hello.XXXXXXXXXXXXXXXXXXXXXXXX")
token=${hello_tmp##*/}
printf '%s\n' "$token" "$pod" "$addr" "$port" > "$hello_tmp"
mv -- "$hello_tmp" "$mine/hello"
deadline=$((SECONDS + timeout))
wait_for() {
    while [[ ! -f $1 ]]; do
        (( SECONDS < deadline )) || die "Timed out waiting for $1; resubmit both Pods with a new ID."
        sleep 1
    done
}
wait_for "$peer/hello"
mapfile -t hello < "$peer/hello"
[[ ${#hello[@]} == 4 && ${hello[1]} != "$pod" ]] || die "Expected a different Pod."
if (( rank == 1 )); then
    addr=${hello[2]} port=${hello[3]}
    [[ $addr =~ ^[0-9.]+$ && $port =~ ^[1-9][0-9]{0,4}$ ]] && (( port + 15 <= 65535 )) || die "Invalid leader endpoint."
fi
printf '%s\n' "${hello[0]}" > "$mine/ack.tmp"
mv -- "$mine/ack.tmp" "$mine/ack"
wait_for "$peer/ack"
[[ $(<"$peer/ack") == "$token" ]] || die "Stale peer reservation; use a new run ID."

unset RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK
export NNODES=2 GPUS=8 NODE_RANK=$rank MASTER_ADDR=$addr
echo "HyperTrain $id, node $rank on $pod, master $addr:$port, output $OUTPUT_DIR"
MASTER_PORT=$port bash "$recipe/train_vehicle.sh" check
printf '%s\n' "$token" > "$mine/checked.tmp"
mv -- "$mine/checked.tmp" "$mine/checked"
deadline=$((SECONDS + timeout))
wait_for "$peer/checked"
[[ $(<"$peer/checked") == "${hello[0]}" ]] || die "Mismatched peer check result."
export MASTER_PORT=$((port + 2))
exec bash "$recipe/train_vehicle.sh" joint
