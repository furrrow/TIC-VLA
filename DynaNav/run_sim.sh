#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${1:-${SCRIPT_DIR}/configs/benchmark_single.yaml}"
shift || true

if [[ "${CONFIG}" != /* ]]; then
  CONFIG="$(cd "$(dirname "${CONFIG}")" && pwd)/$(basename "${CONFIG}")"
fi

cd "${SCRIPT_DIR}/.."
source .env.testing
case ":${LD_LIBRARY_PATH:-}:" in
  *":${ISAAC_ROS_LIB_DIR}:"*) ;;
  *) export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${ISAAC_ROS_LIB_DIR}" ;;
esac
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

cd "${TICVLA_DYNANAV_ROOT}"
echo "Launching Isaac Sim with CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
exec "${ISAAC_SIM_PYTHON}" benchmark.py -c "${CONFIG}" --method ticvla_ros "$@"
