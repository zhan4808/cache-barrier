#!/bin/bash
# NVIDIA side of attn_peak_bench.py, on one GPU of a Lambda node (user ubuntu, sudo).
#   bash attn_node.sh <tag> [gpu]
# 1) venv with the newest torch + flash-attn-4 (CuTe DSL, no build): 5 sessions, all backends found.
# 2) Hopper only: FA3 built from flash-attention/hopper (forward, hdim 128, bf16 only, to keep the
#    build short) in the same venv, then 5 more sessions restricted to fa3.
# Clocks are left at default (not locked): the point is the sustained clock under each kernel,
# which attn_peak_bench.py logs per row.
set -u
TAG=${1:-node}; G=${2:-0}
cd "$(dirname "$0")"; mkdir -p runs
export CUDA_VISIBLE_DEVICES=$G
. /etc/os-release
if [ ! -f /usr/share/keyrings/cuda-archive-keyring.gpg ]; then
  wget -q -O /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID/./}/x86_64/cuda-keyring_1.1-1_all.deb \
    && sudo dpkg -i /tmp/cuda-keyring.deb >/dev/null && sudo apt-get update -qq >/dev/null 2>&1
fi
[ -d avenv ] || { python3 -m venv avenv; ./avenv/bin/pip -q install -U pip; ./avenv/bin/pip -q install torch triton numpy; }
PY=./avenv/bin/python
if ! $PY -c "import torch; torch.cuda.init()" 2>/dev/null; then
  CU=$($PY -c "import torch; print(torch.version.cuda.replace('.', '-'))")
  sudo apt-get install -y -qq cuda-compat-$CU >/dev/null 2>&1
  export LD_LIBRARY_PATH=/usr/local/cuda-${CU/-/.}/compat:${LD_LIBRARY_PATH:-}
fi
./avenv/bin/pip -q install --pre flash-attn-4 2>&1 | tail -2   # 4.x is pre-release only on PyPI
CC=$($PY -c "import torch;print(''.join(map(str,torch.cuda.get_device_capability())))")
STACK=$($PY -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda)")
FA4=$(./avenv/bin/pip show flash-attn-4 2>/dev/null | awk '/^Version/{print $2}')
DRV=$(nvidia-smi -i $G --query-gpu=driver_version --format=csv,noheader)
echo "$STACK fa4 ${FA4:-none} driver $DRV sm$CC" | tee runs/attn_${TAG}_stack.txt
# FA3_ONLY=1: skip the FA4/SDPA sessions, sustain and E2 (rerun of the FA3 part alone).
# WAIT_FILE/WAIT_MARK: build FA3 now but start its GPU sessions only once WAIT_FILE contains WAIT_MARK.
[ -z "${FA3_ONLY:-}" ] && for i in 1 2 3 4 5; do
  $PY attn_peak_bench.py --note "${IMG:-lambda-stack-24-04}; $STACK; flash-attn-4 ${FA4:-none}; driver $DRV" \
      --out runs/attn_${TAG}_$i.json > runs/attn_${TAG}_$i.log 2>&1
done

if [ "$CC" = "90" ]; then
  CUV=$($PY -c "import torch;print(torch.version.cuda)")
  if [ ! -x /usr/local/cuda-$CUV/bin/nvcc ]; then
    sudo apt-get install -y -qq cuda-nvcc-${CUV/./-} cuda-cudart-dev-${CUV/./-} cuda-crt-${CUV/./-} \
         libcublas-dev-${CUV/./-} libcusparse-dev-${CUV/./-} libcusolver-dev-${CUV/./-} cuda-profiler-api-${CUV/./-} >/dev/null 2>&1 \
      || sudo apt-get install -y -qq cuda-toolkit-${CUV/./-} >/dev/null 2>&1
  fi
  [ -d flash-attention ] || git clone -q --depth 1 https://github.com/Dao-AILab/flash-attention
  FA3SHA=$(git -C flash-attention rev-parse --short HEAD)
  ( cd flash-attention/hopper && env CUDA_HOME=/usr/local/cuda-$CUV PATH=/usr/local/cuda-$CUV/bin:$PATH MAX_JOBS=$(nproc) \
      FLASH_ATTENTION_DISABLE_BACKWARD=TRUE FLASH_ATTENTION_DISABLE_FP16=TRUE FLASH_ATTENTION_DISABLE_FP8=TRUE \
      FLASH_ATTENTION_DISABLE_HDIM64=TRUE FLASH_ATTENTION_DISABLE_HDIM96=TRUE FLASH_ATTENTION_DISABLE_HDIM192=TRUE \
      FLASH_ATTENTION_DISABLE_HDIM256=TRUE FLASH_ATTENTION_DISABLE_SPLIT=TRUE FLASH_ATTENTION_DISABLE_PAGEDKV=TRUE \
      FLASH_ATTENTION_DISABLE_APPENDKV=TRUE FLASH_ATTENTION_DISABLE_LOCAL=TRUE FLASH_ATTENTION_DISABLE_SOFTCAP=TRUE \
      FLASH_ATTENTION_DISABLE_PACKGQA=TRUE FLASH_ATTENTION_DISABLE_SM80=TRUE \
      ../../avenv/bin/pip install --no-build-isolation -v . ) > runs/attn_${TAG}_fa3_build.log 2>&1
  if [ -n "${WAIT_FILE:-}" ]; then while ! grep -q "$WAIT_MARK" "$WAIT_FILE" 2>/dev/null; do sleep 30; done; fi
  if $PY -c "import flash_attn_interface" 2>/dev/null; then
    for i in 1 2 3 4 5; do
      ATTN_BACKENDS=fa3 $PY attn_peak_bench.py --note "${IMG:-lambda-stack-24-04}; $STACK; FA3 flash-attention/hopper @$FA3SHA (fwd, hdim128, bf16 build); driver $DRV" \
          --out runs/attn_${TAG}_fa3_$i.json > runs/attn_${TAG}_fa3_$i.log 2>&1
    done
  else
    echo "FA3 build failed, see runs/attn_${TAG}_fa3_build.log"
  fi
fi
[ -n "${FA3_ONLY:-}" ] && { echo FA3_DONE; exit 0; }
for i in 1 2 3; do $PY sustain_clock.py --out runs/${TAG}_sustain_$i.json > runs/${TAG}_sustain_$i.log 2>&1; done
echo ATTN_DONE
# E2 with a long timing window and pure-read bandwidth (e2_long.py), 3 processes, same venv
for i in 1 2 3; do $PY e2_long.py --out runs/${TAG}_e2long_$i.json > runs/${TAG}_e2long_$i.log 2>&1; done
echo E2LONG_DONE
