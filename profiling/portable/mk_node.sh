#!/bin/bash
# Open megakernels next to decode_floor_bench.py's E4/E5 on the same node (Lambda, ubuntu, sudo).
#   bash mk_node.sh <tag> <H100|B200> [wait_file wait_marker]
# 1) HazyResearch/Megakernels low-latency Llama-3.2-1B (batch 1): mode=mk and mode=torch, 3 runs each.
# 2) Mirage Persistent Kernel (mpk branch): Qwen3-0.6B, the smallest model MPK supports
#    (Llama-3.2-1B fails an assertion at the branch head), MPK and its PyTorch baseline.
# 3) decode_floor_bench.py --only llama and --only pdl --pdl in avenv, so E4/E5 sit on the same node.
# Builds run first (CPU only); GPU work waits until <wait_file> contains <wait_marker>, if given.
# Both megakernels need nvcc 12.8: a CUDA 13 nvcc gives garbage tokens on Megakernels (issue #9).
set -u
TAG=${1:-node}; GPU=${2:-H100}; WF=${3:-}; WM=${4:-}
cd "$(dirname "$0")"; P=$PWD; O=$P/runs/megakernel; mkdir -p $O
. /etc/os-release
if [ ! -f /usr/share/keyrings/cuda-archive-keyring.gpg ]; then
  wget -q -O /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID/./}/x86_64/cuda-keyring_1.1-1_all.deb \
    && sudo dpkg -i /tmp/cuda-keyring.deb >/dev/null && sudo apt-get update -qq >/dev/null 2>&1
fi
for i in 1 2 3 4 5 6; do sudo apt-get install -y -qq cuda-toolkit-12-8 python3.12-dev python3.12-venv >/dev/null 2>&1 && break; sleep 20; done
export PATH=/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}
nvcc --version | tail -1 > $O/${TAG}_nvcc.txt

# ---- builds ----
cd ~
[ -d Megakernels ] || { git clone -q https://github.com/HazyResearch/Megakernels && git -C Megakernels submodule update -q --init --recursive; }
[ -d mkv ] || { python3.12 -m venv mkv; ./mkv/bin/pip -q install uv;
  ./mkv/bin/uv pip -q install --python ./mkv/bin/python torch --index-url https://download.pytorch.org/whl/cu128;
  ( cd Megakernels && ~/mkv/bin/uv pip -q install --python ~/mkv/bin/python -e . ); }
export THUNDERKITTENS_ROOT=~/Megakernels/ThunderKittens MEGAKERNELS_ROOT=~/Megakernels PYTHON_VERSION=3.12 GPU=$GPU
( . ~/mkv/bin/activate && make -C ~/Megakernels/demos/low-latency-llama ) > $O/${TAG}_hazy_build.log 2>&1 || echo "hazy build failed" >> $O/${TAG}_hazy_build.log
# without python3-config (some containers) the Makefile leaves off the extension suffix; add it
LL=~/Megakernels/demos/low-latency-llama
[ -f $LL/mk_llama ] && cp $LL/mk_llama $LL/mk_llama$(~/mkv/bin/python -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")
HAZY_SHA=$(git -C ~/Megakernels rev-parse --short HEAD)

[ -d mirage ] || git clone -q --recursive --branch mpk https://github.com/mirage-project/mirage
[ -d mpkv ] || { python3.12 -m venv mpkv; ./mpkv/bin/pip -q install -U pip;
  ./mpkv/bin/pip -q install torch --index-url https://download.pytorch.org/whl/cu128; }
command -v cargo >/dev/null || [ -f ~/.cargo/env ] || curl -sSf https://sh.rustup.rs | sh -s -- -y -q >/dev/null 2>&1
[ -f ~/.cargo/env ] && . ~/.cargo/env
# PYO3_PYTHON: on the RunPod B200 container pyo3-build-config otherwise ran a Python without its stdlib (untested fix)
( cd mirage && PYO3_PYTHON=~/mpkv/bin/python VIRTUAL_ENV=~/mpkv PATH=~/mpkv/bin:$PATH ~/mpkv/bin/pip install -e . -v ) > $O/${TAG}_mpk_build.log 2>&1 || echo "mpk build failed" >> $O/${TAG}_mpk_build.log
MPK_SHA=$(git -C ~/mirage rev-parse --short HEAD)
echo "hazy $HAZY_SHA mpk $MPK_SHA $(cat $O/${TAG}_nvcc.txt) torch-cu128 $(~/mkv/bin/python -c 'import torch;print(torch.__version__)' 2>/dev/null)" > $O/${TAG}_versions.txt

# ---- wait for the GPU ----
if [ -n "$WF" ]; then while ! grep -q "$WM" "$WF" 2>/dev/null; do sleep 30; done; fi
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw --format=csv -lms 500 > $O/clocks_${TAG}.csv &
LOG=$!

# ---- 1) Hazy megakernel, Llama-3.2-1B, batch 1 ----
M=unsloth/Llama-3.2-1B-Instruct
cd ~/Megakernels
for mode in mk torch; do
  for i in 1 2 3; do
    ~/mkv/bin/python megakernels/scripts/generate.py mode=$mode model=$M prompt="tell me a funny joke about cookies" ntok=256 \
      > $O/${TAG}_hazy_${mode}_$i.log 2>&1
  done
done

# ---- 2) MPK, Qwen3-0.6B ----
cd ~/mirage; export MIRAGE_HOME=~/mirage
Q=Qwen/Qwen3-0.6B
DEMO=demo/qwen3/demo.py; [ "$GPU" = H100 ] && [ -f demo/qwen3/demo_hopper.py ] && DEMO_H=demo/qwen3/demo_hopper.py || DEMO_H=""
~/mpkv/bin/python tests/ci-tests/run_batch_perf.py --model $Q --max-num-batched-requests 1 --ignore-eos > $O/${TAG}_mpk_batchperf.log 2>&1
for i in 1 2 3; do ~/mpkv/bin/python $DEMO --model $Q --use-mirage --ignore-eos > $O/${TAG}_mpk_demo_mk_$i.log 2>&1; done
[ -n "$DEMO_H" ] && ! grep -q "per-token latency" $O/${TAG}_mpk_demo_mk_1.log && \
  for i in 1 2 3; do ~/mpkv/bin/python $DEMO_H --model $Q --use-mirage --ignore-eos > $O/${TAG}_mpk_hopper_mk_$i.log 2>&1; done
for i in 1 2 3; do ~/mpkv/bin/python $DEMO --model $Q > $O/${TAG}_mpk_demo_torch_$i.log 2>&1; done
cp -r outputs $O/${TAG}_mpk_outputs 2>/dev/null

# ---- 3) E4 and E5 from decode_floor_bench.py on this node ----
cd $P
if [ -x ./avenv/bin/python ]; then PYB=./avenv/bin/python; else
  [ -d venv ] || { python3 -m venv venv; ./venv/bin/pip -q install -U pip; ./venv/bin/pip -q install torch==2.15.0 triton numpy; }; PYB=./venv/bin/python; fi
for i in 1 2 3; do
  $PYB decode_floor_bench.py --only llama --out $O/${TAG}_e4_samenode_$i.json > $O/${TAG}_e4_samenode_$i.log 2>&1
  $PYB decode_floor_bench.py --only pdl --pdl --out $O/${TAG}_e5_samenode_$i.json > $O/${TAG}_e5_samenode_$i.log 2>&1
done
kill $LOG
echo MK_DONE
