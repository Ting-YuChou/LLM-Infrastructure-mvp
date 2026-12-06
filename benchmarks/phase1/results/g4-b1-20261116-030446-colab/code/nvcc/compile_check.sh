#!/usr/bin/env bash
# nvcc -c every kernels/csrc/*.cu for sm_80 (ARCH=120 for sm_120; EXTRA=extra nvcc flags, e.g.
# -DNANO_MAX_SMEM_BYTES=101376 as cuda_ext.py passes on a 99 KB device) with torch.utils.cpp_extension's flags.
# Prints spills; REGS=<regex on the mangled name, e.g. tiled or Li4ELi128ELi128E> also lists registers and
# spill bytes (stores+loads) per matching kernel:
#   docker run --rm -e REGS=tiled -v "$PWD":/repo:ro nano-nvcc
# PTX=1 instead prints a hash of each kernel's PTX (no line info) and of the rest of the file: two
# source trees whose lists are equal build the same device code for that ARCH and EXTRA. To show an
# edit left the A100's kernels alone, compare the tree before it (git archive into a directory,
# mounted as /repo with this script from the working tree) against the working tree:
#   docker run --rm -e PTX=1 -v "$PWD":/repo:ro --entrypoint bash nano-nvcc /repo/benchmarks/phase1/nvcc/compile_check.sh
set -uo pipefail
NVCC=$(ls -d /usr/local/cuda-*/bin/nvcc | head -1)
TORCH=$(python3 -c "import os, torch; print(os.path.dirname(torch.__file__))" 2>/dev/null)
PYINC=$(python3 -c "import sysconfig; print(sysconfig.get_paths()['include'])" 2>/dev/null)
# The CPU wheel ships c10/cuda's headers but not this generated one.
STUB=/tmp/stub
mkdir -p "${STUB}/c10/cuda/impl"
echo '#define C10_CUDA_BUILD_SHARED_LIBS' > "${STUB}/c10/cuda/impl/cuda_cmake_macros.h"
rc=0
for src in /repo/src/serving/nano_vllm/kernels/csrc/*.cu; do
  name=$(basename "${src}" .cu)
  if [[ "${PTX:-0}" == 1 ]]; then
    if "${NVCC}" -ptx "${src}" -o "/tmp/${name}.ptx" -std=c++17 -O3 --use_fast_math \
        -gencode=arch=compute_${ARCH:-80},code=sm_${ARCH:-80} ${EXTRA:-} \
        -DTORCH_EXTENSION_NAME="nano_vllm_${name}" -DTORCH_API_INCLUDE_EXTENSION_H \
        -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
        -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr \
        -isystem "${STUB}" -isystem "${TORCH}/include" -isystem "${TORCH}/include/torch/csrc/api/include" \
        -isystem "${PYINC}" 2> "/tmp/${name}.log"; then
      python3 - "/tmp/${name}.ptx" "${name}" <<'PY'
import hashlib, re, sys
text = open(sys.argv[1]).read()
chunks = re.split(r"(?m)^(?=(?:\.(?:visible|weak) )?\.entry )", text)
digest = lambda chunk: hashlib.sha256(chunk.encode()).hexdigest()[:16]
print(digest(chunks[0]), f"{sys.argv[2]}.cu <outside the kernels>")
for chunk in sorted(chunks[1:], key=lambda c: c.split("(", 1)[0]):
    print(digest(chunk), re.match(r"(?:\.(?:visible|weak) )?\.entry (\S+?)\(", chunk).group(1))
PY
    else
      echo "FAIL ${name}.cu"; grep -E "error|warning" "/tmp/${name}.log" | head -30; rc=1
    fi
    continue
  fi
  if "${NVCC}" -c "${src}" -o "/tmp/${name}.o" -std=c++17 -O3 --use_fast_math -lineinfo \
      -gencode=arch=compute_${ARCH:-80},code=sm_${ARCH:-80} ${EXTRA:-} --compiler-options '-fPIC' \
      -DTORCH_EXTENSION_NAME="nano_vllm_${name}" -DTORCH_API_INCLUDE_EXTENSION_H \
      -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
      -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr \
      -isystem "${STUB}" -isystem "${TORCH}/include" -isystem "${TORCH}/include/torch/csrc/api/include" -isystem "${PYINC}" \
      -Xptxas -v 2> "/tmp/${name}.log"; then
    echo "OK   ${name}.cu"
    grep -E "registers|spill" "/tmp/${name}.log" | grep -E "spill stores [1-9]|bytes spill" | grep -v " 0 bytes spill stores, 0 bytes spill loads" | head -5
    # Registers and spill bytes per entry of the kernels named in REGS (a grep -E pattern, e.g. tiled).
    if [[ -n "${REGS:-}" ]]; then
      awk '/Compiling entry function/ {match($0, /_Z[^'"'"']*/); name = substr($0, RSTART, RLENGTH)}
           /spill stores/ {spill = $5 "+" $9}
           /Used [0-9]+ registers/ {for (i = 1; i <= NF; ++i) if ($i == "Used") regs = $(i + 1); print regs, spill, name}' \
        "/tmp/${name}.log" | grep -E "${REGS}" | { command -v c++filt > /dev/null && c++filt || cat; } | sort -u
    fi
  else
    echo "FAIL ${name}.cu"; grep -E "error|warning" "/tmp/${name}.log" | head -30; rc=1
  fi
done
exit "${rc}"
