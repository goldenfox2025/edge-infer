# Third-party notices

The maintained `edge-infer` source distribution is licensed under GNU GPL
version 3; see [LICENSE](LICENSE). This license does not change the terms of
external dependencies, SDKs, historical upstream snapshots or model checkpoints.

## CUDA-Learn-Notes PTX helpers

`operators/src/cuda/kernels/ptx_common.h` contains PTX macro and shared-memory
swizzle helper code matching portions of
[DefTruth/CUDA-Learn-Notes](https://github.com/DefTruth/CUDA-Learn-Notes),
maintained by DefTruth and contributors. Credit for those portions is retained
here. `edge-infer` has adapted the helper set, including its BF16 MMA composition.
This notice does not attribute the entire runtime or operator library to that
project.

The inspected reference is
[`kernels/hgemm/mma/swizzle/hgemm_mma_stage_tn_swizzle_x4.cu`](https://github.com/DefTruth/CUDA-Learn-Notes/blob/d2fb4dfa5a690677c2b39d6c95291287a1314c5c/kernels/hgemm/mma/swizzle/hgemm_mma_stage_tn_swizzle_x4.cu)
at commit `d2fb4dfa5a690677c2b39d6c95291287a1314c5c`. Its
[GPL version 3 license](https://github.com/DefTruth/CUDA-Learn-Notes/blob/d2fb4dfa5a690677c2b39d6c95291287a1314c5c/LICENSE)
is included verbatim as this distribution's [LICENSE](LICENSE). The license
document's Free Software Foundation copyright refers to that document; it does
not identify the authors of the CUDA helper code.

## Early Rust exercise history

The repository began with
[LearningInfiniTensor/learning-lm-rs](https://github.com/LearningInfiniTensor/learning-lm-rs).
The earlier authors and commits remain in Git history. Their Rust source tree,
Cargo manifest and bundled model are not included in the maintained C++/CUDA
source tree. The inspected upstream snapshot has no declared project license;
this distribution does not grant new rights over those historical files.

## External dependencies and model assets

CUDA, cuBLAS, cuRAND, PyTorch, Transformers, NumPy, safetensors, pybind11 and
optional development dependencies retain their respective licenses and terms.
They are installed separately rather than relicensed by this repository.
Pretrained model weights, tokenizers and checkpoint configurations remain subject
to the corresponding model publisher's terms. No model-weight license is granted
by the `edge-infer` source license.

Links to research and implementations in the documentation distinguish reference
material from implemented support. They do not imply upstream endorsement or
that a complete external project has been bundled.
