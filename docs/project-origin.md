# Project origin and maintenance

## Current project

`edge-infer` is independently maintained by
[goldenfox2025](https://github.com/goldenfox2025). The maintained implementation
is a C++17/CUDA inference library with an independent operator layer, shared
prepared model weights, bounded private sessions, explicit memory ownership,
CUDA Graph decoding, and reproducible validation tools. The maintainer directs
the architecture, implementation, tests, documentation, and project roadmap.

The maintained branch is `master`. The repository was previously named
`LLM_infer`. Its current scope and limitations are documented in the
[README](../README.md), [architecture](architecture.md), and
[roadmap](roadmap.md).

## Historical origin

The repository began with the
[LearningInfiniTensor Rust language-model exercises](https://github.com/LearningInfiniTensor/learning-lm-rs).
Their Rust sources, Cargo manifest, and bundled example model are not part of
the maintained C++/CUDA source tree. The implementation has developed its own
operator, runtime, memory/session, Python boundary, and validation structure.

Git history retains the earlier exercise commits and their authors. The current
repository is published as a standalone project. The earlier GitHub fork is
preserved as the archived
[edge-infer-legacy](https://github.com/goldenfox2025/edge-infer-legacy)
repository, retaining its existing stars, pull request history and downstream
fork relationship. The active repository keeps the `edge-infer` name and
`master` branch. This migration does not erase provenance or transfer another
author's rights.

Independent maintenance does not imply that every implementation technique is
original. Source reuse, research references, SDK interfaces, dependencies and
model checkpoints must retain their applicable attribution and terms.

## Licensing status

The maintained source distribution is licensed under
[GNU GPL version 3](../LICENSE), with identified external source attribution in
[third-party notices](../THIRD_PARTY_NOTICES.md). This preserves compatibility
with the GPL-3.0 PTX helper source identified during the licensing review.
Independent maintenance does not remove applicable third-party license terms.

The historical Rust repository has no license file or Cargo license declaration
in the inspected public `main` snapshot. The license of this maintained
`edge-infer` source distribution does not retroactively relicense those
historical upstream files, model weights, or third-party dependencies. Their
respective rights and terms remain separate. Redistributing an older Git
snapshot requires checking the rights and notices applicable to that snapshot.

The current validation records establish only their stated numerical and device
scope; they are not a statement that the project has completed a licensing audit
or supports every planned model/backend. Attribution is maintained as further
source provenance is identified; this record is not a claim of exhaustive
copyright clearance.
