<!-- vendor/dcgm/README.md -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: 2026 The smtop authors -->

# Vendored DCGM headers

The `.h` files in this directory (`dcgm_agent.h`, `dcgm_api_export.h`, `dcgm_fields.h` and `dcgm_structs.h`) come unmodified from `dcgmlib/` in [`NVIDIA/DCGM`](https://github.com/NVIDIA/DCGM):

- Repository: `https://github.com/NVIDIA/DCGM`
- Tag: `v4.5.2`
- Commit: `0869351a7d89ff24e68c93b92a50d981cea15580`
- License: `Apache-2.0` (Copyright (c) 2025-2026, NVIDIA CORPORATION)

Do not edit the header files. Regenerate the Rust bindings in `src/source/dcgm/sys.rs` from them with `cargo xtask bindgen`.
