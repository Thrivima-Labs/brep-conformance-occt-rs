# brep-conformance-occt-rs

The [brep-conformance](https://github.com/springcraft-ai/brep-conformance) adapter for
[OCCT-Rust](https://github.com/Thrivima-Labs/OCCT-Rust) (`occt-rs`), a pure-Rust port of
Open CASCADE Technology 8.0.2 with additional solid-modelling operations.

## Overview

[`src/main.rs`](src/main.rs) implements `brep_protocol::Kernel` and calls `brep_protocol::serve`
on stdin and stdout. Each supported function answers with one native call of `occt-rs`, strictly
following the suite's
[adapter rule](https://github.com/springcraft-ai/brep-conformance/blob/main/doc/contract.md#what-an-adapter-may-do).
Inputs are passed directly to the kernel without adapter-side validation or retries.

The adapter leaves only the following two protocol functions out of `supports()` (refused as `unsupported`):

- `betti`, `section_area`: omitted from `supports()` for this release.

All 60 other protocol functions (including `slab`, `move_faces`, `interference`, `curvature`,
`raycast`, `fillet_g2`, `fillet_setback`, `fillet_setback_g2`, `fillet_faces`, and `full_round`)
are wired directly to single native `occt-rs` kernel calls.

## Setup

Uses the Rust toolchain pinned in [`rust-toolchain.toml`](rust-toolchain.toml).

## Usage

```bash
cargo build --release --locked
cd ../brep-conformance
cargo build --release -p brep-conformance
target/release/brep-conformance --adapter ../brep-conformance-occt-rs/target/release/occt-rs-adapter \
    --nist nist --out occt-rs.json
```

## Licences

This adapter repository is licensed under either the MIT licence ([LICENSE-MIT](LICENSE-MIT)) or
the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE)), at your option.

[OCCT-Rust](https://github.com/Thrivima-Labs/OCCT-Rust) is a separate work under its own licence
(`LGPL-2.1-only WITH OCCT-exception-1.0`); its repository is the authority on that. Parts of this
adapter follow the structure and protocol mapping of
[brep-conformance-occt](https://github.com/springcraft-ai/brep-conformance-occt)
(MIT OR Apache-2.0).
