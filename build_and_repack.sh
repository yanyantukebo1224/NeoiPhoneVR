#!/bin/bash
set -euo pipefail

# Get ALVR and its nested dependencies.
git submodule update --init --recursive

# Ensure the Rust toolchain is available in this shell.
if ! command -v rustc >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 https://sh.rustup.rs -sSf | sh -s -- -y
    # shellcheck disable=SC1091
    source "$HOME/.cargo/env"
fi

if ! command -v cbindgen >/dev/null 2>&1; then
    cargo install cbindgen --locked
fi

rustup target add aarch64-apple-ios

cargo build \
    --manifest-path ALVR/Cargo.toml \
    --target aarch64-apple-ios \
    -p alvr_client_core \
    --profile distribution

(
    cd ALVR/alvr/client_core
    cbindgen --config cbindgen.toml --crate alvr_client_core --output ../../alvr_client_core.h
)

./repack_alvr_client.sh

# The generated XCFramework is retained for the following Xcode build.
cargo clean --manifest-path ALVR/Cargo.toml
rm -f ALVR/alvr_client_core.h
