# Fascia

An open-source character animation tool with an AI-native workflow, built
on `winit` + `wgpu` + `egui`.

## Requirements

- **Rust** (stable), installed with [rustup](https://rustup.rs).
- **A C/C++ linker** for your platform (see below).
- **A GPU driver with Vulkan, Metal or DirectX 12 support.**

### Windows

Install the Visual Studio C++ build tools, then Rust, then open a new
terminal so `cargo` is on your `PATH`:

```powershell
winget install --id Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
winget install --id Rustlang.Rustup
```

Or download [rustup-init.exe](https://rustup.rs) and accept its offer to
install the build tools.

### macOS

```sh
xcode-select --install
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

### Linux

Install Rust, plus the windowing and GPU development packages. On
Debian/Ubuntu:

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
sudo apt-get install -y build-essential libxkbcommon-dev libwayland-dev \
  libx11-dev libxrandr-dev libxi-dev libgl1-mesa-dev libvulkan-dev
```

Check the install with `cargo --version`.

## Install

```sh
git clone https://github.com/fascia-engine/fascia.git
cd fascia
```

## Run

```sh
cargo run -p fascia-viewer --release
```

The first build takes a few minutes. Later runs start straight away.

## Build a binary

```sh
cargo build -p fascia-viewer --release
```

The executable is written to `target/release/fascia-viewer` (with `.exe` on
Windows).

## Test

```sh
cargo test --workspace --release
```

## Repo structure

```
fascia/
├── ai/                    # AI layer: tool API, model providers, sign-in, agent loop
├── tools/
│   └── viewer/            # The app: viewer + keyframe editor
└── docs/
    └── architecture.md    # How it all fits together
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
