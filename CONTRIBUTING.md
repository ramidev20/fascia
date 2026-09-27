# Contributing to Fascia

Thanks for considering a contribution.

## Getting set up

You'll need a Rust toolchain (stable, via [rustup](https://rustup.rs)) for
everything, plus Godot 4.2+ if you're touching `bindings/godot` or
`examples/godot-demo`.

```sh
cargo test -p fascia-core       # run the simulation core's test suite
cargo build -p fascia-godot     # build the Godot GDExtension binding
cargo run -p fascia-viewer      # try changes live without opening Godot
```

## Where things live

- `core/` — the engine-agnostic simulation (particles, constraints,
  integrator, colliders, chain assembly). Most correctness-critical
  changes belong here, and should come with unit tests.
- `bindings/godot/` — the Godot adapter. Should stay a thin translation
  layer; simulation logic doesn't belong here.
- `examples/godot-demo/` — a Godot project for manually verifying changes
  look right in the editor.
- `tools/viewer/` — the standalone native preview app. Like the Godot
  binding, should stay a thin adapter (render + UI only); simulation logic
  belongs in `core`.

## Guidelines

- Keep `core` free of any engine-specific dependency. It's meant to
  eventually back Unity/Unreal bindings too.
- New constraints or colliders should come with unit tests proving they
  converge (don't oscillate or diverge) and don't move pinned particles.
- Run `cargo fmt` and `cargo clippy` before opening a PR.
- Prefer small, focused PRs — a new constraint type, a new collider, a bug
  fix, etc., rather than bundling unrelated changes.

## Reporting bugs / proposing features

Open a GitHub issue describing the problem or proposal. For simulation
bugs, a minimal reproduction (chain parameters + initial pose) is
extremely helpful.
