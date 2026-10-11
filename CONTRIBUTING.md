# Contributing to Fascia

Thanks for considering a contribution.

## Getting set up

You'll need a Rust toolchain (stable, via [rustup](https://rustup.rs)).

```sh
cargo run -p fascia-viewer --release   # the app
cargo test --workspace                 # every test
```

## Where things live

- `ai/` — the model-agnostic AI layer: the tool catalogue and its
  validation, the animation plan language, provider adapters, OpenRouter
  sign-in, and the agent loop. It knows nothing about rendering; a new
  tool or plan action starts here.
- `tools/viewer/` — the app. Character loading and skinning, the built-in
  procedural clips, the keyframe editor, the viewport, the editor UI, and
  the AI host that applies tool calls to the scene. See
  [`docs/architecture.md`](docs/architecture.md) for a module-by-module tour.

## Guidelines

- Posing changes should come with tests in the style of `editor.rs`'s:
  measure joint positions, don't eyeball them.
- A new plan action needs its type in `ai/src/plan.rs` and its motion in
  `tools/viewer/src/planner.rs`, and should pass `evaluate.rs`'s checks
  (see the planner's tests).
- New UI text may only use symbols egui's bundled fonts can draw; the
  `every_symbol_in_the_ui_is_in_the_bundled_fonts` test enforces it.
- Run `cargo fmt` and `cargo clippy --workspace --all-targets -- -D warnings`
  before opening a PR.
- Prefer small, focused PRs.

## Reporting bugs / proposing features

Open a GitHub issue describing the problem or proposal. For posing bugs, the
clip's JSON file (from your settings folder's `clips/`) is extremely helpful.
