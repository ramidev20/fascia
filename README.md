# Fascia

Fascia is an open-source rigging + secondary-motion simulation engine for
game developers. It gives a character rig physics-driven secondary motion
(hair, tails, capes, chains, jiggle) without hand-keying every frame — an
alternative to paid, engine-locked plugins like Dynamic Bone or Magica Cloth.

The simulation core models everything as **particles connected by
constraints**, solved with Verlet integration + Position-Based Dynamics
(PBD). That's deliberately generic: a 1D chain of particles gives you
hair/tail/cape jiggle (this milestone), and the same constraint solver
generalizes to a 2D particle grid for full cloth (planned, see
[Roadmap](#roadmap)) without a rewrite.

## Status: v1 (in progress)

- [x] Particle + Verlet integrator (`core/src/particle.rs`, `core/src/integrator.rs`)
- [x] PBD distance constraint + angular (stiffness/max-angle) constraint (`core/src/constraints.rs`)
- [x] Sphere / capsule / infinite-plane colliders (`core/src/colliders.rs`)
- [x] Chain abstraction tying integration + constraints + collision together, with per-chain tunables (`core/src/chain.rs`)
- [x] Unit tests: no-stretch, no-explode, settles under gravity, recovers rest pose, deterministic given fixed timestep
- [x] Godot 4.x GDExtension binding skeleton (`bindings/godot`)
- [x] Demo Godot project with a jiggling chain (`examples/godot-demo`)
- [x] Standalone native viewer for previewing chains without a game engine (`tools/viewer`)

## Repo structure

```
fascia/
├── core/                  # Engine-agnostic Rust crate: particles, constraints, integrator
├── bindings/
│   └── godot/             # GDExtension binding (godot-rust / gdext)
├── examples/
│   └── godot-demo/        # Godot project with a demo rig + jiggle scene
├── tools/
│   └── viewer/            # Standalone native preview app (winit + wgpu + egui), no engine required
├── docs/
│   └── architecture.md
└── LICENSE                # MIT
```

## Building the core

The simulation core is a plain Rust crate with no engine dependency:

```sh
cargo test -p fascia-core
```

## Building the Godot binding

Requires a Godot 4.2+ project to load the resulting GDExtension.

```sh
cargo build -p fascia-godot
```

Copy (or symlink) the resulting library from `target/debug/` into
`examples/godot-demo/bin/` matching the platform-specific filename declared
in `examples/godot-demo/fascia.gdextension` (e.g. `fascia_godot.dll` on
Windows), then open `examples/godot-demo/` in Godot. The `FasciaChain` node
in `demo.tscn` exposes stiffness, damping, gravity, wind, max angle, and
solver iterations directly in the inspector.

## Running the standalone viewer

No Godot (or any engine) required — this is a small native app for
previewing and tuning chain behavior directly:

```sh
cargo run -p fascia-viewer
```

The default scene is a rigged humanoid — pick Male or Female — with a hair
chain jiggling from its head, animated by clips generated procedurally (see
[`tools/viewer/assets/ATTRIBUTION.md`](tools/viewer/assets/ATTRIBUTION.md):
the source rig ships with a real 60-joint skeleton per character but no
baked animation, so the viewer poses the actual bones itself — real skeletal
skinning, not a rigid-body stand-in).

| Clip | Kind | What it shows |
| --- | --- | --- |
| Idle | gait | Standing, breathing |
| Walk | gait | Heel-to-toe walk |
| Run | gait | Jog with a flight phase |
| Sprint | gait | Chase-speed run: quicker steps, high knees, heels kicked up, pumping arms held near a right angle |
| Crouch Walk | gait | Sneak on deeply bent knees, hunched, hands up in front |
| Jump | action, loops | Dip and arm swing back, drive up onto the toes, flight, toes-first landing that sinks to absorb it |
| Fall | action, loops | In the air: legs pedalling, arms up and wheeling, looking down for the ground |
| Pushed | action, once | Shoved in the chest: stumbles back two steps, sits down hard, ends propped on its hands |

The gaits are **IK-driven**: each foot follows a ground-anchored trajectory
and the hip and knee are solved analytically from it, so feet plant on the
floor without sliding or floating and knees always bend the right way. Hip
height falls out of leg geometry rather than a hand-tuned sine wave, which
is what produces a walk's natural rise and fall. The actions are keyframed
by hand onto the same controls and resolved by the same IK, so their feet
plant the same way. A braced hand is pinned flat on the floor by its own
small arm solve, so it lands right on either character. Switching clips
fades from whatever is on screen rather than cutting; a one-shot holds its
last pose until you pick it again. See [`docs/architecture.md`](docs/architecture.md)
for the details.

The editor-style chrome:

- **Menu bar** — File, View (grid / floor / skeleton / statistics toggles,
  reset camera), Character, Help.
- **Toolbar** — animation transport, Male/Female, camera view presets
  (Front/Side/Top/Persp), and Grid / Floor / Bones overlay toggles.
- **Bottom timeline** — clip tabs, Play/Pause/Stop, speed, and a scrubbable
  time bar.
- **Hierarchy → Inspector** (left dock) — select Body (character + height),
  Hair Chain (shape/dynamics/forces/collision), or Scene (chain physics
  pause, grid) to edit just that item's properties, Unity/Godot-style.
- **Statistics** (right dock) — frame time, FPS, joint and particle counts.
- **Bones overlay** — draws the posed skeleton over the mesh. This is the
  animation equivalent of a debugger: it separates "the limb is bending
  wrong" from "the skin weights are wrong".

A hand-authored keyframe editor (so you can pose and save your own clips,
not just play the built-in procedural ones) is planned next.

Drag to orbit the camera, scroll to zoom. It's built on `winit` + `wgpu` +
`egui` directly (not a game engine) so it stays lightweight and gives full
control over rendering as the tool grows — see
[`docs/architecture.md`](docs/architecture.md) for why.

## How the simulation works

1. **Verlet integration** advances each free particle's position from its
   implicit velocity (current minus previous position) plus acceleration
   from gravity and external forces (wind), with damping to bleed off
   energy over time.
2. **XPBD constraint solving** runs a handful of iterations per substep over:
   - **Distance constraints** — keep adjacent particles a fixed distance
     apart, so the chain doesn't stretch or collapse. Springiness is given
     as a physical *compliance* (the inverse of stiffness) regularised by
     `compliance / dt²`, so a link's real stiffness doesn't drift with the
     solver iteration count or the frame rate the way classic PBD's 0..1
     stiffness does.
   - **Angular constraints** — pull each particle back toward its
     animated rest-pose direction relative to its parent, clamped to a
     max bend angle. This is what gives a chain "stiffness" instead of
     behaving like a limp rope.
3. **Collision resolution** pushes particles back outside sphere, capsule,
   and infinite-plane colliders.

Each frame is split into `substeps`, which converges faster than adding
solver iterations at the same cost and keeps a fast-moving anchor from
stretching the chain. Damping is specified per 60 Hz frame but applied as an
exponential decay over the real timestep, so the settling behaviour is
identical at any frame rate or substep count.

The root particle of a chain is pinned and driven every frame from the
animated skeleton bone it's attached to; every other particle is free and
settles under the forces and constraints above.

See [`docs/architecture.md`](docs/architecture.md) for more detail.

## Roadmap

- **v2** — generalize the 1D chain solver to a 2D particle grid + add
  self-collision → real-time cloth.
- **v3** — Unity and/or Unreal bindings using the same `core` crate.
- **v4** — authoring tools (visual constraint editor, presets for
  hair/tail/cape/cloth).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE).
