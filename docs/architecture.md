# Architecture

## Design goal

Build the constraint solver generically — particles + constraints, not
"bone chain" as a hardcoded concept — so v1 (1D hair/tail/cape chains) and
v2 (2D cloth grids) share the same solver instead of requiring a rewrite.

## Crate layout

- **`core` (`fascia-core`)** — engine-agnostic. No knowledge of Godot,
  Unity, or any renderer. Depends only on `glam` for vector math. This is
  the crate that will eventually get a v2 cloth grid and v3 Unity/Unreal
  bindings without changes to its public API beyond additions.
- **`bindings/godot` (`fascia-godot`)** — a thin adapter crate. Converts
  between `glam::Vec3` and Godot's `Vector3`, drives a `fascia_core::Chain`
  from `_physics_process`, and exposes chain parameters as `#[export]`
  fields so they're tunable from the Godot inspector. Contains no physics
  logic of its own.
- **`tools/viewer` (`fascia-viewer`)** — a standalone native preview app,
  with no engine dependency at all. Built directly on `winit` (window +
  input) and `wgpu` (rendering) rather than a framework like Bevy or
  macroquad, so the render loop and app structure aren't constrained by
  someone else's engine opinions as this tool grows (multi-chain scenes,
  mesh preview, gizmo editing, etc. later). `egui` (via `egui-wgpu`) draws
  the parameter panel directly into the same wgpu render pass as the 3D
  scene. Like the Godot binding, it contains no physics logic — it builds a
  `fascia_core::Chain` from the panel's parameters, steps it on a fixed
  timestep, and converts particle positions into instanced sphere +
  line-list draw calls each frame.

  The default scene loads two real rigged characters
  (`assets/rigged_figures.glb`: male and female, 60 joints each, no baked
  animation clips — see `assets/ATTRIBUTION.md`) and drives them with actual
  GPU vertex skinning:

  - **`skeleton.rs`** builds a `Skeleton` from a glTF skin: per-joint bind
    transform, parent index, and inverse bind matrix, rooted at the skin's
    own root joint (the source file's wrapper/armature nodes — axis
    correction, a per-character world offset — are deliberately not
    represented, so a `Skeleton` is self-contained and placeable anywhere).
    `Skeleton::world_transforms` accepts a *world-space* extra rotation per
    joint — "rotate this joint this much about a world axis" rather than
    "in the bone's own arbitrarily-rolled local axes" — which is what makes
    procedural posing tractable without first reverse-engineering each
    bone's individual bind-rotation convention.
  - **`skinned_mesh.rs`** loads a mesh's `JOINTS_0`/`WEIGHTS_0` vertex
    attributes alongside its skeleton; `skinned.wgsl` does the actual linear
    blend skinning in the vertex shader, reading per-joint skinning matrices
    from a storage buffer `main.rs` rewrites every frame.
  - **`rig.rs`** binds a skeleton into something animatable: it resolves
    bones by name prefix, measures limb lengths, and derives the character's
    anatomical frame (`right` from hip to hip, `up` from the standing leg,
    `forward` from ankle to toes) from the bind pose. Nothing is assumed
    about the file's orientation — an earlier version guessed that limbs
    swing about world X and produced a visibly wrong gait. It also owns the
    analytic two-bone IK solver (law of cosines), whose bend direction is
    derived rather than hand-signed: rotating about `direction × pole` is
    provably toward the pole, so knees and elbows can't bend backwards.
  - **`pose.rs`** is the "animator": since the source rig has zero baked
    clips, the gaits (Idle, Walk, Run, Sprint, Crouch Walk) are generated
    procedurally. The legs are *not* swung with sine waves — each foot
    follows a ground-anchored trajectory (planted and sweeping backward
    through stance, arcing forward through swing) and the hip and knee are
    solved by IK to land on it, so feet can't slide or float. Hip height is
    likewise derived: it's the highest the *planted* legs can reach, which
    produces the stride's natural rise and fall for free (the crouch walk
    just caps that reach far lower). Torso, arms and head are layered on
    top as forward kinematics.

    Every clip first produces a `Frame` — pelvis offset and turn, ankle
    targets, and torso, head and arm turns, in leg lengths so it means the
    same on either character — which `Frame::resolve` turns into joint
    rotations. That split is what lets a gait and a non-gait share one IK
    path and fade into each other.
  - **`action.rs`** holds the movements that aren't gaits (Jump, Fall,
    Pushed). There's no stride to generate them from, so each is keyed by
    hand against the clock: one PCHIP track per control (pelvis height and
    tilt, per-foot step/lift/pitch, arm swing and raise, …), sampled
    looping or one-shot. Two controls do the physical bookkeeping: `plant`
    caps the pelvis at what a planted leg reaches, so keys can't lift a foot
    off the floor by accident, and a free foot hangs from its hip, folded by
    `tuck`. `brace` pins a hand flat on the floor: it bisects the elbow
    angle to span the reach, turns the upper arm the least that aims there,
    and rolls the arm about its length so the palm faces down — so the hand
    lands right on either character's proportions, which hand-tuned angles
    couldn't manage.
  - **`animation.rs`** plays clips and fades between them. Gait to gait
    blends the gait *parameters* and keeps the cycle phase, so feet stay
    planted through the change. Anything involving an action instead
    records how far the on-screen pose is from the new clip's first frame
    and eases that offset out over the new clip (inertial blending): the new
    motion shows from the first frame, and each offset rotation unwinds
    along one fixed path. Cross-fading to a moving target can't promise that:
    when two arm poses are nearly opposite, the "shortest" way round flips
    sides mid-fade and the arm snaps. For arms the path is chosen
    deliberately, as whichever way round keeps the arm lower, so an arm
    thrown overhead comes down in front instead of wheeling over the back.

    One more IK subtlety surfaced here: knees used to bend toward the
    character's forward axis, which stops meaning anything once a leg
    itself points forward (sitting). Past 40° forward of vertical the knee
    pole now turns up with the leg (`Rig::knee_pole`); gaits never get there,
    so they're unaffected.

    A subtlety worth knowing about this rig: the feet are parented to IK
    target bones hanging off the root rather than FK-chained to the shins,
    so rotating the legs alone leaves the feet behind. `Rig::solve_leg`
    places them explicitly, which is why `JointPose` carries a translation
    as well as a rotation.
  - The hair chain's root is driven from the posed `Head` joint's world
    position each frame, so it follows actual head motion instead of a
    static bounding-box point.

## Simulation model

### Particles

A [`Particle`](../core/src/particle.rs) stores `position`, `prev_position`,
and `inverse_mass` (`0.0` = pinned). There is no explicit velocity field —
Verlet integration derives it implicitly from `position - prev_position`,
which is what makes it stable under the fairly stiff, iterative position
corrections PBD constraints apply (an explicit-velocity integrator like
semi-implicit Euler tends to gain energy and blow up under the same
correction scheme).

### Integration

Each frame, every free particle is advanced by
[`verlet_integrate`](../core/src/integrator.rs):

```
velocity = (position - prev_position) * damping
next_position = position + velocity + acceleration * dt²
```

`damping` (0..1) bleeds off energy each frame so a chain settles to a rest
state instead of oscillating indefinitely. `acceleration` is the sum of
gravity and any external force (wind).

### Constraints

PBD constraints don't need to be satisfied in one shot — they're solved
iteratively (a `Constraint::solve` pass repeated `solver_iterations`
times), each pass nudging particles closer to satisfying every constraint
simultaneously. Two or three iterations is usually enough for a short
chain; a longer chain or a future cloth grid needs more to converge.

- **[`DistanceConstraint`](../core/src/constraints.rs)** — keeps two
  particles a fixed rest length apart, splitting the correction by inverse
  mass. Solved with **XPBD** (Macklin et al. 2016): springiness is a
  physical *compliance* (metres per newton) and the accumulated Lagrange
  multiplier is regularised by `compliance / dt²`. That matters because
  classic PBD's 0..1 stiffness isn't a real quantity — it silently stiffens
  as you add solver iterations and shifts meaning with the timestep, so the
  same authored value behaves differently on different hardware. Under XPBD
  a compliant link settles to `compliance × mass × gravity` of stretch
  whatever the substep count, which `core/src/chain.rs` has a test for.

  This alone is the entire building block a 2D cloth grid needs (a grid of
  particles with structural + shear + bend distance constraints is a
  standard cloth model) — which is why v2 cloth doesn't require a new
  solver, just a different constraint topology.
- **[`AngularConstraint`](../core/src/constraints.rs)** — without it, a
  distance-constrained chain is a limp rope with no resistance to bending.
  Each link is pulled back toward its rest-pose parent-to-child direction,
  clamped to `max_angle` radians of deviation and blended toward the rest
  direction by `stiffness`. `rest_direction` is expected to be refreshed by
  the caller each frame if the underlying animated skeleton moves — v1's
  Godot binding does not yet do this (see Known limitations).

### Collision

[`SphereCollider`](../core/src/colliders.rs), `CapsuleCollider`, and
`PlaneCollider` all implement the same `Collider` trait: given a particle
and its collision radius, push the particle back outside the primitive if
it's penetrating. Resolution only touches `position`, not `prev_position`,
so the particle's implicit velocity still points into the surface on the
next frame — this acts like friction/energy loss against collision
geometry, which is desirable for hair/cloth-like motion and avoids needing
a separate velocity-response step.

### Chain

[`Chain`](../core/src/chain.rs) is the v1-specific assembly: a pinned root
particle plus N free particles, one `DistanceConstraint` per link, and one
`AngularConstraint` per link once there's a grandparent to measure the bend
against.

`Chain::step` splits each frame into `substeps`, and each substep runs
integration followed by `solver_iterations` passes of (distance constraints
→ angular constraints → collision). Substepping is the accuracy knob:
halving the timestep converges far better than doubling the iteration count
for the same work, and because compliance is timestep-regularised the link
stiffness stays put either way. Damping is likewise converted to an
exponential decay over the real `dt` (see `DAMPING_REFERENCE_RATE`), so
substepping doesn't silently damp harder — naive per-step multiplication
does exactly that.

## Known limitations (v1)

- `AngularConstraint::rest_direction` is fixed at chain-build time. The
  viewer now animates a real skeleton, so this is a live limitation rather
  than a theoretical one: the hair chain's anchor follows the head, but the
  chain still springs back toward the direction it was built with rather
  than toward the head's current orientation. Refreshing `rest_direction`
  from the posed skeleton each frame is the fix, and is the natural next
  step for the chain side of the viewer.
- No self-collision between chains or between links of the same chain —
  explicitly out of scope for v1 per the project brief.
- The Godot binding does not yet drive a `Skeleton3D`'s bone transforms
  directly; it exposes particle positions via
  `FasciaChain.get_particle_position(i)` for a mesh/script to consume. Bone
  transform output (position + look-at rotation per bone) is a small
  addition once there's a rigged demo asset to validate against.
