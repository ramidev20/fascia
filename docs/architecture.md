# Architecture

## Crate layout

- **`ai` (`fascia-ai`)** — the AI layer, with no dependency on the viewer
  or any renderer. A model never touches the scene and never writes code
  against it; it calls a fixed set of tools.
  - **`tools.rs`** is the contract: the tool catalogue with JSON Schemas,
    and `parse_call`, which turns a model's call into a typed `Command`.
    Every number is clamped to the range the viewer's own controls allow
    (with a warning returned to the model, so it learns the limit), and
    unknown tools or arguments are reported rather than ignored. Clip and
    joint names are passed through for the host to resolve with
    `names_match` ("crouch_walk" is "Crouch Walk", "upperarm l" is
    "UpperArm.L"): clips the model creates mid-turn must be usable in the
    same turn, so they can't be a fixed enum in the schema.
  - **`plan.rs`** is the animation plan language: what a model writes
    when it wants a whole motion rather than keys. A plan is a short
    timeline of *semantic* actions (gaits, crouch, jump, fall, pushed,
    trip, stumble, wave, reach, hands on hips, look, nod, shake head,
    lean), each with a
    duration and a few parameters, never a pose per frame. Parsing clamps
    every number into the range the runtime supports (with a warning, as
    `tools.rs` does) and places actions on the timeline: an action with no
    `start` begins once everything listed before it has ended, so layering
    one over another (wave while walking) takes an explicit `start`. Each
    action drives *channels* (body, torso, head, left arm, right arm), and
    two actions driving the same channel at once are rejected. Every
    problem is reported at once, naming its action, so a model can fix them
    all in one call. Only actions the runtime implements are offered; an
    unknown type is refused with the supported list and what Fascia can't
    do (turn, travel, handle objects). A plan serialises back to JSON
    (`fascia-plan/1`) with its resolved timings, which is how it's stored
    with the clip it made and how a model revises it.
  - **`chat.rs`** / **`provider.rs`** — a provider-neutral conversation
    (`Message::{User, Assistant, ToolResults}`) and one `ChatBackend` per
    *wire protocol*, not per vendor: OpenAI-compatible chat completions
    covers OpenAI, Gemini, OpenRouter, Ollama, LM Studio and custom
    servers; Anthropic Messages covers Claude. The translation in each
    direction is a pure function, unit-tested without a network (plus a
    loopback HTTP test for the transport). The adapters absorb local-model
    quirks: arguments sent as objects instead of JSON strings, missing call
    ids, inline `<think>` blocks. `list_models` fetches a provider's model
    list for the picker; OpenRouter's says which models accept tools and
    which are free, and tool-capable models sort first.
  - **`oauth.rs`** — "Sign in with OpenRouter", OpenRouter's OAuth PKCE
    flow for apps: a one-shot server on a free localhost port, an S256
    challenge from an OS-random verifier, a `state` check on the redirect,
    and the code exchanged for a user-owned key. Tested against RFC 7636's
    own worked example.
  - **`agent.rs`** — the loop: ask the model, run its tool calls through a
    `Host`, feed results back, until it answers in plain text, hits a step
    limit, or is cancelled. Both protocols reject a tool call left without a
    result, so every exit path answers every call — a stopped or failed turn
    never leaves the conversation unusable for the next one.
  - **`runner.rs`** — runs a turn on a worker thread for a GUI host. The
    scene lives on the render thread, so each command is sent back over a
    channel and the worker blocks until the host replies; the host just
    drains the channel once per frame.
  - **`mcp.rs`** — an MCP server over the same tools, so Claude Code or any
    MCP client can operate the app. Streamable HTTP on `127.0.0.1` with
    plain JSON replies and no sessions, implementing the
    `initialize`-handshake revisions (2025-03-26 to 2025-11-25). A request
    in the handshake-free 2026-07-28 style gets a `400` with an ordinary
    JSON-RPC error, which per that revision's compatibility rules makes a
    dual-era client fall back to `initialize`. Requests with a non-local
    `Origin` are refused (DNS rebinding). Tool calls become the same
    `HostRequest`s the chat assistant sends, so the scene is still only
    touched on the render thread. (One trap, now covered by a test: on
    Windows a socket accepted from a non-blocking listener is itself
    non-blocking, so a request that hadn't arrived yet read as empty and
    the connection was dropped.) `run_stdio_bridge` is the stdio side for
    Claude Desktop: it relays one JSON-RPC message per line to that
    endpoint, and starts the app once if it can't reach it.

- **`tools/viewer` (`fascia-viewer`)** — the app: a native character
  animation viewer and keyframe editor with no engine dependency. Built
  directly on `winit` (window + input) and `wgpu` (rendering) rather than a
  framework like Bevy, so the render loop and app structure aren't shaped by
  someone else's engine. `egui` (via `egui-wgpu`) draws the editor chrome
  into the same frame as the 3D scene.

## The character

The scene loads two real rigged characters (`assets/rigged_figures.glb`:
male and female, 60 joints each, no baked animation clips — see
`assets/ATTRIBUTION.md`) and drives them with GPU vertex skinning:

- **`skeleton.rs`** builds a `Skeleton` from a glTF skin: per-joint bind
  transform, parent index, and inverse bind matrix, rooted at the skin's
  own root joint. `Skeleton::world_transforms` accepts a *world-space*
  extra rotation per joint — "rotate this joint this much about a world
  axis" rather than "in the bone's own arbitrarily-rolled local axes" —
  which is what makes procedural posing (and the editor's world-axis
  turns) tractable without reverse-engineering each bone's bind-rotation
  convention.
- **`skinned_mesh.rs`** loads a mesh's `JOINTS_0`/`WEIGHTS_0` attributes
  alongside its skeleton; `skinned.wgsl` does linear blend skinning in the
  vertex shader, reading per-joint matrices from a storage buffer
  rewritten every frame.
- **`rig.rs`** binds a skeleton into something animatable: it resolves
  bones by name, measures limb lengths, and derives the character's
  anatomical frame (`right` from hip to hip, `up` from the standing leg,
  `forward` from ankle to toes) from the bind pose — nothing is assumed
  about the file's orientation. It also owns the analytic two-bone IK
  solver, whose bend direction is derived rather than hand-signed:
  rotating about `direction × pole` is provably toward the pole, so knees
  and elbows can't bend backwards.

A subtlety of this rig that shapes several modules: the feet are parented
to IK helper bones hanging off the root, not FK-chained to the shins, so
rotating a leg alone leaves its foot behind. `JointPose` therefore carries
a translation as well as a rotation, and every pose producer places the
feet explicitly.

## Built-in clips

- **`pose.rs`** generates the gaits (Idle, Walk, Run, Sprint, Crouch
  Walk). Legs aren't swung with sine waves — each foot follows a
  ground-anchored trajectory and the hip and knee are solved by IK to land
  on it, so feet can't slide or float. Hip height is derived as the highest
  the planted legs can reach, which produces the stride's rise and fall for
  free. Every clip first produces a `Frame` (pelvis, ankle targets, torso,
  head and arm turns, in leg lengths), which `Frame::resolve` turns into
  joint poses; that split lets gaits and actions share one IK path.
- **`action.rs`** holds the non-gaits (Jump, Fall, Pushed), keyed by hand:
  one PCHIP track per control, sampled looping or one-shot, with `plant`
  capping the pelvis at what a planted leg reaches and `brace` pinning a
  hand flat on the floor by its own small arm solve.
- **`animation.rs`** plays them and fades between them. Gait to gait blends
  the gait *parameters* and keeps the cycle phase; anything involving an
  action eases out the offset from the on-screen pose (inertial blending),
  choosing each arm's unwinding path deliberately so an arm thrown overhead
  comes down in front instead of wheeling over the back.

## Custom clips and the pose editor

- **`keyframe.rs`** is the data. A key stores, per joint, the same
  world-space `JointPose` delta the built-in clips produce — keyed by joint
  *name*, with translations in leg lengths, so a clip made on one character
  plays on the other. Joints a key doesn't mention are at rest. Sampling
  finds the two keys around a time (wrapping from the last key back to the
  first for a looping clip), eases between them (smooth or linear), and
  slerps every joint. Clips are saved as JSON (`fascia-clip/1`).
- **`editor.rs`** is the posing. Turning a joint is forward kinematics on
  those deltas with two corrections that make it behave like a rig:
  - The turned joint's whole subtree moves *rigidly*. A child's own delta
    is applied after it inherits its parent, so leaving it alone would
    rotate a bent elbow's bend about the wrong axis; each descendant's
    delta is conjugated by the turn instead (`T·d·T⁻¹`, translations
    rotated by `T`).
  - Feet are treated as the shin's children for turning, and after every
    edit and every sample `attach_feet` moves each foot back onto the end
    of its shin.

  Editing at the playhead creates a key there (from whatever the clip shows
  at that time) or edits the one already there. The editor also owns
  playback of the active custom clip, the selected joint, and autosaving
  to the user's config folder a moment after the last edit.
- **`viewport.rs`** owns the 3D view's input and overlays through egui:
  orbit, pan, zoom, picking the nearest projected joint, double-click to
  focus, and the rotation gizmo — one ring per world axis around the
  selected joint, sized to a constant on-screen radius. Dragging a ring
  measures the pointer's angle around the joint on screen and turns the
  joint by it, signed by whether the axis faces the camera.
- **`scene.rs`** turns a pose into overlay geometry: bones as lines and
  joints as spheres, coloured by side (left blue, right red, centre grey),
  plus faded ghost skeletons for onion skinning (past blue, future green).
- **`gpu.rs`** renders the mesh shaded, as wireframe (a deduplicated edge
  index buffer drawn with the same skinning shader as a line list), as
  x-ray (alpha-blended without depth writes), or not at all, into the
  viewport rect the docks leave free. Overlays go in a second pass that
  clears depth first, so joints and bones are never hidden inside the mesh
  but still sort among themselves.
- **`main.rs`** picks the pose each frame — the custom clip being edited,
  or the built-in one — and cross-fades when that source changes. It also
  answers MCP calls, every frame and between frames (`about_to_wait`), so a
  client isn't kept waiting while the window is minimised.

## Animation plans and motion evaluation

The assistant's main tool, `plan_animation`, splits the work three ways:
the model decides *what* happens and when (a plan, `ai/plan.rs`), the
compiler decides *how* (`planner.rs`), and the evaluator checks the result
(`evaluate.rs`), whose findings go back to the model for targeted
corrections.

- **`planner.rs`** compiles a plan into motion out of the same parts the
  built-in clips are made of, so planted feet stay planted and limbs bend
  the right way:
  - The **body** (pelvis and legs) is a sequence of segments, one per
    gait, crouch, jump, fall, push or trip, with standing filling the gaps
    (except after being pushed, which holds on the floor as the built-in
    clip does). Gaits come from `gait_frame`, the rest from `action_frame`;
    `Action` borrows its tracks, so a crouch of a given depth or a jump of
    a given height is built on the fly from the built-in tracks.
  - **Gait changes** blend gait parameters *and* cadence (phase is the
    integral of a smoothstepped rate, in closed form), over a time set by
    the change in floor speed (`GAIT_ACCELERATION`). Each leg keeps the
    gait it landed with while planted and only takes up the new one during
    its swing (`gait_frame_legs`), and a moving gait *stops with steps*
    before standing or a non-gait action: the stride shrinks at the gait's
    own cadence, then each foot takes one last zero-length step. Other body
    changes ease out the offset from the pose being left (inertial
    blending), over longer for a bigger change of pelvis height.
  - A **trip** is the exception: the gait runs straight into it with no
    stop, over a short blend (`TRIP_BLEND_SECONDS`), because not stopping
    is what a trip is. `action::TRIP` is keyed like `PUSHED` — the foot
    hooks, the other plants long, the body pitches over it onto both hands
    (`brace`) with the rear knee nearly down, then shoves off into two
    running strides — and the gait after it blends up from those. A trip
    longer than `TRIP_SECONDS` spends the extra down on its hands
    (`action::trip_time`). It leaves the head channel free, so a plan can
    have it look back while it's down.
  - **Gestures** layer on top for the channel they drive: a lean turns the
    chest (and most of the head), a look, nod or shake turns the head, and
    a reach, wave or hands-on-hips takes an arm over by giving its wrist a
    target that `Frame::reaching_arm` reaches. That is two-bone arm IK in
    the frame's world turns: bisect the elbow flexion for the
    shoulder-to-wrist chord, aim it, then roll about the chord until the
    elbow faces the pole. The forearm hinges about the upper arm's own
    axis, so it can't bend backwards. Targets are relative to the chest, so
    they follow a lean. Each gesture eases in and out, handing the arm back
    to whatever the body is doing.
  - A **stumble** is a gesture that also reaches below the waist: over the
    torso and both arms it pitches the chest over and back, flings the
    arms forward and then wide, and dips and tips the pelvis
    (`Frame::sink`) while the ankle targets stay where the gait put them.
    So a run keeps running underneath it, and a stumble never touches the
    body channel.
  - A **looping** plan eases its last moments into its first frame.
  - The result is sampled at 30 fps and reduced to keys
    (`exchange::to_custom_clip`), so a plan makes an ordinary custom clip.
    The clip keeps its plan (`keyframe::ClipPlan`: the plan JSON, a
    revision number, and whether its keys have been edited by hand since);
    revising a plan clip bumps the revision, a stale `revision` is refused,
    and a clip with hand-made or hand-edited keys is only overwritten with
    `replace`.
- **`evaluate.rs`** measures a clip *as it will play* (baked from its keys,
  feet re-attached) and reports numbers plus findings with time ranges
  (and, for a plan clip, the actions running then) rather than a single
  score:
  - **Foot sliding**, at each foot's heel and ball. Fascia's gaits are in
    place, so a planted point is measured against the floor's own speed (a
    line fitted through nearby planted points' forward speeds, which
    follows a gait speeding up or slowing down) plus any sideways motion,
    with a tolerance of 0.1 m/s plus 6% of that speed. The floor speed is
    reported too: it's the root motion an engine needs.
  - **Floor penetration** (foot points below where they stand, any joint
    below the floor), **hyperextended knees and elbows** (the hinge angle
    about the limb's own side axis, carried with the joint), **balance**
    (centre of mass outside the convex hull of everything touching the
    floor within 0.3 s either side, sustained), **pops** (a frame-to-frame
    jump much bigger than its neighbours'), and **time in the air**.
  - Tests hold the evaluator to the built-in clips (clean, apart from the
    push's deliberate slide and fall) and to deliberately broken keys, and
    hold the planner to the evaluator: gesture plans must evaluate
    spotless, and body plans free of errors.

## Claude Code

Claude Code reaches the app's MCP server over HTTP while Fascia is open.
The repository's own `.mcp.json` registers it for anyone working on Fascia
with Claude Code. For other projects, *Settings > Claude & MCP* can run
Claude Code's own `claude mcp add` for the user (through `cmd /C` on
Windows, where the CLI is a `.cmd` shim), or merge a `fascia` entry into a
chosen project's `.mcp.json` (`bundle::merge_project_config`, keeping any
other servers).

## Claude Desktop

**`bundle.rs`** connects Fascia to Claude Desktop the way Blender's MCP
integration does, with the app's own executable as the bridge:
`fascia-viewer --mcp-stdio` (handled at the top of `main`, before any
window exists) runs `run_stdio_bridge` against the app's port, launching
the app if needed. When it does, it first marks its own standard handles
non-inheritable and starts the app without a console: on Windows a child
inherits every inheritable handle, and an app holding Claude Desktop's pipes
would keep them open after the bridge exits. `build_extension` writes a
Desktop Extension (`.mcpb`, manifest version 0.3): a zip, written by a
small stored-only writer with CRC-32, of `manifest.json` and a copy of the
executable (Unix mode bits set so it stays executable). Tests check the
archive by walking its central directory; it also opens cleanly in
standard unzippers.

## Import and export

**`exchange.rs`** moves animation in and out:

- **`.fanim`** is the editor's own clip JSON (`keyframe.rs`), tagged
  `"format": "fascia-anim/1"` — not `.anim`, which Unity reads as its own
  AnimationClip. Clips in the settings folder use it too; older `.json`
  clip files still load and are rewritten as `.fanim` on save.
- **glTF 2.0 export** writes a self-contained `.glb` by hand (no glTF
  writer dependency): the skinned mesh, the skin with the original inverse
  bind matrices, one node per joint at its bind transform under a root node
  carrying the metres-per-unit scale, and the clip baked at 30 fps as
  per-joint rotation channels (translation only where a joint actually
  moves), with neighbouring quaternions kept in one hemisphere so
  interpolation takes the short way. Joint world-space deltas become local
  TRS by `parent⁻¹ · world`. Tests reload the file with the `gltf` crate,
  which validates it.
- **glTF import** matches the file's nodes to Fascia's joints by name,
  samples each animation's channels (linear, step, or the values of cubic
  splines) at 30 fps, and turns local transforms back into world-space
  deltas exactly the way `Skeleton::world_transforms` will rebuild them.
  Files whose skeleton isn't Fascia's are refused with an explanation, not
  imported wrong; retargeting is future work.
- **Key reduction** turns baked frames back into an editable clip: a
  greedy fit that reaches as far as interpolation still matches every frame
  within half a degree, tried under linear and under smooth easing, keeping
  whichever needs fewer keys. Under smooth easing keys may only land where
  the whole pose comes to rest (a local minimum of frame-to-frame motion),
  because easing slows to a stop at every key: without that restriction a
  fit slides past each key and every later segment starts off-key. With
  it, a smooth clip comes back from glTF as exactly the keys it was made
  with (tested on both characters).
- **BVH export** writes the poseable joints (feet under their shins) with
  bind-pose offsets in centimetres and ZXY Euler channels. Each joint's
  rotation is its world turn from the bind orientation, made relative to
  its parent's — BVH's rest frames are world-aligned. A test parses the
  output and rebuilds joint positions by forward kinematics from the text
  alone, checking they land where Fascia had them.

## The assistant

- **`ai_host.rs`** is the viewer's side of the tool API: it applies each
  `Command` to the live scene and reports the result as JSON. Keyframe
  edits resolve every joint name before touching anything, so a typo can't
  leave a half-applied key, then reuse the editor's own `turn_joint`, so
  the AI poses exactly as the gizmo does. `export_clip` only writes into the
  export folder: the requested name is stripped of directories, sanitised
  and given the format's extension, so a model can't write elsewhere.
- **`ai_panel.rs`** is the chat dock: the transcript (tool calls grouped
  into one activity card per run, each expandable to its input and
  output), the model picker, the OpenRouter sign-in, and the snapshot
  taken before each turn for Revert (which restores clips on disk too).
  **`settings.rs`** saves the provider setup; a key is only saved if it
  came from sign-in or the user ticked "Remember". It also holds the MCP
  server's on/off and port, and the export folder (`Documents/Fascia`, or
  `FASCIA_EXPORT_DIR`).
  `plan_animation` and `evaluate_animation` are applied here too: a plan
  is compiled, evaluated, and either previewed (`validate_only`) or added
  or revised as a clip, with the timeline, the evaluation and any runtime
  notes returned to the model.
- **`markdown.rs`** renders the subset of Markdown models actually write.

## Windows and dialogs

**`windows.rs`** holds the floating tool windows over the docks, opened
from the toolbar, the *Window* menu or shortcuts. They only touch what
`UiContext` lends them; running a plan or an MCP action goes back to
`main.rs` through `UiOutcome`, so the plan editor's plans take exactly the
path the assistant's do (`ai_host::execute` with `PlanAnimation`).

- **Inspector** (Ctrl+I): the playing clip's overview, its keys (jump to
  or delete one), its plan as a timeline with one row per body part
  (click to seek), and a motion check — `evaluate.rs` run on the clip,
  re-run once the clip has stopped changing for 0.4 s so dragging a key
  doesn't re-check every frame; findings jump to their time.
- **Plan editor** (Ctrl+P): plans built by hand from templates or from the
  playing plan clip, validated live with `fascia_ai::plan::parse_plan`,
  previewed as a timeline, then checked (`validate_only`) or created and
  revised (passing the loaded revision). Plans copy and paste as JSON.
- **Settings** (Ctrl+,): character and folders, viewport, the assistant's
  tools and plan actions, Claude & MCP, and shortcuts.
- **MCP activity** (Ctrl+M): each call's parsed input, result or error,
  and timing.
- **Dialogs**: About (F1), and a confirmation before deleting a clip.

The bundled egui fonts cover only some symbols; a test in `ui.rs` scans
the UI's string literals and fails on any character that would render as
an empty box.

## Known limitations

- Hand-keyed custom clips are FK only: no IK targets (pin a hand or foot
  and let the limb follow), so planted feet in a hand-keyed walk are the
  animator's job. Plan clips use IK for feet and reaching hands.
- Gaits place each planted foot by stride and phase, so starting, stopping
  or changing gait (in a plan, or between clips live) changes the stride
  over a step or two, and planted feet can slip briefly while it does; the
  evaluation reports it and the plan result says so. Removing it means
  generating gaits from integrated ground speed instead.
- No getting-up motion: after `pushed`, a plan can only blend back to
  standing, which the evaluation flags.
- Import only understands animation made for Fascia's own skeleton; no
  retargeting yet. No FBX (export glTF and convert in Blender if needed).
- One character on screen at a time, and no props.
