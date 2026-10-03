# Fascia

Fascia is an open-source character animation tool with an AI-native
workflow. Load a rigged character, play procedural clips, pose joints and
set keys to make your own, and inspect everything as shaded mesh,
wireframe, x-ray or bare skeleton — or describe the motion and let an
assistant (any model you like) operate the editor for you.

It's a native app built on `winit` + `wgpu` + `egui` directly, with no game
engine underneath.

```sh
cargo run -p fascia-viewer --release
```

## Status

- [x] Real skeletal skinning of two rigged characters (60 joints each)
- [x] Procedural, IK-driven built-in clips with feet that plant without sliding
- [x] Custom keyframed clips: pose joints with a rotation gizmo or the inspector, keys interpolate smoothly, clips save to disk
- [x] Display modes: shaded, wireframe, x-ray, bones only; joint points, skeleton lines, ghost poses (onion skinning)
- [x] AI assistant that operates the editor through a typed, model-agnostic tool API (`ai/`)
- [x] Sign in with OpenRouter, or bring an API key, or run a local model
- [x] Import and export: `.fanim` (Fascia's own), glTF `.glb` (Unity, Unreal, Godot, Blender, web), BVH
- [x] Claude integration over MCP: Claude Desktop (one-click extension) and Claude Code
- [ ] IK targets for custom clips
- [ ] Importing animation made for other skeletons (retargeting)

## Repo structure

```
fascia/
├── ai/                    # Model-agnostic AI layer: tool API, providers, sign-in, agent loop
├── tools/
│   └── viewer/            # The app: viewer + keyframe editor (winit + wgpu + egui)
├── docs/
│   └── architecture.md
└── LICENSE                # MIT
```

## The editor

The default scene is a rigged humanoid — pick Male or Female — from
[`tools/viewer/assets`](tools/viewer/assets/ATTRIBUTION.md). The source rig
ships with no baked animation, so every clip is posed by Fascia itself.

**Built-in clips** are generated procedurally:

| Clip | Kind | What it shows |
| --- | --- | --- |
| Idle | gait | Standing, breathing |
| Walk | gait | Heel-to-toe walk |
| Run | gait | Jog with a flight phase |
| Sprint | gait | Chase-speed run: quicker steps, high knees, heels kicked up, pumping arms |
| Crouch Walk | gait | Sneak on deeply bent knees, hunched, hands up in front |
| Jump | action, loops | Dip and arm swing back, drive up, flight, toes-first landing that sinks to absorb it |
| Fall | action, loops | In the air: legs pedalling, arms wheeling, looking down for the ground |
| Pushed | action, once | Shoved in the chest: stumbles back, sits down hard, ends propped on its hands |

The gaits are IK-driven: each foot follows a ground-anchored trajectory and
the hip and knee are solved from it, so feet plant without sliding and
knees always bend the right way. Switching clips fades from whatever is on
screen rather than cutting.

**Custom clips** are yours to pose. Start one from the pose on screen (any
frame of any clip) or from rest — *Clips → + From current pose*, or *New
clip from this pose* in the joint inspector — then:

- **Select a joint** by clicking it in the viewport or in the *Skeleton*
  tree (joints are coloured by side: left blue, right red).
- **Turn it** by dragging one of the gizmo's three rings (X red, Y green,
  Z blue), or by typing angles in the inspector. Its whole subtree follows
  rigidly, and the feet stay attached to the legs. The pelvis can also be
  offset, to crouch or jump.
- **Keys** are made at the playhead whenever you pose. Drag the gold
  diamonds on the timeline to retime them; `K` adds one, `Del` removes one,
  and `Left`/`Right` jump between them. Clips loop or play once, and ease
  smoothly or linearly between keys.

Clips are saved automatically as JSON in your settings folder
(`%APPDATA%\Fascia\clips` on Windows, `~/Library/Application
Support/Fascia/clips` on macOS, `~/.config/fascia/clips` elsewhere).

**Seeing the motion:**

| | |
| --- | --- |
| Shaded / Wire / X-ray / Bones (`1`–`4`) | How the mesh is drawn; x-ray shows the skeleton through a see-through body |
| Joints (`J`) | Joint points, sized down for fingers |
| Bones (`B`) | The skeleton as lines |
| Ghosts (`G`) | Faded poses just before (blue) and after (green) now — onion skinning |

Drag to orbit, right-drag to pan, scroll to zoom, double-click a joint (or
press `F`) to centre on it. *Help* lists every shortcut.

## Import and export

*File → Import animation / Export current clip*, the buttons at the top of
the *Clips* tab, or ask the assistant. Any clip can be exported, built-in
or custom; exports go to `Documents/Fascia` by default (or
`FASCIA_EXPORT_DIR`).

| Format | What's in it | Use it in |
| --- | --- | --- |
| **`.fanim`** | Fascia's own: the clip as authored, keys and easing intact (JSON, `"format": "fascia-anim/1"`) | Fascia — sharing clips, backups. Round-trips exactly. |
| **glTF 2.0 `.glb`** | The character (mesh, skin, 60-joint skeleton) with the clip baked to 30 fps joint curves | **Unity** (glTFast), **Unreal** (built-in glTF import), **Godot**, **Blender**, three.js / the web |
| **BVH `.bvh`** | Skeleton and motion only, in centimetres, the classic motion-capture format | Blender (*File → Import → Motion Capture*), MotionBuilder, Maya, Cascadeur |

**Why not `.anim`?** Unity already uses `.anim` for its own animation
clips: it would try to read a Fascia file dropped into a Unity project as
one of its own and fail. Fascia's format is `.fanim` so the two never
collide.

**Getting an animation into Unity.** There's no single universal animation
file; the two that matter are FBX (Autodesk's proprietary format, Unity's
traditional route) and glTF (the open Khronos standard). Fascia exports
glTF:

1. In Unity, *Window → Package Manager → + → Add package by name*:
   `com.unity.cloud.gltfast` (Unity's official glTF importer).
2. Drop the `.glb` into `Assets`.
3. In its import settings set **Animation Method → Mecanim**, apply, and use
   the clip with an Animator like any other (Legacy works too).

Need FBX for another pipeline? Open the `.glb` in Blender and export FBX.

**Importing** reads `.fanim` files and glTF animations whose skeleton uses
Fascia's joint names, such as files Fascia exported. The baked 30 fps
curves are reduced back to editable keys: a clip made in Fascia comes back
as the keys it was made with. Animation for other rigs (Mixamo and the like)
needs retargeting, which is on the roadmap; Fascia says so rather than
importing it wrong.

## Claude (MCP)

Fascia speaks [MCP](https://modelcontextprotocol.io), so Claude can operate
it directly — the same way Blender's MCP integration works, without needing
Python, `uv` or an add-on. Claude gets the same tools as the built-in
assistant: create and pose clips, change the view, export for Unity.

```
Claude Desktop ──stdio──► fascia-viewer --mcp-stdio ──HTTP──► Fascia (the app)
Claude Code    ─────────────── HTTP ──────────────────────────►
```

**Claude Desktop.** In Fascia, open the **MCP** menu and click **Create
extension (.mcpb)**. It saves `Fascia.mcpb` to `Documents/Fascia`;
double-click it and choose *Install* in Claude Desktop. From then on, ask
Claude in any chat — *"open Fascia and make him wave"* — and it starts
Fascia if it isn't open. Prefer configuring by hand? **Copy config entry**
copies the `mcpServers` block for `claude_desktop_config.json` (*Claude →
Settings → Developer → Edit Config*):

```json
{
  "mcpServers": {
    "fascia": { "command": "C:\path\to\fascia-viewer.exe", "args": ["--mcp-stdio"] }
  }
}
```

**Claude Code.** Register it once:

```sh
claude mcp add --transport http --scope user fascia http://127.0.0.1:7341/mcp
```

Then, with Fascia open, ask something like *"make a jumping jack loop in
Fascia and export it as glb"* and watch it happen in the window.

The **MCP** menu shows the server's address, which client connected and its
recent calls, and can turn the server off or change its port
(`FASCIA_MCP_PORT` overrides it for a session). Fascia never edits Claude's
own configuration; the buttons only create files and copy text for you.
claude.ai in the browser can't reach an app on your computer (its
connectors need a public HTTPS server), so use Claude Desktop or Claude Code.

The server listens on `127.0.0.1` only and rejects requests from web pages
(it checks the `Origin` header), and tool-written exports only ever land in
the export folder.

## AI assistant

The right dock holds an assistant you describe motion to — *"make a
2-second clip of him waving with his right hand"*, *"show the skeleton in
x-ray from the side"*, *"turn on ghosts and play the run slowly"* — and it
does it by operating Fascia, not by generating code:

```
you ──► model (any provider) ──► tool calls ──► fascia-ai: parse + range-check
              ▲                                          │
              └────────── JSON results ◄── editor applies the command
```

The model gets a fixed set of typed tools (`ai/src/tools.rs`):

| Tool | Does |
| --- | --- |
| `inspect_scene` / `list_animations` / `list_joints` | Read the state, the clip catalogue, and the poseable joints with their positions |
| `play_animation` / `set_playback` | Switch clips (built-in or custom), pause, scrub, change speed |
| `create_clip` | Start a custom clip from rest, the current pose, or any clip's pose |
| `set_keyframe` / `delete_keyframe` | Set a key at a time: start from any clip's pose, turn joints by world-axis degrees, offset the pelvis |
| `inspect_clip` | Read back a clip's keys and which joints each one turns |
| `set_view` / `select_joint` / `set_character` | Display mode, overlays, ghosts, camera; highlight a joint; character and height |
| `export_clip` / `import_animation` | Export any clip as `.glb`, `.bvh` or `.fanim`; import a `.fanim` or Fascia glTF file |

Every argument is validated and clamped to the editor's own limits, unknown
joints or clips are refused with the list of valid ones, and keys are posed
with the same code as the gizmo. **Revert** undoes everything the last
request changed, clips on disk included.

**Connecting a model.** The quickest way is **Sign in with OpenRouter**:
one account for GPT, Gemini, Claude, Llama, Qwen and more, some of them
free. The browser opens, you approve Fascia, and the key comes back
automatically (you can limit or revoke it on openrouter.ai). Or pick a
provider in the panel — OpenAI, Anthropic, Google Gemini, OpenRouter,
Ollama, LM Studio, or any OpenAI-compatible server — and the **model
picker** lists what that provider actually offers, tool-capable models
first. Keys can come from `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`GEMINI_API_KEY` or `OPENROUTER_API_KEY`; local runners need none. The
setup is remembered between sessions; a typed key only if you tick
*Remember*. `FASCIA_AI_PROVIDER` (plus optional `FASCIA_AI_MODEL` and
`FASCIA_AI_BASE_URL`) overrides it for a session.

Seven providers, two wire protocols: everything except Anthropic speaks
OpenAI-style chat completions. `fascia-ai` has no dependency on the editor —
a `Host` trait is all a front end implements — which is how the same tools
back both this assistant and the MCP server.

## Roadmap

- IK targets in custom clips (pin a hand or foot; the limb follows)
- Retargeting: import animation made for other skeletons (Mixamo, mocap BVH)
- More characters and props in the scene

See [`docs/architecture.md`](docs/architecture.md) for how it all fits
together.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE).
