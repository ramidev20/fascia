//! Connecting Fascia to Claude Desktop, the way Blender's MCP integration
//! does it: Claude Desktop launches `fascia-viewer --mcp-stdio` (see
//! `fascia_ai::mcp::run_stdio_bridge`), which relays to the running app.
//!
//! Two ways to set that up: a Desktop Extension (`.mcpb` — a zip of a
//! manifest and this program, installed by double-clicking it), or an entry
//! in Claude Desktop's `claude_desktop_config.json` for the user to paste.
//! Fascia never edits Claude's own configuration files itself.
//!
//! Claude Code connects over HTTP instead. It can be registered for the
//! user with Claude Code's own `claude mcp add` (which the settings window
//! can run when asked), or for one project with a `.mcp.json` in that
//! project's folder, which Claude Code offers to use when it opens there.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The command-line flag that runs the stdio bridge instead of the app.
pub const STDIO_FLAG: &str = "--mcp-stdio";

/// Where Claude Desktop keeps its configuration, where it has one.
pub fn claude_config_dir() -> Option<PathBuf> {
    let env = |name: &str| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if cfg!(target_os = "windows") {
        env("APPDATA").map(|dir| dir.join("Claude"))
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|home| home.join("Library/Application Support/Claude"))
    } else {
        env("XDG_CONFIG_HOME")
            .or_else(|| env("HOME").map(|home| home.join(".config")))
            .map(|dir| dir.join("Claude"))
    }
}

/// The `mcpServers` entry that makes Claude Desktop launch the bridge from
/// `exe`, as a complete `claude_desktop_config.json` to merge in.
pub fn desktop_config_entry(exe: &Path) -> String {
    let config = json!({
        "mcpServers": {
            "fascia": {
                "command": exe.display().to_string(),
                "args": [STDIO_FLAG],
            }
        }
    });
    serde_json::to_string_pretty(&config).unwrap_or_default()
}

/// Where Claude Code reaches the app's MCP server.
pub fn mcp_url(port: u16) -> String {
    format!("http://127.0.0.1:{port}/mcp")
}

/// The arguments to `claude` that register Fascia with Claude Code for
/// every project of this user.
pub fn claude_code_add_args(port: u16) -> Vec<String> {
    [
        "mcp",
        "add",
        "--transport",
        "http",
        "--scope",
        "user",
        "fascia",
    ]
    .into_iter()
    .map(str::to_string)
    .chain([mcp_url(port)])
    .collect()
}

/// A project's `.mcp.json` with Fascia's server added: `existing` (the
/// file's current text, if there is one) keeps every other server and
/// setting, and an existing `fascia` entry is replaced.
pub fn merge_project_config(existing: Option<&str>, port: u16) -> Result<String, String> {
    let mut config = match existing.map(str::trim).filter(|text| !text.is_empty()) {
        Some(text) => serde_json::from_str::<Value>(text).map_err(|e| {
            format!("the existing .mcp.json isn't valid JSON ({e}); fix or remove it first")
        })?,
        None => json!({}),
    };
    let root = config
        .as_object_mut()
        .ok_or("the existing .mcp.json isn't a JSON object")?;
    let servers = root
        .entry("mcpServers")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or("`mcpServers` in the existing .mcp.json isn't an object")?;
    servers.insert(
        "fascia".into(),
        json!({ "type": "http", "url": mcp_url(port) }),
    );
    Ok(serde_json::to_string_pretty(&config).unwrap_or_default() + "\n")
}

/// The extension's `manifest.json` (MCPB manifest 0.3), with the program at
/// `server/<exe_name>`.
pub fn manifest(exe_name: &str, version: &str) -> Value {
    let platform = if cfg!(target_os = "windows") {
        "win32"
    } else if cfg!(target_os = "macos") {
        "darwin"
    } else {
        "linux"
    };
    let tools: Vec<Value> = fascia_ai::tool_specs(&[])
        .into_iter()
        .map(|spec| {
            // The first sentence: enough for the install screen.
            let summary = spec
                .description
                .split(". ")
                .next()
                .unwrap_or(spec.description);
            json!({ "name": spec.name, "description": summary.trim_end_matches('.') })
        })
        .collect();
    json!({
        "manifest_version": "0.3",
        "name": "fascia",
        "display_name": "Fascia",
        "version": version,
        "description": "Animate a rigged character in Fascia: create and pose keyframed clips, change the view, and export animation for Unity, Unreal, Godot and Blender.",
        "long_description": "Lets Claude operate Fascia, an open-source character animation tool, with the same tools as Fascia's built-in assistant. Claude can play built-in clips, create custom clips and set keys by turning joints, switch display modes, and export as glTF (.glb) for Unity, Unreal, Godot and Blender, BVH, or Fascia's own .fanim. Fascia is started automatically if it isn't open.",
        "author": { "name": "Fascia contributors" },
        "license": "MIT",
        "server": {
            "type": "binary",
            "entry_point": format!("server/{exe_name}"),
            "mcp_config": {
                "command": format!("${{__dirname}}/server/{exe_name}"),
                "args": [STDIO_FLAG],
                "env": {},
            },
        },
        "tools": tools,
        "compatibility": { "platforms": [platform] },
    })
}

/// Builds `Fascia.mcpb`: the manifest plus a copy of `exe`.
pub fn build_extension(exe: &Path, out: &Path, version: &str) -> Result<(), String> {
    let exe_name = exe
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or("can't tell this program's file name")?;
    let program =
        std::fs::read(exe).map_err(|e| format!("couldn't read {}: {e}", exe.display()))?;
    let manifest = serde_json::to_vec_pretty(&manifest(exe_name, version)).unwrap_or_default();
    let archive = zip(&[
        ("manifest.json", &manifest, false),
        (&format!("server/{exe_name}"), &program, true),
    ]);
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("couldn't create {}: {e}", dir.display()))?;
    }
    std::fs::write(out, archive).map_err(|e| format!("couldn't write {}: {e}", out.display()))
}

/// CRC-32 (IEEE), as zip uses.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// A zip archive of `files` (name, bytes, executable), stored without
/// compression — the format is simple, and the program barely compresses.
fn zip(files: &[(&str, &[u8], bool)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, bytes, executable) in files {
        let offset = out.len() as u32;
        let crc = crc32(bytes);
        let size = bytes.len() as u32;
        let name = name.as_bytes();
        // Local file header.
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // stored
        out.extend_from_slice(&0u16.to_le_bytes()); // time
        out.extend_from_slice(&0x21u16.to_le_bytes()); // date: 1980-01-01
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name);
        out.extend_from_slice(bytes);
        // Central directory entry. Made "by Unix" so the mode bits below
        // (rwxr-xr-x for the program) survive extraction on macOS/Linux.
        let mode: u32 = if *executable { 0o100755 } else { 0o100644 };
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&((3u16 << 8) | 20).to_le_bytes()); // made by Unix, 2.0
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0x21u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(name.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra
        central.extend_from_slice(&0u16.to_le_bytes()); // comment
        central.extend_from_slice(&0u16.to_le_bytes()); // disk
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attributes
        central.extend_from_slice(&(mode << 16).to_le_bytes());
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name);
    }
    let central_offset = out.len() as u32;
    out.extend_from_slice(&central);
    // End of central directory.
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&(central.len() as u32).to_le_bytes());
    out.extend_from_slice(&central_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_config_merges_into_whatever_is_there() {
        let fresh: Value =
            serde_json::from_str(&merge_project_config(None, 7341).unwrap()).unwrap();
        assert_eq!(
            fresh["mcpServers"]["fascia"],
            json!({ "type": "http", "url": "http://127.0.0.1:7341/mcp" })
        );

        let existing = r#"{ "mcpServers": { "other": { "command": "x" }, "fascia": { "url": "old" } }, "note": 1 }"#;
        let merged: Value =
            serde_json::from_str(&merge_project_config(Some(existing), 8000).unwrap()).unwrap();
        assert_eq!(merged["mcpServers"]["other"], json!({ "command": "x" }));
        assert_eq!(
            merged["mcpServers"]["fascia"]["url"],
            json!("http://127.0.0.1:8000/mcp")
        );
        assert_eq!(merged["note"], json!(1));

        assert!(merge_project_config(Some("not json"), 7341).is_err());
        assert!(merge_project_config(Some("[1]"), 7341).is_err());
        assert_eq!(
            claude_code_add_args(7341).last().unwrap(),
            "http://127.0.0.1:7341/mcp"
        );
    }

    #[test]
    fn crc32_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    /// Reads the archive back by walking its central directory, the way an
    /// unzipper does, and checks every file comes out intact.
    #[test]
    fn zip_archives_list_and_hold_their_files() {
        let files: [(&str, &[u8], bool); 2] = [
            ("manifest.json", b"{\"a\":1}", false),
            ("server/fascia", b"\x7fELF program bytes", true),
        ];
        let archive = zip(&files);
        let end = archive.len() - 22;
        assert_eq!(&archive[end..end + 4], &0x0605_4b50u32.to_le_bytes());
        let u16_at = |at: usize| u16::from_le_bytes([archive[at], archive[at + 1]]) as usize;
        let u32_at =
            |at: usize| u32::from_le_bytes(archive[at..at + 4].try_into().unwrap()) as usize;
        assert_eq!(u16_at(end + 10), 2);
        let mut at = u32_at(end + 16);
        for (name, bytes, executable) in files {
            assert_eq!(u32_at(at), 0x0201_4b50);
            let name_length = u16_at(at + 28);
            assert_eq!(&archive[at + 46..at + 46 + name_length], name.as_bytes());
            let mode = (u32_at(at + 38) >> 16) as u32;
            assert_eq!(mode & 0o111 != 0, executable);
            let local = u32_at(at + 42);
            let data = local + 30 + u16_at(local + 26) + u16_at(local + 28);
            assert_eq!(&archive[data..data + bytes.len()], bytes);
            assert_eq!(u32_at(at + 16) as u32, crc32(bytes));
            at += 46 + name_length;
        }
    }

    #[test]
    fn the_manifest_launches_the_bridge_from_the_bundle() {
        let manifest = manifest("fascia-viewer.exe", "1.2.3");
        assert_eq!(manifest["manifest_version"], "0.3");
        assert_eq!(manifest["server"]["type"], "binary");
        assert_eq!(
            manifest["server"]["entry_point"],
            "server/fascia-viewer.exe"
        );
        assert_eq!(
            manifest["server"]["mcp_config"]["command"],
            "${__dirname}/server/fascia-viewer.exe"
        );
        assert_eq!(manifest["server"]["mcp_config"]["args"][0], STDIO_FLAG);
        assert!(manifest["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == "export_clip"));
    }

    /// Builds a real extension (bundling this test program as the server)
    /// and reads its manifest back out of the archive.
    #[test]
    fn building_an_extension_bundles_the_manifest_and_program() {
        let exe = std::env::current_exe().unwrap();
        let out = std::env::temp_dir()
            .join("fascia-bundle-test")
            .join("Fascia.mcpb");
        build_extension(&exe, &out, "9.9.9").unwrap();
        let archive = std::fs::read(&out).unwrap();
        let program = std::fs::read(&exe).unwrap();
        assert!(
            archive.len() > program.len(),
            "the program is inside, uncompressed"
        );
        let start = archive
            .windows(13)
            .position(|w| w == b"manifest.json")
            .unwrap()
            + 13;
        let end = start
            + archive[start..]
                .windows(2)
                .position(|w| w == b"\n}")
                .unwrap()
            + 2;
        let manifest: Value = serde_json::from_slice(&archive[start..end]).unwrap();
        assert_eq!(manifest["version"], "9.9.9");
        let name = exe.file_name().unwrap().to_str().unwrap();
        assert_eq!(manifest["server"]["entry_point"], format!("server/{name}"));
    }

    #[test]
    fn the_config_entry_is_valid_json_with_the_program_path() {
        let entry: Value = serde_json::from_str(&desktop_config_entry(Path::new(
            "C:\\Apps\\fascia-viewer.exe",
        )))
        .unwrap();
        assert_eq!(
            entry["mcpServers"]["fascia"]["command"],
            "C:\\Apps\\fascia-viewer.exe"
        );
        assert_eq!(entry["mcpServers"]["fascia"]["args"][0], STDIO_FLAG);
    }
}
