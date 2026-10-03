//! An MCP (Model Context Protocol) server, so Claude Code — or any MCP
//! client — can operate a running Fascia through the same tools the
//! built-in assistant uses.
//!
//! It speaks Streamable HTTP on `http://127.0.0.1:<port>/mcp`, with the
//! `initialize`-handshake protocol revisions (2025-03-26 through
//! 2025-11-25). Clients on the newer handshake-free revision (2026-07-28)
//! detect that from the `400 Bad Request` this returns to their first
//! request and fall back to `initialize`, as that revision specifies.
//!
//! Claude Desktop (like most desktop MCP hosts) launches local servers as
//! a child process speaking over stdin/stdout instead. [`run_stdio_bridge`]
//! is that process: it relays each message to the running app's HTTP
//! endpoint — the same shape as Blender's MCP integration, where a small
//! bridge talks to an add-on inside Blender.
//!
//! Requests are answered with plain `application/json` (no event streams)
//! and no session ids: every tool call is self-contained. Tool calls are
//! handed to the host's thread as [`HostRequest`]s, exactly like the chat
//! assistant's, so the scene is only ever touched from the render loop.

use crate::runner::HostRequest;
use crate::tools::{parse_call, tool_specs};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const DEFAULT_PORT: u16 = 7341;

/// Protocol revisions this server implements, newest first.
const VERSIONS: [&str; 3] = ["2025-11-25", "2025-06-18", "2025-03-26"];

/// How long a tool call may wait for the host (a minimised window can
/// leave the render loop idle for a while).
const HOST_TIMEOUT: Duration = Duration::from_secs(120);

/// What the server tells clients Fascia is and how to use it.
pub const INSTRUCTIONS: &str = "\
Fascia is a character animation editor running on the user's machine; these tools \
operate it live, and the user sees every change in its window. It has a rigged humanoid \
(male or female) with built-in procedural clips, and custom keyframed clips you can \
create and pose by turning joints (world-axis degrees; children follow; feet stay \
attached). Call inspect_scene first, and list_joints before posing. Export clips with \
export_clip: glb for Unity (glTFast package), Unreal, Godot, Blender; bvh for mocap \
tools; fanim for Fascia itself.";

/// A running server. Drop it (or call [`McpServer::stop`]) to stop it.
pub struct McpServer {
    pub port: u16,
    /// Tool calls waiting for the host.
    pub requests: Receiver<HostRequest>,
    /// The last client that said hello: its name and version.
    pub client: Arc<Mutex<Option<String>>>,
    stop: Arc<AtomicBool>,
}

impl McpServer {
    /// Starts listening on `127.0.0.1:port`.
    pub fn start(port: u16, version: &str) -> Result<Self, String> {
        let listener = TcpListener::bind(("127.0.0.1", port))
            .map_err(|e| format!("couldn't listen on port {port}: {e}"))?;
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        let (sender, requests) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let client = Arc::new(Mutex::new(None));
        let context = Arc::new(Context {
            requests: Mutex::new(sender),
            client: client.clone(),
            version: version.to_string(),
        });
        let stopping = stop.clone();
        std::thread::spawn(move || {
            while !stopping.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let context = context.clone();
                        std::thread::spawn(move || serve(stream, &context));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(100)),
                }
            }
        });
        Ok(Self {
            port,
            requests,
            client,
            stop,
        })
    }

    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}/mcp", self.port)
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl Drop for McpServer {
    fn drop(&mut self) {
        self.stop();
    }
}

struct Context {
    requests: Mutex<Sender<HostRequest>>,
    client: Arc<Mutex<Option<String>>>,
    version: String,
}

/// A parsed HTTP request: method, path, lower-cased headers, body.
struct HttpRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpRequest {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }
}

fn read_request(stream: &TcpStream) -> Option<HttpRequest> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).ok()?;
    let mut parts = line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let mut headers = Vec::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).ok()? == 0 {
            break;
        }
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        if let Some((key, value)) = line.split_once(':') {
            headers.push((key.trim().to_ascii_lowercase(), value.trim().to_string()));
        }
    }
    let length: usize = headers
        .iter()
        .find(|(key, _)| key == "content-length")
        .and_then(|(_, value)| value.parse().ok())
        .unwrap_or(0);
    // Generous for a JSON-RPC message, but bounded.
    if length > 16 * 1024 * 1024 {
        return None;
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).ok()?;
    Some(HttpRequest {
        method,
        path,
        headers,
        body,
    })
}

fn write_response(
    mut stream: &TcpStream,
    status: &str,
    body: Option<&Value>,
    extra: &[(&str, &str)],
) {
    let body = body.map(Value::to_string).unwrap_or_default();
    let mut head = format!(
        "HTTP/1.1 {status}\r\nconnection: close\r\ncontent-length: {}\r\n",
        body.len()
    );
    if !body.is_empty() {
        head.push_str("content-type: application/json\r\n");
    }
    for (key, value) in extra {
        head.push_str(&format!("{key}: {value}\r\n"));
    }
    head.push_str("\r\n");
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

/// Whether a browser `Origin` is this machine. Checking it stops web pages
/// from driving the app through DNS rebinding, as the MCP spec requires.
fn local_origin(origin: &str) -> bool {
    let host = origin
        .split("://")
        .nth(1)
        .unwrap_or(origin)
        .split('/')
        .next()
        .unwrap_or_default();
    let host = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or_default(),
        None => host.rsplit_once(':').map_or(host, |(name, _)| name),
    };
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

fn rpc_error(id: &Value, code: i64, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

fn serve(stream: TcpStream, context: &Context) {
    // Accepted sockets inherit the listener's non-blocking mode on some
    // platforms (Windows); a read before the request arrived would fail.
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let Some(request) = read_request(&stream) else {
        return;
    };
    if request.path.split('?').next() != Some("/mcp") {
        write_response(&stream, "404 Not Found", None, &[]);
        return;
    }
    if let Some(origin) = request.header("origin") {
        if !local_origin(origin) {
            write_response(&stream, "403 Forbidden", None, &[]);
            return;
        }
    }
    if request.method != "POST" {
        // No server-initiated stream to offer, and no sessions to end.
        write_response(
            &stream,
            "405 Method Not Allowed",
            None,
            &[("allow", "POST")],
        );
        return;
    }
    let message: Value = match serde_json::from_slice(&request.body) {
        Ok(message) => message,
        Err(_) => {
            let error = rpc_error(&Value::Null, -32700, "Parse error");
            write_response(&stream, "400 Bad Request", Some(&error), &[]);
            return;
        }
    };
    let id = message.get("id").cloned();
    let method = message["method"].as_str().unwrap_or_default();

    // A request from the handshake-free revision: say it isn't spoken here
    // with an error that isn't a recognised modern one, so the client falls
    // back to `initialize`.
    let header_version = request.header("mcp-protocol-version");
    let meta_version =
        message["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"].as_str();
    let modern = method != "initialize"
        && [header_version, meta_version]
            .iter()
            .flatten()
            .any(|v| !VERSIONS.contains(v));
    if modern {
        let error = rpc_error(
            id.as_ref().unwrap_or(&Value::Null),
            -32600,
            &format!(
                "This server speaks MCP {} with an initialize handshake; send initialize first.",
                VERSIONS.join(", ")
            ),
        );
        write_response(&stream, "400 Bad Request", Some(&error), &[]);
        return;
    }

    // Notifications and client responses need no answer.
    let Some(id) = id else {
        write_response(&stream, "202 Accepted", None, &[]);
        return;
    };
    if method.is_empty() {
        write_response(&stream, "202 Accepted", None, &[]);
        return;
    }

    let reply = match method {
        "initialize" => {
            let params = &message["params"];
            let requested = params["protocolVersion"].as_str().unwrap_or_default();
            let version = if VERSIONS.contains(&requested) {
                requested
            } else {
                VERSIONS[0]
            };
            let info = &params["clientInfo"];
            if let Some(name) = info["name"].as_str() {
                let version = info["version"].as_str().unwrap_or_default();
                *context.client.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(format!("{name} {version}").trim().to_string());
            }
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": version,
                    "capabilities": { "tools": { "listChanged": false } },
                    "serverInfo": { "name": "fascia", "title": "Fascia", "version": context.version },
                    "instructions": INSTRUCTIONS,
                },
            })
        }
        "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
        "tools/list" => {
            let tools: Vec<Value> = tool_specs(&[])
                .into_iter()
                .map(|spec| {
                    json!({
                        "name": spec.name,
                        "description": spec.description,
                        "inputSchema": spec.parameters,
                    })
                })
                .collect();
            json!({ "jsonrpc": "2.0", "id": id, "result": { "tools": tools } })
        }
        "tools/call" => {
            let params = &message["params"];
            let name = params["name"].as_str().unwrap_or_default();
            let (text, is_error) = call_tool(context, name, &params["arguments"]);
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "content": [{ "type": "text", "text": text }],
                    "isError": is_error,
                },
            })
        }
        other => rpc_error(&id, -32601, &format!("Method not found: {other}")),
    };
    write_response(&stream, "200 OK", Some(&reply), &[]);
}

/// Runs one tool on the host; returns its output text and whether it failed.
fn call_tool(context: &Context, name: &str, arguments: &Value) -> (String, bool) {
    let parsed = match parse_call(name, arguments) {
        Ok(parsed) => parsed,
        Err(error) => return (format!("Error: {error}"), true),
    };
    let (request, answer) = HostRequest::new(parsed.command);
    let sent = context
        .requests
        .lock()
        .map(|sender| sender.send(request).is_ok())
        .unwrap_or(false);
    if !sent {
        return ("Error: Fascia is shutting down.".into(), true);
    }
    match answer.recv_timeout(HOST_TIMEOUT) {
        Ok(Ok(mut output)) => {
            if !parsed.warnings.is_empty() {
                output = match output {
                    Value::Object(mut map) => {
                        map.insert("warnings".into(), json!(parsed.warnings));
                        Value::Object(map)
                    }
                    other => json!({ "result": other, "warnings": parsed.warnings }),
                };
            }
            (output.to_string(), false)
        }
        Ok(Err(error)) => (format!("Error: {error}"), true),
        Err(_) => (
            "Error: Fascia didn't respond in time (is its window minimised or busy?).".into(),
            true,
        ),
    }
}

/// How long the bridge waits for one reply: longer than the app waits on
/// its own render loop, so the app's timeout message gets through.
const BRIDGE_TIMEOUT: Duration = Duration::from_secs(150);

/// Relays MCP messages between a stdio client (one JSON-RPC message per
/// line on `input`, replies one per line on `output`) and the HTTP endpoint
/// at `url`. When the endpoint can't be reached, `start_app` is called once
/// to launch Fascia and wait for it; it returns whether the app came up.
/// Runs until `input` ends.
pub fn run_stdio_bridge(
    url: &str,
    input: impl BufRead,
    mut output: impl Write,
    start_app: &mut dyn FnMut() -> bool,
) -> std::io::Result<()> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(BRIDGE_TIMEOUT))
        .build()
        .into();
    let mut tried_starting = false;
    for line in input.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let id = serde_json::from_str::<Value>(&line)
            .ok()
            .and_then(|message| message.get("id").cloned());
        let attempt = || {
            agent
                .post(url)
                .header("content-type", "application/json")
                .header("accept", "application/json, text/event-stream")
                .send(line.as_str())
        };
        let mut response = attempt();
        if response.is_err() && !tried_starting {
            tried_starting = true;
            if start_app() {
                response = attempt();
            }
        }
        let reply = match response {
            Ok(mut response) => {
                let body = response.body_mut().read_to_string().unwrap_or_default();
                match serde_json::from_str::<Value>(&body) {
                    // Answers and JSON-RPC errors (including the fallback
                    // signal for newer clients) go back as they are.
                    Ok(message) => Some(message),
                    // A notification's 202, with nothing to say.
                    Err(_) if body.trim().is_empty() => None,
                    Err(_) => id.as_ref().map(|id| {
                        rpc_error(id, -32603, &format!("Fascia answered HTTP {}", response.status().as_u16()))
                    }),
                }
            }
            Err(error) => id.as_ref().map(|id| {
                rpc_error(
                    id,
                    -32603,
                    &format!("Couldn't reach Fascia ({error}). Open Fascia, check MCP is enabled in its MCP menu, and try again."),
                )
            }),
        };
        if let Some(reply) = reply {
            writeln!(output, "{reply}")?;
            output.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::Command;
    use std::io::Read;

    /// Sends one HTTP request; returns the status line and body.
    fn post(port: u16, body: &str, headers: &[(&str, &str)]) -> (String, String) {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        let mut request = format!(
            "POST /mcp HTTP/1.1\r\nhost: 127.0.0.1\r\ncontent-type: application/json\r\naccept: application/json, text/event-stream\r\ncontent-length: {}\r\n",
            body.len()
        );
        for (key, value) in headers {
            request.push_str(&format!("{key}: {value}\r\n"));
        }
        request.push_str("\r\n");
        request.push_str(body);
        stream.write_all(request.as_bytes()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").unwrap();
        (head.lines().next().unwrap().to_string(), body.to_string())
    }

    /// A server on a free port, for one test.
    fn start() -> McpServer {
        McpServer::start(0, "test").unwrap()
    }

    fn answer_one(server: &McpServer, result: Result<Value, String>) -> Command {
        let request = server
            .requests
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        let command = request.command.clone();
        request.respond(result);
        command
    }

    #[test]
    fn handshake_lists_tools_and_records_the_client() {
        let server = start();
        let (status, body) = post(
            server.port,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"claude-code","version":"9.9"}}}"#,
            &[],
        );
        assert_eq!(status, "HTTP/1.1 200 OK");
        let reply: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(reply["result"]["protocolVersion"], "2025-06-18");
        assert!(reply["result"]["capabilities"]["tools"].is_object());
        assert_eq!(
            server.client.lock().unwrap().as_deref(),
            Some("claude-code 9.9")
        );

        let (status, body) = post(
            server.port,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            &[],
        );
        assert_eq!(status, "HTTP/1.1 202 Accepted");
        assert!(body.is_empty());

        let (_, body) = post(
            server.port,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
            &[("mcp-protocol-version", "2025-06-18")],
        );
        let reply: Value = serde_json::from_str(&body).unwrap();
        let tools = reply["result"]["tools"].as_array().unwrap();
        assert!(tools
            .iter()
            .any(|t| t["name"] == "set_keyframe" && t["inputSchema"]["type"] == "object"));
    }

    #[test]
    fn tool_calls_reach_the_host_and_errors_come_back_as_tool_errors() {
        let server = start();
        let port = server.port;
        let call = std::thread::spawn(move || {
            post(
                port,
                r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"play_animation","arguments":{"clip":"Walk","speed":9}}}"#,
                &[],
            )
        });
        let command = answer_one(&server, Ok(json!({ "playing": "Walk" })));
        assert_eq!(command.tool_name(), "play_animation");
        let (_, body) = call.join().unwrap();
        let reply: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(reply["result"]["isError"], false);
        let text = reply["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("Walk") && text.contains("clamped"), "{text}");

        // A failing host answer, and an unknown tool (which never reaches it).
        let call = std::thread::spawn(move || {
            post(
                port,
                r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"select_joint","arguments":{"joint":"Tail"}}}"#,
                &[],
            )
        });
        answer_one(&server, Err("no joint named Tail".into()));
        let reply: Value = serde_json::from_str(&call.join().unwrap().1).unwrap();
        assert_eq!(reply["result"]["isError"], true);

        let (_, body) = post(
            port,
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"rm_rf","arguments":{}}}"#,
            &[],
        );
        let reply: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(reply["result"]["isError"], true);
    }

    #[test]
    fn modern_requests_get_the_fallback_signal() {
        let server = start();
        let (status, body) = post(
            server.port,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28"}}}"#,
            &[("mcp-protocol-version", "2026-07-28")],
        );
        assert_eq!(status, "HTTP/1.1 400 Bad Request");
        let reply: Value = serde_json::from_str(&body).unwrap();
        // Not -32022 (UnsupportedProtocolVersionError), which would mark this
        // as a modern server.
        assert_eq!(reply["error"]["code"], -32600);
    }

    #[test]
    fn foreign_origins_and_other_methods_are_refused() {
        let server = start();
        let (status, _) = post(
            server.port,
            r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#,
            &[("origin", "https://evil.example")],
        );
        assert_eq!(status, "HTTP/1.1 403 Forbidden");
        let (status, _) = post(
            server.port,
            r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#,
            &[("origin", "http://localhost:5173")],
        );
        assert_eq!(status, "HTTP/1.1 200 OK");

        let mut stream = TcpStream::connect(("127.0.0.1", server.port)).unwrap();
        stream
            .write_all(b"GET /mcp HTTP/1.1\r\nhost: x\r\n\r\n")
            .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 405"), "{response}");
    }

    /// A client that connects and only then writes its request (a slow or
    /// busy client) must still be heard: accepted sockets can inherit the
    /// listener's non-blocking mode, which made such reads fail at once.
    #[test]
    fn requests_that_arrive_after_the_connection_are_still_read() {
        let server = start();
        let mut stream = TcpStream::connect(("127.0.0.1", server.port)).unwrap();
        std::thread::sleep(Duration::from_millis(300));
        let body = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        let request = format!(
            "POST /mcp HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(request.as_bytes()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
    }

    #[test]
    fn the_stdio_bridge_relays_requests_and_drops_notification_acks() {
        let server = start();
        let url = server.url();
        let input = [
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"claude-desktop","version":"1"}}}"#,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            "",
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"inspect_scene","arguments":{}}}"#,
        ]
        .join("\n");
        // The host answers the one tool call on another thread.
        let host = std::thread::spawn(move || {
            let request = server
                .requests
                .recv_timeout(Duration::from_secs(10))
                .unwrap();
            assert_eq!(request.command, Command::InspectScene);
            request.respond(Ok(json!({ "scene": "ok" })));
            server
        });
        let mut output = Vec::new();
        let mut started = false;
        run_stdio_bridge(&url, input.as_bytes(), &mut output, &mut || {
            started = true;
            true
        })
        .unwrap();
        let server = host.join().unwrap();
        assert!(!started, "the app was already running");
        assert_eq!(
            server.client.lock().unwrap().as_deref(),
            Some("claude-desktop 1")
        );

        let replies: Vec<Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(
            replies.len(),
            2,
            "one reply per request; none for the notification"
        );
        assert_eq!(replies[0]["id"], 1);
        assert_eq!(replies[1]["result"]["isError"], false);
    }

    #[test]
    fn the_stdio_bridge_starts_the_app_once_and_explains_when_it_cant() {
        // Nothing listens on this port.
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let url = format!("http://127.0.0.1:{port}/mcp");
        let input = [
            r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#,
        ]
        .join("\n");
        let mut output = Vec::new();
        let mut attempts = 0;
        run_stdio_bridge(&url, input.as_bytes(), &mut output, &mut || {
            attempts += 1;
            false
        })
        .unwrap();
        assert_eq!(attempts, 1, "launching is tried once, not per message");
        let text = String::from_utf8(output).unwrap();
        let first: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert_eq!(first["id"], 1);
        assert!(first["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Couldn't reach Fascia"));
        assert_eq!(text.lines().count(), 2);
    }

    #[test]
    fn local_origins_are_recognised() {
        assert!(local_origin("http://localhost:3000"));
        assert!(local_origin("http://127.0.0.1"));
        assert!(local_origin("http://[::1]:8080"));
        assert!(!local_origin("http://localhost.evil.com"));
        assert!(!local_origin("null"));
    }
}
