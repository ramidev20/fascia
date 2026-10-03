use crate::chat::{AssistantTurn, ChatBackend, ChatRequest, Message, ToolCall};
use serde_json::{json, Value};
use std::time::Duration;

/// Which service the assistant talks to. Seven choices, but only two wire
/// protocols: everything except Anthropic speaks OpenAI-style chat
/// completions (Gemini and the local runners all ship a compatible endpoint).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderKind {
    OpenAi,
    Anthropic,
    Google,
    OpenRouter,
    Ollama,
    LmStudio,
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protocol {
    OpenAiChat,
    AnthropicMessages,
}

impl ProviderKind {
    pub const ALL: [ProviderKind; 7] = [
        ProviderKind::OpenAi,
        ProviderKind::Anthropic,
        ProviderKind::Google,
        ProviderKind::OpenRouter,
        ProviderKind::Ollama,
        ProviderKind::LmStudio,
        ProviderKind::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ProviderKind::OpenAi => "OpenAI",
            ProviderKind::Anthropic => "Anthropic",
            ProviderKind::Google => "Google Gemini",
            ProviderKind::OpenRouter => "OpenRouter",
            ProviderKind::Ollama => "Ollama (local)",
            ProviderKind::LmStudio => "LM Studio (local)",
            ProviderKind::Custom => "Custom OpenAI-compatible",
        }
    }

    pub fn protocol(self) -> Protocol {
        match self {
            ProviderKind::Anthropic => Protocol::AnthropicMessages,
            _ => Protocol::OpenAiChat,
        }
    }

    pub fn default_base_url(self) -> &'static str {
        match self {
            ProviderKind::OpenAi => "https://api.openai.com/v1",
            ProviderKind::Anthropic => "https://api.anthropic.com",
            ProviderKind::Google => "https://generativelanguage.googleapis.com/v1beta/openai",
            ProviderKind::OpenRouter => "https://openrouter.ai/api/v1",
            ProviderKind::Ollama => "http://localhost:11434/v1",
            ProviderKind::LmStudio => "http://localhost:1234/v1",
            ProviderKind::Custom => "http://localhost:8080/v1",
        }
    }

    /// A model to start from, where there's a sensible one. Model names
    /// churn quickly, so most providers leave it to the user (see
    /// `model_hint`).
    pub fn default_model(self) -> &'static str {
        match self {
            ProviderKind::Anthropic => "claude-sonnet-5-5",
            _ => "",
        }
    }

    /// Placeholder text for the model field.
    pub fn model_hint(self) -> &'static str {
        match self {
            ProviderKind::OpenAi => "model id from platform.openai.com",
            ProviderKind::Anthropic => "e.g. claude-sonnet-5-5",
            ProviderKind::Google => "e.g. a gemini-*-flash model",
            ProviderKind::OpenRouter => "vendor/model, e.g. qwen/qwen3-coder",
            ProviderKind::Ollama => "a tool-capable model, e.g. qwen3",
            ProviderKind::LmStudio => "the loaded model's id",
            ProviderKind::Custom => "model id",
        }
    }

    /// Environment variable an empty API key field falls back to.
    pub fn api_key_env(self) -> Option<&'static str> {
        match self {
            ProviderKind::OpenAi => Some("OPENAI_API_KEY"),
            ProviderKind::Anthropic => Some("ANTHROPIC_API_KEY"),
            ProviderKind::Google => Some("GEMINI_API_KEY"),
            ProviderKind::OpenRouter => Some("OPENROUTER_API_KEY"),
            ProviderKind::Ollama | ProviderKind::LmStudio | ProviderKind::Custom => None,
        }
    }

    /// Local runners and custom servers usually need no key.
    pub fn requires_api_key(self) -> bool {
        self.api_key_env().is_some()
    }

    /// Short name for configuration, as `FASCIA_AI_PROVIDER` takes it.
    pub fn id(self) -> &'static str {
        match self {
            ProviderKind::OpenAi => "openai",
            ProviderKind::Anthropic => "anthropic",
            ProviderKind::Google => "google",
            ProviderKind::OpenRouter => "openrouter",
            ProviderKind::Ollama => "ollama",
            ProviderKind::LmStudio => "lmstudio",
            ProviderKind::Custom => "custom",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.id().eq_ignore_ascii_case(id.trim()))
    }
}

/// Everything needed to reach a model. Nothing here is persisted: keys
/// live in memory for the session, or come from the environment.
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderConfig {
    pub kind: ProviderKind,
    pub model: String,
    pub api_key: String,
    pub base_url: String,
}

impl ProviderConfig {
    pub fn new(kind: ProviderKind) -> Self {
        Self {
            kind,
            model: kind.default_model().to_string(),
            api_key: String::new(),
            base_url: kind.default_base_url().to_string(),
        }
    }

    /// Settings from `FASCIA_AI_PROVIDER` (e.g. `ollama`), with optional
    /// `FASCIA_AI_MODEL` and `FASCIA_AI_BASE_URL` overriding the provider's
    /// defaults — so a preferred setup survives restarts without a settings
    /// file. `None` if the provider variable is unset or unrecognised.
    pub fn from_env() -> Option<Self> {
        let var = |name: &str| {
            std::env::var(name)
                .ok()
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
        };
        let mut config = Self::new(ProviderKind::from_id(&var("FASCIA_AI_PROVIDER")?)?);
        if let Some(model) = var("FASCIA_AI_MODEL") {
            config.model = model;
        }
        if let Some(url) = var("FASCIA_AI_BASE_URL") {
            config.base_url = url;
        }
        Some(config)
    }

    /// The key to send: the field if filled in, else the provider's
    /// environment variable.
    pub fn resolved_api_key(&self) -> Option<String> {
        let typed = self.api_key.trim();
        if !typed.is_empty() {
            return Some(typed.to_string());
        }
        self.kind
            .api_key_env()
            .and_then(|var| std::env::var(var).ok())
            .map(|key| key.trim().to_string())
            .filter(|key| !key.is_empty())
    }

    /// Checks the settings and builds the backend for this provider's
    /// protocol.
    pub fn backend(&self) -> Result<Box<dyn ChatBackend>, String> {
        let model = self.model.trim();
        if model.is_empty() {
            return Err(format!(
                "Set a model for {} ({}).",
                self.kind.label(),
                self.kind.model_hint()
            ));
        }
        let base_url = self.base_url.trim().trim_end_matches('/');
        if base_url.is_empty() {
            return Err("Set the provider's base URL.".into());
        }
        let api_key = self.resolved_api_key();
        if api_key.is_none() && self.kind.requires_api_key() {
            let env = self.kind.api_key_env().unwrap_or_default();
            return Err(format!(
                "{} needs an API key: enter one, or set {env}.",
                self.kind.label()
            ));
        }
        Ok(match self.kind.protocol() {
            Protocol::OpenAiChat => Box::new(OpenAiCompatible {
                url: format!("{base_url}/chat/completions"),
                model: model.to_string(),
                api_key,
            }),
            Protocol::AnthropicMessages => Box::new(Anthropic {
                url: format!("{base_url}/v1/messages"),
                model: model.to_string(),
                api_key: api_key.unwrap_or_default(),
            }),
        })
    }
}

/// Generous: local models on a laptop can take a long while per turn.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);
/// Listing models should be quick; a hung server shouldn't leave the picker
/// spinning for minutes.
const LIST_TIMEOUT: Duration = Duration::from_secs(20);

pub(crate) fn post_json(
    url: &str,
    headers: &[(&str, &str)],
    body: &Value,
) -> Result<Value, String> {
    request_json(url, headers, Some(body), REQUEST_TIMEOUT)
}

fn get_json(url: &str, headers: &[(&str, &str)]) -> Result<Value, String> {
    request_json(url, headers, None, LIST_TIMEOUT)
}

/// POSTs `body` as JSON (or GETs, without one) and parses the JSON reply,
/// turning error statuses into the provider's own explanation.
fn request_json(
    url: &str,
    headers: &[(&str, &str)],
    body: Option<&Value>,
    timeout: Duration,
) -> Result<Value, String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        // Keep error bodies: they carry the provider's actual explanation.
        .http_status_as_error(false)
        .timeout_global(Some(timeout))
        .build()
        .into();
    let sent = match body {
        Some(body) => {
            let mut request = agent.post(url).header("content-type", "application/json");
            for (name, value) in headers {
                request = request.header(*name, *value);
            }
            request.send(body.to_string())
        }
        None => {
            let mut request = agent.get(url);
            for (name, value) in headers {
                request = request.header(*name, *value);
            }
            request.call()
        }
    };
    let mut response = sent.map_err(|e| format!("couldn't reach {url}: {e}"))?;
    let status = response.status();
    let text = response
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("error reading the response from {url}: {e}"))?;
    if !status.is_success() {
        let detail = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| {
                let error = &v["error"];
                error["message"]
                    .as_str()
                    .or_else(|| error.as_str())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| text.chars().take(500).collect());
        return Err(format!("{} from the provider: {detail}", status.as_u16()));
    }
    serde_json::from_str(&text).map_err(|e| format!("the provider sent invalid JSON: {e}"))
}

/// A model a provider offers, for the model picker.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    /// Human name, where the provider gives one.
    pub name: Option<String>,
    /// Whether it accepts tool calls: `None` when the provider doesn't say.
    pub tools: Option<bool>,
    /// Free to use (OpenRouter's `:free` and zero-priced models).
    pub free: bool,
}

/// Lists the models `config`'s provider offers. Only the provider and
/// connection settings matter; the model field is ignored.
pub fn list_models(config: &ProviderConfig) -> Result<Vec<ModelInfo>, String> {
    let base_url = config.base_url.trim().trim_end_matches('/');
    let key = config.resolved_api_key();
    let response = match config.kind.protocol() {
        Protocol::AnthropicMessages => {
            let key = key.ok_or("Add an API key to list Anthropic's models.")?;
            get_json(
                &format!("{base_url}/v1/models?limit=1000"),
                &[("x-api-key", &key), ("anthropic-version", "2023-06-01")],
            )?
        }
        Protocol::OpenAiChat => {
            if key.is_none()
                && config.kind.requires_api_key()
                && config.kind != ProviderKind::OpenRouter
            {
                return Err(format!(
                    "Add an API key to list {}'s models.",
                    config.kind.label()
                ));
            }
            let auth = key.map(|key| format!("Bearer {key}"));
            let headers: Vec<(&str, &str)> = auth
                .as_deref()
                .map(|value| ("authorization", value))
                .into_iter()
                .collect();
            get_json(&format!("{base_url}/models"), &headers)?
        }
    };
    Ok(parse_models(config.kind, &response))
}

/// Model ids that are plainly not chat models, which OpenAI's list mixes in.
const NOT_CHAT: [&str; 10] = [
    "embedding",
    "tts",
    "whisper",
    "dall-e",
    "moderation",
    "transcribe",
    "image",
    "audio",
    "realtime",
    "davinci",
];

pub fn parse_models(kind: ProviderKind, response: &Value) -> Vec<ModelInfo> {
    let entries = response["data"]
        .as_array()
        .or_else(|| response["models"].as_array())
        .cloned()
        .unwrap_or_default();
    let mut models: Vec<ModelInfo> = entries
        .iter()
        .filter_map(|entry| {
            // Gemini's compatible endpoint prefixes ids with "models/", but
            // chat requests take them without.
            let id = entry["id"]
                .as_str()
                .or_else(|| entry["name"].as_str())?
                .trim_start_matches("models/")
                .to_string();
            let name = entry["display_name"]
                .as_str()
                .or_else(|| entry["name"].as_str())
                .filter(|name| *name != id && !name.starts_with("models/"))
                .map(str::to_string);
            let tools = entry["supported_parameters"]
                .as_array()
                .map(|params| params.iter().any(|p| p == "tools"));
            let free = id.ends_with(":free")
                || (entry["pricing"]["prompt"].as_str() == Some("0")
                    && entry["pricing"]["completion"].as_str() == Some("0"));
            Some(ModelInfo {
                id,
                name,
                tools,
                free,
            })
        })
        .filter(|model| {
            kind != ProviderKind::OpenAi || !NOT_CHAT.iter().any(|word| model.id.contains(word))
        })
        .collect();
    // Tool-capable first (the assistant needs tools), then by id.
    models.sort_by(|a, b| {
        (a.tools == Some(false))
            .cmp(&(b.tools == Some(false)))
            .then_with(|| a.id.cmp(&b.id))
    });
    models.dedup_by(|a, b| a.id == b.id);
    models
}

/// Drops `<think>…</think>` reasoning that some local models (Qwen,
/// DeepSeek) inline at the start of their reply text.
fn strip_thinking(text: &str) -> String {
    let mut text = text;
    let mut out = String::new();
    while let Some(start) = text.find("<think>") {
        out.push_str(&text[..start]);
        match text[start..].find("</think>") {
            Some(end) => text = &text[start + end + "</think>".len()..],
            None => {
                text = "";
                break;
            }
        }
    }
    out.push_str(text);
    out.trim().to_string()
}

/// OpenAI chat completions with function calling, and everything that
/// imitates it.
pub struct OpenAiCompatible {
    url: String,
    model: String,
    api_key: Option<String>,
}

impl ChatBackend for OpenAiCompatible {
    fn complete(&self, request: &ChatRequest) -> Result<AssistantTurn, String> {
        let body = openai_request_body(&self.model, request);
        let auth = self.api_key.as_ref().map(|key| format!("Bearer {key}"));
        let headers: Vec<(&str, &str)> = auth
            .as_deref()
            .map(|value| ("authorization", value))
            .into_iter()
            .collect();
        parse_openai_response(&post_json(&self.url, &headers, &body)?)
    }
}

pub fn openai_request_body(model: &str, request: &ChatRequest) -> Value {
    let mut messages = vec![json!({ "role": "system", "content": request.system })];
    for message in request.messages {
        match message {
            Message::User(text) => messages.push(json!({ "role": "user", "content": text })),
            Message::Assistant { text, tool_calls } => {
                let mut entry = json!({
                    "role": "assistant",
                    "content": if text.is_empty() { Value::Null } else { json!(text) },
                });
                if !tool_calls.is_empty() {
                    entry["tool_calls"] = tool_calls
                        .iter()
                        .map(|call| {
                            json!({
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": call.arguments.to_string(),
                                },
                            })
                        })
                        .collect();
                }
                messages.push(entry);
            }
            Message::ToolResults(results) => {
                for result in results {
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": result.call_id,
                        "content": result.content,
                    }));
                }
            }
        }
    }
    let tools: Vec<Value> = request
        .tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            })
        })
        .collect();
    json!({ "model": model, "messages": messages, "tools": tools })
}

pub fn parse_openai_response(response: &Value) -> Result<AssistantTurn, String> {
    let message = &response["choices"][0]["message"];
    if message.is_null() {
        return Err(format!("unexpected response shape: {response}"));
    }
    let text = match &message["content"] {
        Value::String(text) => text.clone(),
        // Some servers send content as a list of parts.
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    };
    let tool_calls = message["tool_calls"]
        .as_array()
        .map(|calls| {
            calls
                .iter()
                .enumerate()
                .map(|(i, call)| {
                    let function = &call["function"];
                    let arguments = match &function["arguments"] {
                        // The spec says a JSON string; Ollama and some others
                        // send an object. An unparsable string is passed on
                        // as-is, so the parser can tell the model.
                        Value::String(raw) if raw.trim().is_empty() => json!({}),
                        Value::String(raw) => {
                            serde_json::from_str(raw).unwrap_or_else(|_| json!(raw))
                        }
                        other => other.clone(),
                    };
                    ToolCall {
                        id: call["id"]
                            .as_str()
                            .filter(|id| !id.is_empty())
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("call_{i}")),
                        name: function["name"].as_str().unwrap_or_default().to_string(),
                        arguments,
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(AssistantTurn {
        text: strip_thinking(&text),
        tool_calls,
    })
}

/// Anthropic's Messages API with tool use.
pub struct Anthropic {
    url: String,
    model: String,
    api_key: String,
}

impl ChatBackend for Anthropic {
    fn complete(&self, request: &ChatRequest) -> Result<AssistantTurn, String> {
        let body = anthropic_request_body(&self.model, request);
        let headers = [
            ("x-api-key", self.api_key.as_str()),
            ("anthropic-version", "2023-06-01"),
        ];
        parse_anthropic_response(&post_json(&self.url, &headers, &body)?)
    }
}

pub fn anthropic_request_body(model: &str, request: &ChatRequest) -> Value {
    // Roles must alternate. Tool results travel as a user message, so a
    // user message straight after them (e.g. after a stopped turn) is
    // merged into the same one rather than sent back to back.
    let mut messages: Vec<Value> = Vec::new();
    let mut push = |role: &str, blocks: Vec<Value>| {
        if blocks.is_empty() {
            return;
        }
        match messages.last_mut() {
            Some(last) if last["role"] == role => {
                last["content"]
                    .as_array_mut()
                    .expect("content is always a block list")
                    .extend(blocks);
            }
            _ => messages.push(json!({ "role": role, "content": blocks })),
        }
    };
    for message in request.messages {
        match message {
            Message::User(text) => push("user", vec![json!({ "type": "text", "text": text })]),
            Message::Assistant { text, tool_calls } => {
                let mut blocks = Vec::new();
                if !text.trim().is_empty() {
                    blocks.push(json!({ "type": "text", "text": text }));
                }
                for call in tool_calls {
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": if call.arguments.is_object() { call.arguments.clone() } else { json!({}) },
                    }));
                }
                push("assistant", blocks);
            }
            Message::ToolResults(results) => push(
                "user",
                results
                    .iter()
                    .map(|result| {
                        json!({
                            "type": "tool_result",
                            "tool_use_id": result.call_id,
                            "content": result.content,
                            "is_error": result.is_error,
                        })
                    })
                    .collect(),
            ),
        }
    }
    let tools: Vec<Value> = request
        .tools
        .iter()
        .map(|tool| {
            json!({
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            })
        })
        .collect();
    json!({
        "model": model,
        "max_tokens": 4096,
        "system": request.system,
        "messages": messages,
        "tools": tools,
    })
}

pub fn parse_anthropic_response(response: &Value) -> Result<AssistantTurn, String> {
    let blocks = response["content"]
        .as_array()
        .ok_or_else(|| format!("unexpected response shape: {response}"))?;
    let mut turn = AssistantTurn::default();
    for block in blocks {
        match block["type"].as_str() {
            Some("text") => turn
                .text
                .push_str(block["text"].as_str().unwrap_or_default()),
            Some("tool_use") => turn.tool_calls.push(ToolCall {
                id: block["id"].as_str().unwrap_or_default().to_string(),
                name: block["name"].as_str().unwrap_or_default().to_string(),
                arguments: block["input"].clone(),
            }),
            _ => {}
        }
    }
    turn.text = turn.text.trim().to_string();
    Ok(turn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::ToolResult;
    use crate::tools::tool_specs;

    fn conversation() -> Vec<Message> {
        vec![
            Message::User("make it windy".into()),
            Message::Assistant {
                text: "Checking first.".into(),
                tool_calls: vec![ToolCall {
                    id: "call_a".into(),
                    name: "inspect_scene".into(),
                    arguments: json!({}),
                }],
            },
            Message::ToolResults(vec![ToolResult {
                call_id: "call_a".into(),
                content: "{\"ok\":true}".into(),
                is_error: false,
            }]),
            Message::User("and slower".into()),
        ]
    }

    #[test]
    fn openai_body_round_trips_tool_calls_and_results() {
        let messages = conversation();
        let tools = tool_specs(&["Walk"]);
        let request = ChatRequest {
            system: "sys",
            messages: &messages,
            tools: &tools,
        };
        let body = openai_request_body("m", &request);
        let sent = body["messages"].as_array().unwrap();
        assert_eq!(sent[0]["role"], "system");
        assert_eq!(sent[2]["tool_calls"][0]["function"]["arguments"], "{}");
        assert_eq!(sent[3]["role"], "tool");
        assert_eq!(sent[3]["tool_call_id"], "call_a");
        assert_eq!(sent[4]["role"], "user");
        assert_eq!(body["tools"].as_array().unwrap().len(), tools.len());
        assert_eq!(body["tools"][0]["type"], "function");
    }

    #[test]
    fn openai_response_accepts_string_or_object_arguments_and_missing_ids() {
        let response = json!({ "choices": [{ "message": {
            "content": "<think>hmm</think>On it.",
            "tool_calls": [
                { "id": "x", "type": "function", "function": { "name": "simulate", "arguments": "{\"seconds\":2}" } },
                { "function": { "name": "set_view", "arguments": { "ghosts": true } } },
            ],
        }}]});
        let turn = parse_openai_response(&response).unwrap();
        assert_eq!(turn.text, "On it.");
        assert_eq!(turn.tool_calls[0].arguments, json!({ "seconds": 2 }));
        assert_eq!(turn.tool_calls[1].id, "call_1");
        assert_eq!(turn.tool_calls[1].arguments, json!({ "ghosts": true }));
    }

    #[test]
    fn anthropic_body_merges_user_turns_and_maps_tool_blocks() {
        let messages = conversation();
        let tools = tool_specs(&["Walk"]);
        let request = ChatRequest {
            system: "sys",
            messages: &messages,
            tools: &tools,
        };
        let body = anthropic_request_body("m", &request);
        let sent = body["messages"].as_array().unwrap();
        // user, assistant, user (tool_result + the follow-up text merged).
        assert_eq!(sent.len(), 3);
        assert_eq!(sent[1]["content"][1]["type"], "tool_use");
        assert_eq!(sent[2]["content"][0]["type"], "tool_result");
        assert_eq!(sent[2]["content"][0]["tool_use_id"], "call_a");
        assert_eq!(sent[2]["content"][1]["text"], "and slower");
        assert_eq!(body["system"], "sys");
        assert!(body["tools"][0]["input_schema"].is_object());
    }

    #[test]
    fn anthropic_response_collects_text_and_tool_use() {
        let response = json!({ "content": [
            { "type": "text", "text": "Sure." },
            { "type": "tool_use", "id": "toolu_1", "name": "play_animation", "input": { "clip": "Walk" } },
        ], "stop_reason": "tool_use" });
        let turn = parse_anthropic_response(&response).unwrap();
        assert_eq!(turn.text, "Sure.");
        assert_eq!(turn.tool_calls[0].id, "toolu_1");
        assert_eq!(turn.tool_calls[0].arguments, json!({ "clip": "Walk" }));
    }

    #[test]
    fn model_lists_are_parsed_sorted_and_filtered() {
        let openrouter = json!({ "data": [
            { "id": "z/chat-only", "name": "Chat Only", "supported_parameters": ["temperature"],
              "pricing": { "prompt": "0.000001", "completion": "0.000002" } },
            { "id": "qwen/qwen3:free", "name": "Qwen 3 (free)", "supported_parameters": ["tools"],
              "pricing": { "prompt": "0", "completion": "0" } },
        ]});
        let models = parse_models(ProviderKind::OpenRouter, &openrouter);
        assert_eq!(
            models[0].id, "qwen/qwen3:free",
            "tool-capable models come first"
        );
        assert!(models[0].free && models[0].tools == Some(true));
        assert_eq!(models[1].tools, Some(false));

        let gemini = json!({ "data": [{ "id": "models/gemini-x-flash", "object": "model" }] });
        assert_eq!(
            parse_models(ProviderKind::Google, &gemini)[0].id,
            "gemini-x-flash"
        );

        let openai = json!({ "data": [{ "id": "gpt-x" }, { "id": "text-embedding-3-small" }, { "id": "whisper-1" }] });
        let ids: Vec<_> = parse_models(ProviderKind::OpenAi, &openai)
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(ids, vec!["gpt-x"]);
    }

    #[test]
    fn provider_ids_round_trip() {
        for kind in ProviderKind::ALL {
            assert_eq!(ProviderKind::from_id(kind.id()), Some(kind));
        }
        assert_eq!(
            ProviderKind::from_id(" LMStudio "),
            Some(ProviderKind::LmStudio)
        );
        assert_eq!(ProviderKind::from_id("skynet"), None);
    }

    #[test]
    fn missing_settings_are_explained() {
        let mut config = ProviderConfig::new(ProviderKind::Ollama);
        assert!(config.backend().err().unwrap().contains("model"));
        config.model = "qwen3".into();
        assert!(config.backend().is_ok(), "local providers need no key");
    }

    #[test]
    fn openai_backend_talks_http_with_bearer_auth() {
        let reply = json!({ "choices": [{ "message": { "content": "Done." } }] }).to_string();
        let (url, server) = test_server::serve(vec![("200 OK", reply)]);
        let config = ProviderConfig {
            kind: ProviderKind::Custom,
            model: "local-model".into(),
            api_key: "secret".into(),
            base_url: url,
        };
        let messages = vec![Message::User("hi".into())];
        let tools = tool_specs(&["Walk"]);
        let turn = config
            .backend()
            .unwrap()
            .complete(&ChatRequest {
                system: "sys",
                messages: &messages,
                tools: &tools,
            })
            .unwrap();
        assert_eq!(turn.text, "Done.");
        let request = server.join().unwrap().remove(0);
        assert!(request.starts_with("POST /chat/completions"), "{request}");
        assert!(request
            .to_ascii_lowercase()
            .contains("authorization: bearer secret"));
        assert!(request.contains("\"model\":\"local-model\""));
    }

    #[test]
    fn provider_errors_surface_their_message() {
        let reply = json!({ "type": "error", "error": { "type": "invalid_request_error", "message": "model not found" } }).to_string();
        let (url, server) = test_server::serve(vec![("404 Not Found", reply)]);
        let config = ProviderConfig {
            kind: ProviderKind::Anthropic,
            model: "nope".into(),
            api_key: "k".into(),
            base_url: url,
        };
        let messages = vec![Message::User("hi".into())];
        let error = config
            .backend()
            .unwrap()
            .complete(&ChatRequest {
                system: "sys",
                messages: &messages,
                tools: &[],
            })
            .unwrap_err();
        assert_eq!(error, "404 from the provider: model not found");
        let request = server.join().unwrap().remove(0);
        assert!(request.starts_with("POST /v1/messages"));
        assert!(request.to_ascii_lowercase().contains("x-api-key: k"));
    }
}

/// A throwaway HTTP server for tests: answers each connection with the
/// next canned response and hands back the raw requests it received.
#[cfg(test)]
pub(crate) mod test_server {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::thread::JoinHandle;

    pub fn serve(responses: Vec<(&'static str, String)>) -> (String, JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut requests = Vec::new();
            for (status, body) in responses {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream);
                let mut head = String::new();
                let mut content_length = 0;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        content_length = value.trim().parse().unwrap();
                    }
                    head.push_str(&line);
                    if line == "\r\n" {
                        break;
                    }
                }
                let mut request_body = vec![0; content_length];
                reader.read_exact(&mut request_body).unwrap();
                let response = format!(
                    "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                reader.get_mut().write_all(response.as_bytes()).unwrap();
                requests.push(head + &String::from_utf8(request_body).unwrap());
            }
            requests
        });
        (url, handle)
    }
}
