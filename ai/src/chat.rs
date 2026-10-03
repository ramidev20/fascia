use crate::tools::ToolSpec;
use serde_json::Value;

/// One tool invocation requested by the model.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    /// The provider's id for the call, echoed back with its result. Some
    /// local models omit it; the adapters synthesize one so results can
    /// always be paired with their call.
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// What came back from running a [`ToolCall`].
#[derive(Debug, Clone, PartialEq)]
pub struct ToolResult {
    pub call_id: String,
    /// JSON text on success, an error description otherwise.
    pub content: String,
    pub is_error: bool,
}

/// A conversation entry, in a shape neutral to any one provider's wire
/// format. The adapters in `provider.rs` translate to and from it.
#[derive(Debug, Clone, PartialEq)]
pub enum Message {
    User(String),
    Assistant {
        text: String,
        tool_calls: Vec<ToolCall>,
    },
    /// Results for every call in the preceding `Assistant` message. Both
    /// protocols reject a tool call that's left unanswered, so the agent
    /// always answers all of them, even when stopped part way.
    ToolResults(Vec<ToolResult>),
}

/// Everything a model needs for one completion.
pub struct ChatRequest<'a> {
    pub system: &'a str,
    pub messages: &'a [Message],
    pub tools: &'a [ToolSpec],
}

/// A model's reply: some text, some tool calls, or both.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AssistantTurn {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
}

/// A model that can hold a tool-using conversation. Implemented once per
/// wire protocol, not once per vendor.
pub trait ChatBackend: Send {
    fn complete(&self, request: &ChatRequest) -> Result<AssistantTurn, String>;
}
