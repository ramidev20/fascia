//! Model-agnostic AI layer for Fascia.
//!
//! An AI model never touches the engine directly and never writes code that
//! runs against it. It's handed a fixed set of typed tools ([`tools`]); each
//! call it makes is parsed and range-checked into a [`Command`] and handed to
//! a [`Host`] — the viewer today, any other front end tomorrow — which
//! applies it and reports back. The chat assistant is just one client of
//! that API.
//!
//! The model behind it is interchangeable: [`provider`] speaks the two wire
//! protocols that cover practically every vendor (OpenAI-compatible chat
//! completions — OpenAI, Gemini, OpenRouter, Ollama, LM Studio, and anything
//! else that mimics it — and Anthropic's Messages API), behind one
//! [`ChatBackend`] trait.
//!
//! - [`tools`] — the tool catalogue, its JSON schemas, and argument parsing.
//! - [`plan`] — the animation plan language: semantic actions on a
//!   timeline, validated before the host compiles them into motion.
//! - [`chat`] — provider-neutral conversation types.
//! - [`provider`] — provider settings, model listing, and the two protocol adapters.
//! - [`oauth`] — "Sign in with OpenRouter" (OAuth PKCE).
//! - [`agent`] — the call-model → run-tools → call-model loop.
//! - [`runner`] — runs a turn on a background thread for a GUI host.
//! - [`mcp`] — an MCP server, so Claude Code (or any MCP client) can use the same tools.

pub mod agent;
pub mod chat;
pub mod mcp;
pub mod oauth;
pub mod plan;
pub mod provider;
pub mod runner;
pub mod tools;

pub use agent::{Agent, AgentEvent, Host, SYSTEM_PROMPT};
pub use chat::{AssistantTurn, ChatBackend, ChatRequest, Message, ToolCall, ToolResult};
pub use plan::AnimationPlan;
pub use provider::{list_models, ModelInfo, ProviderConfig, ProviderKind};
pub use runner::{spawn_turn, HostRequest, Turn, TurnEvent};
pub use tools::{parse_call, tool_specs, Command, ToolSpec};
