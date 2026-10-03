use crate::agent::{Agent, AgentEvent, Host};
use crate::chat::Message;
use crate::provider::ProviderConfig;
use crate::tools::{Command, ToolSpec};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

/// Most model calls a single user turn may make.
pub const MAX_STEPS: usize = 16;

/// A command the model wants applied. The scene lives on the host's thread
/// (the viewer's render loop), so the turn's worker thread sends each one
/// over and waits for [`HostRequest::respond`].
pub struct HostRequest {
    pub command: Command,
    reply: Sender<Result<Value, String>>,
}

impl HostRequest {
    /// A request to apply `command`, and where the host's answer arrives.
    pub fn new(command: Command) -> (Self, Receiver<Result<Value, String>>) {
        let (reply, answer) = channel();
        (Self { command, reply }, answer)
    }

    pub fn respond(self, result: Result<Value, String>) {
        // The worker may have gone (it gave up); nothing to do then.
        let _ = self.reply.send(result);
    }
}

/// What a running turn reports back.
pub enum TurnEvent {
    Agent(AgentEvent),
    /// The turn is over. `history` is the conversation including this turn,
    /// to pass to the next one; `error` says why it ended early, if it did.
    Finished {
        history: Vec<Message>,
        error: Option<String>,
    },
}

/// A turn running on a background thread. Poll `requests` and `events`
/// every frame; the turn is over once `TurnEvent::Finished` arrives.
pub struct Turn {
    pub events: Receiver<TurnEvent>,
    pub requests: Receiver<HostRequest>,
    cancel: Arc<AtomicBool>,
}

impl Turn {
    /// Asks the turn to stop. It finishes the request in flight (HTTP calls
    /// can't be interrupted), answers any pending tool calls as "not run",
    /// and then sends `Finished`.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

/// Forwards commands from the worker thread to the host's thread.
struct ChannelHost {
    requests: Sender<HostRequest>,
}

impl Host for ChannelHost {
    fn execute(&mut self, command: &Command) -> Result<Value, String> {
        let (request, response) = HostRequest::new(command.clone());
        self.requests
            .send(request)
            .map_err(|_| "the host has shut down".to_string())?;
        response
            .recv()
            .map_err(|_| "the host dropped the request".to_string())?
    }
}

/// Starts a turn: appends `user_text` to `history` and runs the agent loop
/// on a new thread against the model `config` describes.
pub fn spawn_turn(
    config: ProviderConfig,
    system: String,
    tools: Vec<ToolSpec>,
    mut history: Vec<Message>,
    user_text: String,
) -> Turn {
    let (event_tx, events) = channel();
    let (request_tx, requests) = channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let worker_cancel = cancel.clone();

    std::thread::spawn(move || {
        history.push(Message::User(user_text));
        let error = match config.backend() {
            Err(error) => {
                // Never reached the model; don't leave the message dangling.
                history.pop();
                Some(error)
            }
            Ok(backend) => {
                let agent = Agent {
                    backend: backend.as_ref(),
                    system: &system,
                    tools: &tools,
                    max_steps: MAX_STEPS,
                };
                let mut host = ChannelHost {
                    requests: request_tx,
                };
                agent
                    .run_turn(&mut history, &mut host, &worker_cancel, &mut |event| {
                        let _ = event_tx.send(TurnEvent::Agent(event));
                    })
                    .err()
            }
        };
        let _ = event_tx.send(TurnEvent::Finished { history, error });
    });

    Turn {
        events,
        requests,
        cancel,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{test_server, ProviderKind};
    use crate::tools::tool_specs;
    use serde_json::json;

    /// Polls a turn the way a GUI host does each frame, answering commands
    /// with `execute`, until it finishes.
    fn drive(
        turn: Turn,
        mut execute: impl FnMut(&Command) -> Result<Value, String>,
    ) -> (Vec<AgentEvent>, Vec<Message>, Option<String>) {
        let mut events = Vec::new();
        loop {
            while let Ok(request) = turn.requests.try_recv() {
                let result = execute(&request.command);
                request.respond(result);
            }
            match turn
                .events
                .recv_timeout(std::time::Duration::from_millis(5))
            {
                Ok(TurnEvent::Agent(event)) => events.push(event),
                Ok(TurnEvent::Finished { history, error }) => return (events, history, error),
                Err(_) => {}
            }
        }
    }

    #[test]
    fn a_turn_round_trips_through_http_and_the_host_thread() {
        let tool_call = json!({ "choices": [{ "message": { "content": null, "tool_calls": [
            { "id": "c1", "type": "function", "function": { "name": "play_animation", "arguments": "{\"clip\":\"Walk\"}" } },
        ]}}]});
        let answer = json!({ "choices": [{ "message": { "content": "Now walking." } }] });
        let (url, server) = test_server::serve(vec![
            ("200 OK", tool_call.to_string()),
            ("200 OK", answer.to_string()),
        ]);
        let config = ProviderConfig {
            kind: ProviderKind::Ollama,
            model: "qwen3".into(),
            api_key: String::new(),
            base_url: url,
        };
        let turn = spawn_turn(
            config,
            "sys".into(),
            tool_specs(&["Idle", "Walk"]),
            Vec::new(),
            "walk please".into(),
        );
        let mut executed = Vec::new();
        let (events, history, error) = drive(turn, |command| {
            executed.push(command.clone());
            Ok(json!({ "clip": "Walk" }))
        });

        assert_eq!(error, None);
        assert_eq!(
            executed,
            vec![Command::PlayAnimation {
                clip: "Walk".into(),
                speed: None
            }]
        );
        assert_eq!(history.len(), 4, "user, tool call, result, answer");
        assert_eq!(
            events.last(),
            Some(&AgentEvent::Text("Now walking.".into()))
        );
        let requests = server.join().unwrap();
        assert!(
            requests[1].contains("\"role\":\"tool\""),
            "the second request carries the tool result"
        );
    }

    #[test]
    fn bad_settings_finish_without_touching_history() {
        let turn = spawn_turn(
            ProviderConfig::new(ProviderKind::OpenAi),
            "sys".into(),
            Vec::new(),
            vec![Message::User("earlier".into())],
            "hello".into(),
        );
        let (_, history, error) = drive(turn, |_| unreachable!());
        assert!(error.unwrap().contains("model"));
        assert_eq!(history, vec![Message::User("earlier".into())]);
    }
}
