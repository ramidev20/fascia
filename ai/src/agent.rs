use crate::chat::{ChatBackend, ChatRequest, Message, ToolResult};
use crate::tools::{parse_call, Command, ToolSpec};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};

/// Whatever owns the scene and applies commands to it. The only way a model
/// can affect Fascia is through this.
pub trait Host {
    /// Applies `command` and returns a JSON report for the model, or an
    /// error message if it couldn't be done.
    fn execute(&mut self, command: &Command) -> Result<Value, String>;
}

/// Progress reported while a turn runs, for a UI to show as it happens.
#[derive(Debug, Clone, PartialEq)]
pub enum AgentEvent {
    /// Text the model wrote for the user.
    Text(String),
    ToolCall {
        name: String,
        arguments: Value,
    },
    ToolResult {
        name: String,
        ok: bool,
        output: String,
    },
}

/// Tells the model what it's operating and how to work. Kept host-neutral
/// beyond what the tools themselves describe.
pub const SYSTEM_PROMPT: &str = "\
You are the animation assistant built into Fascia, an open-source character animation \
tool. You operate it only through the tools provided; you can't run code.

What Fascia can do today:
- A rigged humanoid (male or female) plays built-in procedural clips: IK-driven gaits \
(feet plant without sliding) and keyed actions. Clips fade into each other.
- Animation plans (plan_animation): you describe a motion as a short timeline of semantic \
actions — gaits, crouch, jump, wave, reach, look, nod, lean and more — with timing and a \
few parameters. Fascia generates the motion itself with IK and saves it as an editable \
custom clip. You choose what happens and when; Fascia works out the joints.
- Custom keyframed clips: set keys by turning joints directly (world-axis degrees, children \
follow, feet stay attached to the legs) and moving the pelvis, for poses no plan action covers.
- Motion evaluation (evaluate_animation): measured foot sliding, floor penetration, \
backwards-bent knees and elbows, balance, pops and air time for any clip.
- Export to glTF (Unity, Unreal, Godot, Blender), BVH and Fascia's own .fanim; import .fanim \
and Fascia glTF files.
- Display: shaded, wireframe, x-ray or bones-only, joint points, skeleton lines, ghost \
poses (onion skinning), camera presets.

What it can't do yet (say so plainly instead of pretending): no physics simulation, no \
scene props or objects to pick up, and no turning or travelling — everything is animated in \
place facing the front.

How to work:
1. If you don't know the current state, call inspect_scene first.
2. To make a motion, use plan_animation. Prefer the smallest set of actions that does what \
was asked, make every timing explicit, and use `start` to layer actions on different body \
parts (wave while walking). Use only the action types and parameters the tool offers; never \
invent joints, objects or capabilities. If something can't be expressed, say so or ask. A \
character who nearly falls mid-run gets a stumble layered over the run; one who goes down and \
keeps running gets a trip between two runs or sprints, never a crouch, which stops the gait first.
3. Read the evaluation the plan returns. If it flags a real problem, make a targeted change \
and try again — at most two corrections, then tell the user what's left. Findings that are \
the point of the motion (airborne during a jump, off balance while being pushed) are fine.
4. To change a plan clip, call inspect_clip for its current plan and revision, edit only the \
actions the user mentioned, keep everything else exactly as it was, and send the whole plan \
back under the same name with that revision.
5. Use create_clip and set_keyframe only for poses the plan actions can't make. Call \
list_joints first for exact names; turns are about world axes (X across the body, Y up, Z \
front to back); prefer a few large, clear key poses.
6. Never say a clip was made, changed or exported unless the tool result confirms it. Reply \
briefly: what you made or changed, and anything you couldn't do.";

/// A model plus the tools it's offered: everything about a turn that stays
/// fixed while it runs.
pub struct Agent<'a> {
    pub backend: &'a dyn ChatBackend,
    pub system: &'a str,
    pub tools: &'a [ToolSpec],
    /// Most model calls one turn may make before giving up, so a model
    /// stuck calling tools can't run forever.
    pub max_steps: usize,
}

impl Agent<'_> {
    /// Runs one user turn: asks the model, executes the tool calls it
    /// makes, feeds the results back, and repeats until it answers without
    /// calling a tool, `max_steps` model calls have been made, or `cancel`
    /// is set.
    ///
    /// `history` must already end with the user's message; the turn's
    /// messages are appended to it. On every exit path, every tool call in
    /// `history` has a result, so the conversation can always be continued.
    pub fn run_turn(
        &self,
        history: &mut Vec<Message>,
        host: &mut dyn Host,
        cancel: &AtomicBool,
        on_event: &mut dyn FnMut(AgentEvent),
    ) -> Result<(), String> {
        let max_steps = self.max_steps;
        for _ in 0..max_steps {
            if cancel.load(Ordering::Relaxed) {
                return Err("Stopped.".into());
            }
            let turn = self.backend.complete(&ChatRequest {
                system: self.system,
                messages: history,
                tools: self.tools,
            })?;
            if !turn.text.is_empty() {
                on_event(AgentEvent::Text(turn.text.clone()));
            }
            let calls = turn.tool_calls.clone();
            history.push(Message::Assistant {
                text: turn.text,
                tool_calls: turn.tool_calls,
            });
            if calls.is_empty() {
                return Ok(());
            }

            let mut results = Vec::with_capacity(calls.len());
            for call in &calls {
                if cancel.load(Ordering::Relaxed) {
                    results.push(ToolResult {
                        call_id: call.id.clone(),
                        content: "Not run: the user stopped the assistant.".into(),
                        is_error: true,
                    });
                    continue;
                }
                on_event(AgentEvent::ToolCall {
                    name: call.name.clone(),
                    arguments: call.arguments.clone(),
                });
                let outcome = parse_call(&call.name, &call.arguments).and_then(|parsed| {
                    let mut output = host.execute(&parsed.command)?;
                    if !parsed.warnings.is_empty() {
                        output = match output {
                            Value::Object(mut map) => {
                                map.insert("warnings".into(), json!(parsed.warnings));
                                Value::Object(map)
                            }
                            other => json!({ "result": other, "warnings": parsed.warnings }),
                        };
                    }
                    Ok(output.to_string())
                });
                let (ok, content) = match outcome {
                    Ok(content) => (true, content),
                    Err(error) => (false, format!("Error: {error}")),
                };
                on_event(AgentEvent::ToolResult {
                    name: call.name.clone(),
                    ok,
                    output: content.clone(),
                });
                results.push(ToolResult {
                    call_id: call.id.clone(),
                    content,
                    is_error: !ok,
                });
            }
            history.push(Message::ToolResults(results));
        }
        Err(format!(
            "Stopped after {max_steps} model calls without finishing; ask again to continue."
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{AssistantTurn, ToolCall};
    use crate::tools::tool_specs;
    use std::collections::VecDeque;
    use std::sync::Mutex;

    /// Replays canned turns in order.
    struct Scripted {
        turns: Mutex<VecDeque<AssistantTurn>>,
    }

    fn scripted(turns: Vec<AssistantTurn>) -> Scripted {
        Scripted {
            turns: Mutex::new(turns.into()),
        }
    }

    impl ChatBackend for Scripted {
        fn complete(&self, _request: &ChatRequest) -> Result<AssistantTurn, String> {
            self.turns
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| "script ran out".to_string())
        }
    }

    fn call(id: &str, name: &str, arguments: Value) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: name.into(),
            arguments,
        }
    }

    #[derive(Default)]
    struct RecordingHost(Vec<Command>);
    impl Host for RecordingHost {
        fn execute(&mut self, command: &Command) -> Result<Value, String> {
            self.0.push(command.clone());
            match command {
                Command::InspectClip { .. } => Err("clip exploded".into()),
                _ => Ok(json!({ "ok": true })),
            }
        }
    }

    const CLIPS: &[&str] = &["Idle", "Walk"];

    fn agent<'a>(backend: &'a Scripted, tools: &'a [ToolSpec], max_steps: usize) -> Agent<'a> {
        Agent {
            backend,
            system: SYSTEM_PROMPT,
            tools,
            max_steps,
        }
    }

    #[test]
    fn runs_tools_until_the_model_answers() {
        let backend = scripted(vec![
            AssistantTurn {
                text: String::new(),
                tool_calls: vec![
                    call("1", "play_animation", json!({ "clip": "walk", "speed": 9 })),
                    call("2", "inspect_clip", json!({})),
                    call("3", "teleport", json!({})),
                ],
            },
            AssistantTurn {
                text: "Walking.".into(),
                tool_calls: vec![],
            },
        ]);
        let tools = tool_specs(CLIPS);
        let agent = agent(&backend, &tools, 8);
        let mut history = vec![Message::User("walk".into())];
        let mut host = RecordingHost::default();
        let mut events = Vec::new();
        agent
            .run_turn(
                &mut history,
                &mut host,
                &AtomicBool::new(false),
                &mut |event| events.push(event),
            )
            .unwrap();

        assert_eq!(host.0.len(), 2, "the unknown tool never reaches the host");
        assert_eq!(history.len(), 4);
        let Message::ToolResults(results) = &history[2] else {
            panic!("expected tool results");
        };
        assert!(!results[0].is_error && results[0].content.contains("clamped"));
        assert!(results[1].is_error && results[1].content.contains("exploded"));
        assert!(results[2].is_error && results[2].content.contains("unknown tool"));
        assert_eq!(events.last(), Some(&AgentEvent::Text("Walking.".into())));
    }

    #[test]
    fn stopping_still_answers_every_tool_call() {
        let backend = scripted(vec![AssistantTurn {
            text: String::new(),
            tool_calls: vec![
                call("1", "inspect_scene", json!({})),
                call("2", "list_animations", json!({})),
            ],
        }]);
        let tools = tool_specs(CLIPS);
        let agent = agent(&backend, &tools, 8);
        let cancel = AtomicBool::new(false);
        let mut history = vec![Message::User("go".into())];
        let mut host = RecordingHost::default();
        let error = agent
            .run_turn(&mut history, &mut host, &cancel, &mut |event| {
                if matches!(event, AgentEvent::ToolResult { .. }) {
                    cancel.store(true, Ordering::Relaxed);
                }
            })
            .unwrap_err();
        assert_eq!(error, "Stopped.");
        assert_eq!(host.0, vec![Command::InspectScene]);
        let Some(Message::ToolResults(results)) = history.last() else {
            panic!("expected tool results last");
        };
        assert_eq!(results.len(), 2);
        assert!(results[1].is_error && results[1].content.starts_with("Not run"));
    }

    #[test]
    fn step_limit_ends_a_runaway_loop() {
        let looping = AssistantTurn {
            text: String::new(),
            tool_calls: vec![call("1", "inspect_scene", json!({}))],
        };
        let backend = scripted(vec![looping; 3]);
        let tools = tool_specs(CLIPS);
        let agent = agent(&backend, &tools, 3);
        let mut history = vec![Message::User("go".into())];
        let error = agent
            .run_turn(
                &mut history,
                &mut RecordingHost::default(),
                &AtomicBool::new(false),
                &mut |_| {},
            )
            .unwrap_err();
        assert!(error.contains("3 model calls"), "{error}");
        assert!(matches!(history.last(), Some(Message::ToolResults(_))));
    }
}
