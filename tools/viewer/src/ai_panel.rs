//! The AI assistant dock: a chat in the editor's own blue, with the model
//! picked from what the provider actually offers (fetched automatically),
//! "Sign in with OpenRouter", and settings that persist between sessions.
//!
//! It only draws and collects input; `main.rs` starts turns and runs the
//! commands they send back (see `ai_host.rs`).

use crate::ai_host::{self, Snapshot};
use crate::markdown;
use crate::settings::AiSettings;
use egui::{Color32, CornerRadius, Margin, Pos2, Rect, Sense, Stroke, Vec2};
use fascia_ai::{AgentEvent, Message, ModelInfo, ProviderConfig, ProviderKind, Turn, TurnEvent};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::Instant;

/// The editor's selection blue (egui's dark-theme selection fill), so the
/// chat matches the rest of the GUI.
const ACCENT: Color32 = Color32::from_rgb(0, 92, 128);
const ACCENT_BRIGHT: Color32 = Color32::from_rgb(90, 175, 230);
const SUCCESS: Color32 = Color32::from_rgb(78, 186, 101);
const FAILURE: Color32 = Color32::from_rgb(229, 83, 75);
const BORDER: Color32 = Color32::from_rgb(58, 62, 68);
const CARD: Color32 = Color32::from_rgb(36, 38, 42);
const COMPOSER: Color32 = Color32::from_rgb(30, 32, 36);
const MUTED: Color32 = Color32::from_rgb(140, 145, 152);
pub const CODE_TEXT: Color32 = Color32::from_rgb(150, 200, 240);

/// Rotating status words while a turn runs.
const STATUS_WORDS: [&str; 8] = [
    "Choreographing",
    "Posing",
    "Keyframing",
    "Tweening",
    "Rigging",
    "Blocking",
    "Easing",
    "Polishing",
];

const EXAMPLES: [&str; 4] = [
    "Make a 2-second clip of him waving with his right hand",
    "Show the skeleton in x-ray from the side",
    "Turn on ghosts and play the run slowly",
    "Make a jumping-jack loop",
];

/// One item of the visible conversation.
enum Entry {
    User(String),
    Assistant(String),
    /// A tool call and, once it's run, how it went.
    Tool {
        name: String,
        arguments: Value,
        outcome: Option<(bool, String)>,
        expanded: bool,
    },
    Error(String),
}

/// What the user asked the panel to do this frame.
pub enum AiAction {
    Send(String),
    Stop,
    Clear,
    Revert,
}

/// The provider's model list, fetched in the background.
enum Models {
    Idle,
    Loading(Receiver<Result<Vec<ModelInfo>, String>>),
    Ready(Vec<ModelInfo>),
    Failed(String),
}

/// An OpenRouter sign-in in progress: where its result will arrive, and
/// how to cancel it.
struct SignIn {
    result: Receiver<Result<String, String>>,
    cancel: Arc<AtomicBool>,
}

/// What the model list was fetched for; a change refetches.
#[derive(Clone, PartialEq)]
struct ModelsKey {
    kind: ProviderKind,
    base_url: String,
    has_key: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Popup {
    None,
    Settings,
    Models,
}

pub struct AiPanel {
    pub config: ProviderConfig,
    remember_key: bool,
    signed_in: bool,
    saved: Option<AiSettings>,
    input: String,
    transcript: Vec<Entry>,
    /// The conversation as the model sees it, carried from turn to turn so
    /// follow-ups like "slower" have something to refer to.
    history: Vec<Message>,
    turn: Option<Turn>,
    turn_started: Instant,
    stopping: bool,
    /// The scene before the last turn, and whether that turn changed it.
    snapshot: Option<Snapshot>,
    changed: bool,
    popup: Popup,
    models: Models,
    models_key: Option<ModelsKey>,
    model_filter: String,
    sign_in: Option<SignIn>,
    sign_in_error: Option<String>,
    /// Height of the composer last frame, so the transcript above it can
    /// take exactly the rest of the dock.
    composer_height: f32,
}

impl Default for AiPanel {
    fn default() -> Self {
        // FASCIA_AI_PROVIDER wins, then the saved setup, then a provider
        // the user has a key for in the environment, then Anthropic.
        let loaded = AiSettings::load();
        let (config, remember_key, signed_in) = match (ProviderConfig::from_env(), &loaded) {
            (Some(config), _) => (config, false, false),
            (None, Some(saved)) => (saved.config.clone(), saved.remember_key, saved.signed_in),
            (None, None) => {
                let kind = ProviderKind::ALL
                    .into_iter()
                    .find(|kind| {
                        kind.api_key_env().is_some_and(|var| {
                            std::env::var(var).is_ok_and(|v| !v.trim().is_empty())
                        })
                    })
                    .unwrap_or(ProviderKind::OpenRouter);
                (ProviderConfig::new(kind), false, false)
            }
        };
        // Count what we start with as saved, so nothing is written until
        // the user changes something (and an environment-variable setup
        // never overwrites the saved one by itself).
        let saved = Some(AiSettings {
            config: config.clone(),
            remember_key,
            signed_in,
        });
        Self {
            config,
            remember_key,
            signed_in,
            saved,
            input: String::new(),
            transcript: Vec::new(),
            history: Vec::new(),
            turn: None,
            turn_started: Instant::now(),
            stopping: false,
            snapshot: None,
            changed: false,
            popup: Popup::None,
            models: Models::Idle,
            models_key: None,
            model_filter: String::new(),
            sign_in: None,
            sign_in_error: None,
            composer_height: 120.0,
        }
    }
}

impl AiPanel {
    pub fn is_running(&self) -> bool {
        self.turn.is_some()
    }

    pub fn turn(&self) -> Option<&Turn> {
        self.turn.as_ref()
    }

    /// Starts a turn. `snapshot` is the scene as it is now, for Revert;
    /// `clips` the clip names to mention to the model.
    pub fn start(&mut self, text: String, snapshot: Snapshot, clips: Vec<String>) {
        if self.config.backend().is_err() {
            // Nothing would reach a model; open the settings instead of
            // posting a message that can only fail.
            self.input = text;
            self.popup = Popup::Settings;
            return;
        }
        self.transcript.push(Entry::User(text.clone()));
        self.snapshot = Some(snapshot);
        self.changed = false;
        self.stopping = false;
        self.popup = Popup::None;
        self.turn_started = Instant::now();
        let clip_refs: Vec<&str> = clips.iter().map(String::as_str).collect();
        self.turn = Some(fascia_ai::spawn_turn(
            self.config.clone(),
            ai_host::system_prompt(),
            fascia_ai::tool_specs(&clip_refs),
            self.history.clone(),
            text,
        ));
    }

    pub fn stop(&mut self) {
        if let Some(turn) = &self.turn {
            turn.cancel();
            self.stopping = true;
        }
    }

    pub fn clear(&mut self) {
        self.stop();
        self.turn = None;
        self.stopping = false;
        self.transcript.clear();
        self.history.clear();
        self.snapshot = None;
    }

    pub fn take_snapshot(&mut self) -> Option<Snapshot> {
        self.changed = false;
        self.snapshot.take()
    }

    pub fn handle(&mut self, event: TurnEvent) {
        match event {
            TurnEvent::Agent(AgentEvent::Text(text)) => {
                self.transcript.push(Entry::Assistant(text))
            }
            TurnEvent::Agent(AgentEvent::ToolCall { name, arguments }) => {
                self.transcript.push(Entry::Tool {
                    name,
                    arguments,
                    outcome: None,
                    expanded: false,
                });
            }
            TurnEvent::Agent(AgentEvent::ToolResult { name, ok, output }) => {
                self.changed |= ok && ai_host::mutates(&name);
                let pending = self
                    .transcript
                    .iter_mut()
                    .rev()
                    .find_map(|entry| match entry {
                        Entry::Tool {
                            name: called,
                            outcome: outcome @ None,
                            ..
                        } if *called == name => Some(outcome),
                        _ => None,
                    });
                if let Some(outcome) = pending {
                    *outcome = Some((ok, output));
                }
            }
            TurnEvent::Finished { history, error } => {
                self.history = history;
                self.turn = None;
                self.stopping = false;
                if let Some(error) = error {
                    self.transcript.push(Entry::Error(error));
                }
            }
        }
    }

    // --- background work ----------------------------------------------------

    /// Saves the setup whenever it changes.
    fn persist(&mut self) {
        let settings = AiSettings {
            config: self.config.clone(),
            remember_key: self.remember_key,
            signed_in: self.signed_in,
        };
        if self.saved.as_ref() != Some(&settings) {
            // A failed save only costs re-entering settings next time.
            let _ = settings.save();
            self.saved = Some(settings);
        }
    }

    /// Fetches the model list when the provider, URL or key changes, and
    /// collects it when it arrives.
    fn poll_models(&mut self) {
        let key = ModelsKey {
            kind: self.config.kind,
            base_url: self.config.base_url.trim().to_string(),
            has_key: self.config.resolved_api_key().is_some(),
        };
        if self.models_key.as_ref() != Some(&key) {
            self.models_key = Some(key);
            self.refresh_models();
        }
        if let Models::Loading(receiver) = &self.models {
            if let Ok(result) = receiver.try_recv() {
                self.models = match result {
                    Ok(models) => Models::Ready(models),
                    Err(error) => Models::Failed(error),
                };
            }
        }
    }

    fn refresh_models(&mut self) {
        let (sender, receiver) = channel();
        let config = self.config.clone();
        std::thread::spawn(move || {
            let _ = sender.send(fascia_ai::list_models(&config));
        });
        self.models = Models::Loading(receiver);
    }

    fn start_sign_in(&mut self) {
        let (sender, receiver) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        std::thread::spawn(move || {
            let _ = sender.send(fascia_ai::oauth::openrouter_sign_in(&flag));
        });
        self.sign_in = Some(SignIn {
            result: receiver,
            cancel,
        });
        self.sign_in_error = None;
    }

    fn poll_sign_in(&mut self) {
        let Some(sign_in) = &self.sign_in else {
            return;
        };
        let Ok(result) = sign_in.result.try_recv() else {
            return;
        };
        self.sign_in = None;
        match result {
            Ok(key) => {
                self.config = ProviderConfig {
                    api_key: key,
                    model: if self.config.kind == ProviderKind::OpenRouter {
                        self.config.model.clone()
                    } else {
                        String::new()
                    },
                    ..ProviderConfig::new(ProviderKind::OpenRouter)
                };
                self.signed_in = true;
                self.popup = Popup::Models;
            }
            Err(error) => self.sign_in_error = Some(error),
        }
    }

    fn sign_out(&mut self) {
        self.config.api_key.clear();
        self.signed_in = false;
    }

    // --- drawing --------------------------------------------------------------

    /// Draws the panel's contents into the dock.
    pub fn draw(&mut self, ui: &mut egui::Ui) -> Option<AiAction> {
        self.poll_models();
        self.poll_sign_in();
        self.persist();

        let mut action = None;
        self.draw_header(ui, &mut action);
        ui.add_space(6.0);

        let transcript_height = (ui.available_height() - self.composer_height - 8.0).max(60.0);
        egui::ScrollArea::vertical()
            .max_height(transcript_height)
            .stick_to_bottom(true)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 6.0;
                if self.transcript.is_empty() {
                    self.draw_welcome(ui, &mut action);
                }
                self.draw_transcript(ui);
                if self.is_running() {
                    draw_working(ui, self.turn_started, self.stopping);
                }
            });

        ui.add_space(8.0);
        let top = ui.cursor().top();
        match self.popup {
            Popup::Settings => self.draw_settings(ui),
            Popup::Models => self.draw_model_picker(ui),
            Popup::None => {}
        }
        self.draw_composer(ui, &mut action);
        self.composer_height = ui.cursor().top() - top;
        action
    }

    fn draw_header(&mut self, ui: &mut egui::Ui, action: &mut Option<AiAction>) {
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(
                        !self.transcript.is_empty(),
                        egui::Button::new(egui::RichText::new("+").size(16.0)).frame(false),
                    )
                    .on_hover_text("New conversation")
                    .clicked()
                {
                    *action = Some(AiAction::Clear);
                }
                // Connection pill: which provider, and whether it's ready.
                let ready = self.config.backend().is_ok();
                let (dot, text) = if ready {
                    (SUCCESS, short_provider(self.config.kind))
                } else {
                    (ACCENT_BRIGHT, "Connect a model")
                };
                let small = egui::TextStyle::Small.resolve(ui.style());
                let mut label = egui::text::LayoutJob::default();
                label.append("• ", 0.0, egui::TextFormat::simple(small.clone(), dot));
                label.append(
                    text,
                    0.0,
                    egui::TextFormat::simple(small, if ready { MUTED } else { ACCENT_BRIGHT }),
                );
                let pill = egui::Button::new(label)
                    .fill(CARD)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(10.0);
                if ui.add(pill).on_hover_text("Provider settings").clicked() {
                    self.toggle_popup(Popup::Settings);
                }
                // The title takes whatever width is left, cut short with "…".
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    let title = self
                        .transcript
                        .iter()
                        .find_map(|entry| match entry {
                            Entry::User(text) => Some(text.as_str()),
                            _ => None,
                        })
                        .unwrap_or("New conversation");
                    ui.add(egui::Label::new(egui::RichText::new(title).strong()).truncate());
                });
            });
        });
    }

    fn toggle_popup(&mut self, popup: Popup) {
        self.popup = if self.popup == popup {
            Popup::None
        } else {
            popup
        };
    }

    fn draw_welcome(&mut self, ui: &mut egui::Ui, action: &mut Option<AiAction>) {
        ui.add_space(20.0);
        ui.vertical_centered(|ui| {
            let (rect, _) = ui.allocate_exact_size(Vec2::splat(44.0), Sense::hover());
            ui.painter().circle_filled(rect.center(), 22.0, ACCENT);
            paint_spark(ui.painter(), rect.center(), 12.0, 0.0, Color32::WHITE);
            ui.add_space(8.0);
            ui.label(egui::RichText::new("Fascia AI").size(18.0).strong());
            ui.label(
                egui::RichText::new(
                    "Describe a motion. The assistant creates clips, poses joints, sets keys \
                     and changes the view for you.",
                )
                .color(MUTED),
            );
        });
        ui.add_space(14.0);
        if self.config.backend().is_err() {
            self.draw_connect_card(ui);
            ui.add_space(10.0);
        }
        ui.label(egui::RichText::new("Try").small().color(MUTED));
        for example in EXAMPLES {
            let response = egui::Frame::new()
                .fill(CARD)
                .stroke(Stroke::new(1.0, BORDER))
                .corner_radius(8.0)
                .inner_margin(Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    // Selectable text would take the click for itself.
                    ui.add(egui::Label::new(egui::RichText::new(example)).selectable(false));
                })
                .response
                .interact(Sense::click())
                .on_hover_cursor(egui::CursorIcon::PointingHand);
            if response.hovered() {
                ui.painter().rect_stroke(
                    response.rect,
                    8.0,
                    Stroke::new(1.0, ACCENT_BRIGHT),
                    egui::StrokeKind::Inside,
                );
            }
            if response.clicked() && !self.is_running() {
                *action = Some(AiAction::Send(example.to_string()));
            }
        }
    }

    /// The first-run card: the quickest ways to get a model connected.
    fn draw_connect_card(&mut self, ui: &mut egui::Ui) {
        egui::Frame::new()
            .fill(ACCENT.gamma_multiply(0.25))
            .stroke(Stroke::new(1.0, ACCENT))
            .corner_radius(10.0)
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(egui::RichText::new("Connect a model").strong());
                ui.label(
                    egui::RichText::new(
                        "Sign in with OpenRouter to use GPT, Gemini, Claude, Llama, Qwen and more \
                         with one account (some models are free).",
                    )
                    .small()
                    .color(MUTED),
                );
                ui.add_space(4.0);
                self.sign_in_button(ui);
                ui.add_space(2.0);
                if ui
                    .add(
                        egui::Button::new(
                            egui::RichText::new("Use an API key or a local model…").small(),
                        )
                        .frame(false),
                    )
                    .clicked()
                {
                    self.popup = Popup::Settings;
                }
            });
    }

    fn sign_in_button(&mut self, ui: &mut egui::Ui) {
        if self.sign_in.is_some() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(egui::RichText::new("Finish signing in in your browser…").small());
                if ui.small_button("Cancel").clicked() {
                    if let Some(sign_in) = &self.sign_in {
                        sign_in.cancel.store(true, Ordering::Relaxed);
                    }
                }
            });
            return;
        }
        let button = egui::Button::new(
            egui::RichText::new("Sign in with OpenRouter")
                .color(Color32::WHITE)
                .strong(),
        )
        .fill(ACCENT)
        .corner_radius(8.0)
        .min_size(egui::vec2(ui.available_width(), 30.0));
        if ui.add(button).clicked() {
            self.start_sign_in();
        }
        if let Some(error) = &self.sign_in_error {
            ui.label(egui::RichText::new(error).small().color(FAILURE));
        }
    }

    fn draw_transcript(&mut self, ui: &mut egui::Ui) {
        let mut i = 0;
        let mut previous_was_user = true;
        while i < self.transcript.len() {
            match &self.transcript[i] {
                Entry::User(text) => {
                    draw_user_bubble(ui, text);
                    previous_was_user = true;
                    i += 1;
                }
                Entry::Assistant(text) => {
                    draw_assistant(ui, text, previous_was_user);
                    previous_was_user = false;
                    i += 1;
                }
                Entry::Error(text) => {
                    draw_error(ui, text);
                    i += 1;
                }
                Entry::Tool { .. } => {
                    let end = (i..self.transcript.len())
                        .find(|&j| !matches!(self.transcript[j], Entry::Tool { .. }))
                        .unwrap_or(self.transcript.len());
                    draw_activity(ui, &mut self.transcript[i..end], previous_was_user);
                    previous_was_user = false;
                    i = end;
                }
            }
            ui.add_space(4.0);
        }
    }

    fn draw_settings(&mut self, ui: &mut egui::Ui) {
        popup_card(ui, "Model provider", &mut self.popup);
        egui::Frame::new()
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius {
                nw: 0,
                ne: 0,
                sw: 8,
                se: 8,
            })
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let config = &mut self.config;
                egui::Grid::new("ai_provider_grid")
                    .num_columns(2)
                    .spacing([8.0, 6.0])
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new("Provider").color(MUTED));
                        let before = config.kind;
                        egui::ComboBox::from_id_salt("ai_provider_kind")
                            .selected_text(config.kind.label())
                            .width(ui.available_width())
                            .show_ui(ui, |ui| {
                                for kind in ProviderKind::ALL {
                                    ui.selectable_value(&mut config.kind, kind, kind.label());
                                }
                            });
                        if config.kind != before {
                            *config = ProviderConfig::new(config.kind);
                            self.signed_in = false;
                        }
                        ui.end_row();

                        ui.label(egui::RichText::new("Model").color(MUTED));
                        ui.add(
                            egui::TextEdit::singleline(&mut config.model)
                                .hint_text(config.kind.model_hint())
                                .desired_width(f32::INFINITY),
                        );
                        ui.end_row();

                        if !self.signed_in {
                            ui.label(egui::RichText::new("API key").color(MUTED));
                            let hint = match config.kind.api_key_env() {
                                Some(var) => format!("or set {var}"),
                                None => "usually not needed".to_string(),
                            };
                            ui.add(
                                egui::TextEdit::singleline(&mut config.api_key)
                                    .password(true)
                                    .hint_text(hint)
                                    .desired_width(f32::INFINITY),
                            );
                            ui.end_row();
                        }

                        ui.label(egui::RichText::new("Base URL").color(MUTED));
                        ui.add(
                            egui::TextEdit::singleline(&mut config.base_url)
                                .desired_width(f32::INFINITY),
                        );
                        ui.end_row();
                    });

                if self.config.kind == ProviderKind::OpenRouter {
                    ui.add_space(4.0);
                    if self.signed_in {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("Signed in with OpenRouter").color(SUCCESS),
                            );
                            if ui.small_button("Sign out").clicked() {
                                self.sign_out();
                            }
                        });
                    } else {
                        self.sign_in_button(ui);
                    }
                }
                if !self.signed_in {
                    ui.checkbox(&mut self.remember_key, "Remember the key on this computer")
                        .on_hover_text("Saved in plain text in your Fascia settings folder");
                }
                if let Err(problem) = self.config.backend() {
                    ui.label(egui::RichText::new(problem).small().color(ACCENT_BRIGHT));
                }
                if ui.small_button("Browse models…").clicked() {
                    self.popup = Popup::Models;
                }
            });
        ui.add_space(6.0);
    }

    fn draw_model_picker(&mut self, ui: &mut egui::Ui) {
        popup_card(ui, "Choose a model", &mut self.popup);
        let mut chosen = None;
        let mut refresh = false;
        egui::Frame::new()
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius {
                nw: 0,
                ne: 0,
                sw: 8,
                se: 8,
            })
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.model_filter)
                            .hint_text(format!("Search {} models", self.config.kind.label()))
                            .desired_width(ui.available_width() - 60.0),
                    );
                    if ui
                        .small_button("Reload")
                        .on_hover_text("Reload the list")
                        .clicked()
                    {
                        refresh = true;
                    }
                });
                match &self.models {
                    Models::Idle | Models::Loading(_) => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(egui::RichText::new("Loading models…").small().color(MUTED));
                        });
                    }
                    Models::Failed(error) => {
                        ui.label(egui::RichText::new(error).small().color(FAILURE));
                        if self.config.kind == ProviderKind::OpenRouter && !self.signed_in {
                            self.sign_in_button(ui);
                        }
                    }
                    Models::Ready(models) => {
                        let filter = self.model_filter.to_lowercase();
                        let shown: Vec<&ModelInfo> = models
                            .iter()
                            .filter(|m| {
                                filter.is_empty()
                                    || m.id.to_lowercase().contains(&filter)
                                    || m.name
                                        .as_deref()
                                        .is_some_and(|n| n.to_lowercase().contains(&filter))
                            })
                            .collect();
                        ui.label(
                            egui::RichText::new(format!(
                                "{} of {} models · tool-capable first",
                                shown.len(),
                                models.len()
                            ))
                            .small()
                            .color(MUTED),
                        );
                        egui::ScrollArea::vertical()
                            .id_salt("model_list")
                            .max_height(240.0)
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 2.0;
                                for model in shown.into_iter().take(400) {
                                    if model_row(ui, model, model.id == self.config.model.trim()) {
                                        chosen = Some(model.id.clone());
                                    }
                                }
                            });
                    }
                }
            });
        ui.add_space(6.0);
        if let Some(id) = chosen {
            self.config.model = id;
            self.popup = Popup::None;
        }
        if refresh {
            self.refresh_models();
        }
    }

    fn draw_composer(&mut self, ui: &mut egui::Ui, action: &mut Option<AiAction>) {
        let input_id = ui.make_persistent_id("ai_composer_input");
        let focused = ui.memory(|m| m.has_focus(input_id));
        // Enter sends (Shift+Enter is a new line): take the key before the
        // text box sees it, so no stray newline is typed first.
        let enter = focused
            && !self.is_running()
            && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter));

        let frame = egui::Frame::new()
            .fill(COMPOSER)
            .stroke(Stroke::new(
                if focused { 1.5 } else { 1.0 },
                if focused { ACCENT_BRIGHT } else { BORDER },
            ))
            .corner_radius(12.0)
            .inner_margin(Margin {
                left: 12,
                right: 8,
                top: 10,
                bottom: 6,
            })
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.add(
                    egui::TextEdit::multiline(&mut self.input)
                        .id(input_id)
                        .frame(egui::Frame::NONE)
                        .hint_text("Describe a motion or ask for a change…")
                        .desired_rows(2)
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    // Model chip: what's answering, and the way to change it.
                    let configured = self.config.backend().is_ok();
                    let chip = if configured {
                        egui::RichText::new(short_model(&self.config.model))
                            .small()
                            .color(ACCENT_BRIGHT)
                    } else {
                        egui::RichText::new("Choose a model")
                            .small()
                            .color(ACCENT_BRIGHT)
                    };
                    let response = ui
                        .add(
                            egui::Button::new(chip)
                                .fill(ACCENT.gamma_multiply(0.3))
                                .corner_radius(8.0),
                        )
                        .on_hover_text(format!(
                            "{} · {}",
                            self.config.kind.label(),
                            self.config.model.trim()
                        ));
                    if response.clicked() {
                        self.toggle_popup(
                            if configured
                                || self.config.resolved_api_key().is_some()
                                || !self.config.kind.requires_api_key()
                            {
                                Popup::Models
                            } else {
                                Popup::Settings
                            },
                        );
                    }
                    let can_revert = !self.is_running() && self.changed && self.snapshot.is_some();
                    if can_revert
                        && ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new("Revert").small().color(MUTED),
                                )
                                .frame(false),
                            )
                            .on_hover_text("Undo everything the last request changed")
                            .clicked()
                    {
                        *action = Some(AiAction::Revert);
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if self.is_running() {
                            if round_button(ui, Glyph::Stop, !self.stopping)
                                .on_hover_text("Stop")
                                .clicked()
                            {
                                *action = Some(AiAction::Stop);
                            }
                        } else {
                            let ready = !self.input.trim().is_empty();
                            if (round_button(ui, Glyph::Send, ready)
                                .on_hover_text("Send (Enter)")
                                .clicked()
                                || enter)
                                && ready
                            {
                                *action = Some(AiAction::Send(self.input.trim().to_string()));
                                self.input.clear();
                            }
                        }
                    });
                });
            });
        // Clicking anywhere in the box focuses the text, as in a chat app.
        if frame.response.interact(Sense::click()).clicked() {
            ui.memory_mut(|m| m.request_focus(input_id));
        }
        ui.label(
            egui::RichText::new("Enter to send · Shift+Enter for a new line")
                .small()
                .color(MUTED.gamma_multiply(0.8)),
        );
        ui.add_space(4.0);
    }
}

/// The title row of a popup card, with a close button; the caller draws
/// the body right under it.
fn popup_card(ui: &mut egui::Ui, title: &str, popup: &mut Popup) {
    egui::Frame::new()
        .fill(CARD.gamma_multiply(1.2))
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius {
            nw: 8,
            ne: 8,
            sw: 0,
            se: 0,
        })
        .inner_margin(Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(title).strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add(egui::Button::new("Done").frame(false)).clicked() {
                        *popup = Popup::None;
                    }
                });
            });
        });
}

/// A provider's name, short enough for the header pill.
fn short_provider(kind: ProviderKind) -> &'static str {
    match kind {
        ProviderKind::OpenAi => "OpenAI",
        ProviderKind::Anthropic => "Anthropic",
        ProviderKind::Google => "Gemini",
        ProviderKind::OpenRouter => "OpenRouter",
        ProviderKind::Ollama => "Ollama",
        ProviderKind::LmStudio => "LM Studio",
        ProviderKind::Custom => "Custom",
    }
}

/// The model's id without its vendor prefix, for the compact chip.
fn short_model(model: &str) -> &str {
    let model = model.trim();
    model.rsplit_once('/').map_or(model, |(_, name)| name)
}

/// One row of the model picker; returns whether it was clicked.
fn model_row(ui: &mut egui::Ui, model: &ModelInfo, selected: bool) -> bool {
    let response = egui::Frame::new()
        .fill(if selected {
            ACCENT.gamma_multiply(0.5)
        } else {
            Color32::TRANSPARENT
        })
        .corner_radius(6.0)
        .inner_margin(Margin::symmetric(6, 4))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.style_mut().interaction.selectable_labels = false;
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(&model.id).monospace().small());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if model.free {
                        badge(ui, "free", SUCCESS);
                    }
                    match model.tools {
                        Some(true) => badge(ui, "tools", ACCENT_BRIGHT),
                        Some(false) => badge(ui, "no tools", MUTED),
                        None => {}
                    }
                });
            });
            if let Some(name) = &model.name {
                ui.label(egui::RichText::new(name).small().color(MUTED));
            }
        })
        .response
        .interact(Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    if response.hovered() && !selected {
        ui.painter()
            .rect_filled(response.rect, 6.0, Color32::from_white_alpha(8));
    }
    if model.tools == Some(false) {
        response
            .clone()
            .on_hover_text("This model can't call tools, so it can only chat, not operate Fascia.");
    }
    response.clicked()
}

fn badge(ui: &mut egui::Ui, text: &str, color: Color32) {
    egui::Frame::new()
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.7)))
        .corner_radius(6.0)
        .inner_margin(Margin::symmetric(4, 0))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).small().color(color));
        });
}

fn draw_user_bubble(ui: &mut egui::Ui, text: &str) {
    ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
        let max_width = ui.available_width() * 0.85;
        egui::Frame::new()
            .fill(ACCENT)
            .corner_radius(CornerRadius {
                nw: 12,
                ne: 12,
                sw: 12,
                se: 3,
            })
            .inner_margin(Margin::symmetric(11, 8))
            .show(ui, |ui| {
                ui.set_max_width(max_width);
                ui.add(egui::Label::new(egui::RichText::new(text).color(Color32::WHITE)).wrap());
            });
    });
}

/// The small blue avatar that starts each of the assistant's replies.
fn avatar(ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(Vec2::splat(18.0), Sense::hover());
        ui.painter().circle_filled(rect.center(), 9.0, ACCENT);
        paint_spark(ui.painter(), rect.center(), 5.0, 0.0, Color32::WHITE);
        ui.label(egui::RichText::new("Fascia").small().strong().color(MUTED));
    });
}

fn draw_assistant(ui: &mut egui::Ui, text: &str, with_avatar: bool) {
    if with_avatar {
        avatar(ui);
    }
    let response = ui
        .scope(|ui| {
            markdown::show(ui, text);
        })
        .response;
    if ui.rect_contains_pointer(response.rect) {
        let at = response.rect.right_top() + egui::vec2(-4.0, -2.0);
        let rect = Rect::from_min_size(at - egui::vec2(38.0, 0.0), egui::vec2(38.0, 16.0));
        let copy = ui.put(
            rect,
            egui::Button::new(egui::RichText::new("Copy").small()).small(),
        );
        if copy.clicked() {
            ui.ctx().copy_text(text.to_string());
        }
    }
}

fn draw_error(ui: &mut egui::Ui, text: &str) {
    egui::Frame::new()
        .fill(FAILURE.gamma_multiply(0.15))
        .stroke(Stroke::new(1.0, FAILURE.gamma_multiply(0.6)))
        .corner_radius(8.0)
        .inner_margin(Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(egui::RichText::new(text).color(FAILURE));
        });
}

/// A human title for each tool.
fn tool_title(name: &str) -> &str {
    match name {
        "inspect_scene" => "Inspect scene",
        "list_animations" => "List clips",
        "list_joints" => "List joints",
        "play_animation" => "Play",
        "set_playback" => "Playback",
        "set_character" => "Character",
        "set_view" => "View",
        "select_joint" => "Select joint",
        "create_clip" => "Create clip",
        "set_keyframe" => "Set key",
        "delete_keyframe" => "Delete key",
        "inspect_clip" => "Inspect clip",
        "plan_animation" => "Plan animation",
        "evaluate_animation" => "Evaluate motion",
        "export_clip" => "Export",
        "import_animation" => "Import",
        other => other,
    }
}

/// The arguments on one line: values bare, keys only where they help.
fn summarize(arguments: &Value) -> String {
    let Some(map) = arguments.as_object() else {
        return String::new();
    };
    map.iter()
        .map(|(key, value)| {
            let value = match value {
                Value::String(text) => text.clone(),
                Value::Array(items) if key == "rotate" => {
                    let joints: Vec<&str> =
                        items.iter().filter_map(|t| t["joint"].as_str()).collect();
                    joints.join(", ")
                }
                other => other.to_string(),
            };
            if matches!(key.as_str(), "clip" | "name" | "joint" | "rotate") {
                value
            } else {
                format!("{key} {value}")
            }
        })
        .collect::<Vec<_>>()
        .join(" · ")
}

/// A run of tool calls as one card: a header with the count, then a row per
/// call on a timeline line. Each row expands to its input and output.
fn draw_activity(ui: &mut egui::Ui, tools: &mut [Entry], with_avatar: bool) {
    if with_avatar {
        avatar(ui);
    }
    let done = tools
        .iter()
        .filter(|t| {
            matches!(
                t,
                Entry::Tool {
                    outcome: Some(_),
                    ..
                }
            )
        })
        .count();
    let failed = tools
        .iter()
        .filter(|t| {
            matches!(
                t,
                Entry::Tool {
                    outcome: Some((false, _)),
                    ..
                }
            )
        })
        .count();
    egui::Frame::new()
        .fill(CARD)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(8.0)
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            let mut header = format!(
                "⚙ {} action{}",
                tools.len(),
                if tools.len() == 1 { "" } else { "s" }
            );
            if done < tools.len() {
                header.push_str(&format!(" · {done} done"));
            }
            if failed > 0 {
                header.push_str(&format!(" · {failed} failed"));
            }
            ui.label(egui::RichText::new(header).small().color(MUTED));
            ui.add_space(2.0);
            let mut dots: Vec<Pos2> = Vec::new();
            for entry in tools.iter_mut() {
                if let Entry::Tool {
                    name,
                    arguments,
                    outcome,
                    expanded,
                } = entry
                {
                    dots.push(draw_tool(ui, name, arguments, outcome.as_ref(), expanded));
                }
            }
            // The timeline line linking the dots, drawn behind them.
            for pair in dots.windows(2) {
                ui.painter().line_segment(
                    [
                        pair[0] + egui::vec2(0.0, 5.0),
                        pair[1] - egui::vec2(0.0, 5.0),
                    ],
                    Stroke::new(1.0, BORDER),
                );
            }
        });
}

/// One tool row; returns where its status dot was drawn.
fn draw_tool(
    ui: &mut egui::Ui,
    name: &str,
    arguments: &Value,
    outcome: Option<&(bool, String)>,
    expanded: &mut bool,
) -> Pos2 {
    let color = match outcome {
        None => {
            // Pending: the dot breathes.
            let t = ui.input(|i| i.time) as f32;
            ACCENT_BRIGHT.gamma_multiply(0.45 + 0.55 * (t * 4.0).sin().abs())
        }
        Some((true, _)) => SUCCESS,
        Some((false, _)) => FAILURE,
    };
    let mut dot = Pos2::ZERO;
    let row = ui
        .horizontal(|ui| {
            // Selectable text would take the click that expands the row.
            ui.style_mut().interaction.selectable_labels = false;
            let height = ui.text_style_height(&egui::TextStyle::Body);
            let (rect, _) = ui.allocate_exact_size(Vec2::new(10.0, height), Sense::hover());
            dot = rect.center();
            ui.painter().circle_filled(dot, 3.5, color);
            ui.label(egui::RichText::new(tool_title(name)).strong());
            let summary = summarize(arguments);
            if !summary.is_empty() {
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(summary)
                            .monospace()
                            .small()
                            .color(MUTED),
                    )
                    .truncate(),
                );
            }
        })
        .response
        .interact(Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    if row.clicked() {
        *expanded = !*expanded;
    }
    if !*expanded {
        return dot;
    }

    let pretty = |text: &str| -> String {
        let shown = serde_json::from_str::<Value>(text)
            .ok()
            .and_then(|v| serde_json::to_string_pretty(&v).ok())
            .unwrap_or_else(|| text.to_string());
        if shown.chars().count() > 4000 {
            shown.chars().take(4000).chain("\n…".chars()).collect()
        } else {
            shown
        }
    };
    egui::Frame::new()
        .fill(COMPOSER)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(6.0)
        .inner_margin(Margin::symmetric(8, 6))
        .outer_margin(Margin {
            left: 14,
            ..Margin::ZERO
        })
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            io_row(
                ui,
                "IN",
                egui::RichText::new(pretty(&arguments.to_string()))
                    .monospace()
                    .small(),
            );
            ui.separator();
            let output = match outcome {
                Some((ok, output)) => egui::RichText::new(pretty(output))
                    .monospace()
                    .small()
                    .color(if *ok {
                        ui.visuals().text_color()
                    } else {
                        FAILURE
                    }),
                None => egui::RichText::new("running…").small().color(MUTED),
            };
            io_row(ui, "OUT", output);
        });
    dot
}

/// One section of an expanded tool call: a muted label top-aligned in a
/// fixed gutter, the content beside it.
fn io_row(ui: &mut egui::Ui, label: &str, content: egui::RichText) {
    ui.horizontal_top(|ui| {
        let gutter = egui::Label::new(egui::RichText::new(label).small().color(MUTED));
        ui.add_sized(
            [28.0, ui.text_style_height(&egui::TextStyle::Small)],
            gutter,
        );
        ui.add(egui::Label::new(content).wrap());
    });
}

/// The spinning spark and a rotating status word, with elapsed time.
fn draw_working(ui: &mut egui::Ui, started: Instant, stopping: bool) {
    let elapsed = started.elapsed().as_secs_f32();
    ui.horizontal(|ui| {
        let height = ui.text_style_height(&egui::TextStyle::Body);
        let (rect, _) = ui.allocate_exact_size(Vec2::new(14.0, height), Sense::hover());
        paint_spark(
            ui.painter(),
            rect.center(),
            6.0,
            elapsed * 2.5,
            ACCENT_BRIGHT,
        );
        let word = if stopping {
            "Stopping"
        } else {
            STATUS_WORDS[(elapsed / 2.5) as usize % STATUS_WORDS.len()]
        };
        ui.label(egui::RichText::new(format!("{word}…")).color(ACCENT_BRIGHT));
        ui.label(
            egui::RichText::new(format!("{}s", elapsed as u32))
                .small()
                .color(MUTED),
        );
    });
}

/// A starburst: rays of alternating length around a point.
fn paint_spark(painter: &egui::Painter, center: Pos2, radius: f32, angle: f32, color: Color32) {
    const RAYS: usize = 12;
    let stroke = Stroke::new(radius * 0.22, color);
    for i in 0..RAYS {
        let a = angle + i as f32 * std::f32::consts::TAU / RAYS as f32;
        let length = if i % 2 == 0 { radius } else { radius * 0.7 };
        let direction = Vec2::angled(a);
        painter.line_segment(
            [
                center + direction * radius * 0.2,
                center + direction * length,
            ],
            stroke,
        );
    }
}

enum Glyph {
    Send,
    Stop,
}

/// The composer's round action button, with its icon drawn rather than
/// taken from a font (the bundled fonts lack a good arrow).
fn round_button(ui: &mut egui::Ui, glyph: Glyph, enabled: bool) -> egui::Response {
    let size = 26.0;
    let (rect, response) = ui.allocate_exact_size(
        Vec2::splat(size),
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    let fill = match (&glyph, enabled) {
        (_, false) => Color32::from_gray(64),
        (Glyph::Send, true) if response.hovered() => ACCENT_BRIGHT,
        (Glyph::Send, true) => ACCENT,
        (Glyph::Stop, true) if response.hovered() => Color32::from_gray(230),
        (Glyph::Stop, true) => Color32::from_gray(200),
    };
    let painter = ui.painter();
    painter.circle_filled(rect.center(), size / 2.0, fill);
    let ink = match glyph {
        Glyph::Send => Color32::WHITE,
        Glyph::Stop => Color32::from_gray(30),
    };
    let c = rect.center();
    match glyph {
        Glyph::Send => {
            let stroke = Stroke::new(2.0, ink);
            painter.line_segment([c + Vec2::new(0.0, 6.0), c + Vec2::new(0.0, -6.0)], stroke);
            painter.line_segment(
                [c + Vec2::new(-5.0, -1.0), c + Vec2::new(0.0, -6.0)],
                stroke,
            );
            painter.line_segment([c + Vec2::new(5.0, -1.0), c + Vec2::new(0.0, -6.0)], stroke);
        }
        Glyph::Stop => {
            painter.rect_filled(
                Rect::from_center_size(c, Vec2::splat(8.0)),
                CornerRadius::same(2),
                ink,
            );
        }
    }
    if enabled {
        response.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        response
    }
}
