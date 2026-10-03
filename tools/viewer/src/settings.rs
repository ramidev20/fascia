//! Where Fascia keeps per-user files, and the AI settings saved there.
//!
//! - Windows: `%APPDATA%\Fascia`
//! - macOS: `~/Library/Application Support/Fascia`
//! - elsewhere: `$XDG_CONFIG_HOME/fascia` or `~/.config/fascia`

use fascia_ai::{ProviderConfig, ProviderKind};
use serde_json::{json, Value};
use std::path::PathBuf;

pub fn config_dir() -> Option<PathBuf> {
    let env = |name: &str| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if cfg!(target_os = "windows") {
        env("APPDATA").map(|dir| dir.join("Fascia"))
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|home| home.join("Library/Application Support/Fascia"))
    } else {
        env("XDG_CONFIG_HOME")
            .map(|dir| dir.join("fascia"))
            .or_else(|| env("HOME").map(|home| home.join(".config/fascia")))
    }
}

/// Folder custom clips are saved in.
pub fn clips_dir() -> Option<PathBuf> {
    Some(config_dir()?.join("clips"))
}

/// Where exports go by default, and where the AI's `export_clip` writes:
/// `Documents/Fascia` in the user's home folder, or `FASCIA_EXPORT_DIR`.
pub fn exports_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("FASCIA_EXPORT_DIR").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    let home = std::env::var_os(if cfg!(target_os = "windows") {
        "USERPROFILE"
    } else {
        "HOME"
    })
    .filter(|v| !v.is_empty())?;
    Some(PathBuf::from(home).join("Documents").join("Fascia"))
}

/// The MCP server's setup: on by default, so Claude Code can connect
/// without visiting a settings page first.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McpSettings {
    pub enabled: bool,
    pub port: u16,
}

impl Default for McpSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            port: fascia_ai::mcp::DEFAULT_PORT,
        }
    }
}

impl McpSettings {
    fn path() -> Option<PathBuf> {
        Some(config_dir()?.join("mcp.json"))
    }

    /// Saved settings, with `FASCIA_MCP_PORT` overriding the port.
    pub fn load() -> Self {
        let mut settings = Self::path()
            .and_then(|path| std::fs::read_to_string(path).ok())
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .map(|value| Self {
                enabled: value["enabled"].as_bool().unwrap_or(true),
                port: value["port"]
                    .as_u64()
                    .and_then(|p| u16::try_from(p).ok())
                    .unwrap_or(fascia_ai::mcp::DEFAULT_PORT),
            })
            .unwrap_or_default();
        if let Some(port) = std::env::var("FASCIA_MCP_PORT")
            .ok()
            .and_then(|p| p.parse().ok())
        {
            settings.port = port;
        }
        settings
    }

    pub fn save(&self) -> Result<(), String> {
        let path = Self::path().ok_or("no settings folder on this system")?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let text = json!({ "enabled": self.enabled, "port": self.port }).to_string();
        std::fs::write(path, text).map_err(|e| e.to_string())
    }
}

/// The assistant's saved setup. The API key is only saved when it came from
/// "Sign in with OpenRouter" or the user ticked "Remember key".
#[derive(Debug, Clone, PartialEq)]
pub struct AiSettings {
    pub config: ProviderConfig,
    pub remember_key: bool,
    /// The key came from OpenRouter sign-in.
    pub signed_in: bool,
}

impl AiSettings {
    fn path() -> Option<PathBuf> {
        Some(config_dir()?.join("ai.json"))
    }

    pub fn load() -> Option<Self> {
        let text = std::fs::read_to_string(Self::path()?).ok()?;
        Self::from_json(&serde_json::from_str(&text).ok()?)
    }

    pub fn from_json(value: &Value) -> Option<Self> {
        let kind = ProviderKind::from_id(value["provider"].as_str()?)?;
        let mut config = ProviderConfig::new(kind);
        let text = |key: &str| value[key].as_str().map(str::to_string);
        if let Some(model) = text("model") {
            config.model = model;
        }
        if let Some(url) = text("base_url") {
            config.base_url = url;
        }
        if let Some(key) = text("api_key") {
            config.api_key = key;
        }
        Some(Self {
            config,
            remember_key: value["remember_key"].as_bool().unwrap_or(false),
            signed_in: value["signed_in"].as_bool().unwrap_or(false),
        })
    }

    pub fn to_json(&self) -> Value {
        let mut value = json!({
            "provider": self.config.kind.id(),
            "model": self.config.model,
            "base_url": self.config.base_url,
            "remember_key": self.remember_key,
            "signed_in": self.signed_in,
        });
        if (self.remember_key || self.signed_in) && !self.config.api_key.trim().is_empty() {
            value["api_key"] = json!(self.config.api_key);
        }
        value
    }

    pub fn save(&self) -> Result<(), String> {
        let path = Self::path().ok_or("no settings folder on this system")?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let text = serde_json::to_string_pretty(&self.to_json()).unwrap_or_default();
        std::fs::write(&path, text).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_only_saved_when_asked_or_signed_in() {
        let mut settings = AiSettings {
            config: ProviderConfig {
                api_key: "secret".into(),
                model: "m".into(),
                ..ProviderConfig::new(ProviderKind::OpenRouter)
            },
            remember_key: false,
            signed_in: false,
        };
        assert!(settings.to_json().get("api_key").is_none());
        settings.signed_in = true;
        let back = AiSettings::from_json(&settings.to_json()).unwrap();
        assert_eq!(back, settings);
    }
}
