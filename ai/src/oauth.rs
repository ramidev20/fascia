//! "Sign in with OpenRouter": OpenRouter's OAuth PKCE flow for apps. The
//! user logs in in their browser and approves Fascia; OpenRouter sends the
//! browser back to a one-shot server on localhost with a code, which is
//! exchanged for an API key that the user owns (and can limit or revoke on
//! openrouter.ai). No client secret is involved; PKCE ties the code to this
//! process, and `state` ties the redirect to this attempt.

use crate::provider::post_json;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const AUTH_URL: &str = "https://openrouter.ai/auth";
const EXCHANGE_URL: &str = "https://openrouter.ai/api/v1/auth/keys";
/// How long to wait for the user to finish in the browser.
const SIGN_IN_TIMEOUT: Duration = Duration::from_secs(300);

/// URL-safe base64 without padding, as PKCE requires.
fn base64_url(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (chunk[0] as u32) << 16
            | (*chunk.get(1).unwrap_or(&0) as u32) << 8
            | *chunk.get(2).unwrap_or(&0) as u32;
        for i in 0..=chunk.len() {
            out.push(ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char);
        }
    }
    out
}

fn percent_encode(text: &str) -> String {
    text.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (b as char).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let byte = std::str::from_utf8(&bytes[i + 1..i + 3])
                    .ok()
                    .and_then(|hex| u8::from_str_radix(hex, 16).ok());
                match byte {
                    Some(byte) => {
                        out.push(byte);
                        i += 3;
                        continue;
                    }
                    None => out.push(b'%'),
                }
            }
            b'+' => out.push(b' '),
            other => out.push(other),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A PKCE verifier and its S256 challenge, plus a `state` value.
struct Pkce {
    verifier: String,
    challenge: String,
    state: String,
}

impl Pkce {
    fn new() -> Result<Self, String> {
        let mut random = [0u8; 48];
        getrandom::fill(&mut random).map_err(|e| format!("no secure randomness available: {e}"))?;
        let verifier = base64_url(&random[..32]);
        let challenge = base64_url(&Sha256::digest(verifier.as_bytes()));
        Ok(Self {
            verifier,
            challenge,
            state: base64_url(&random[32..]),
        })
    }
}

/// The browser URL that starts sign-in, returning to `callback`.
fn auth_url(callback: &str, pkce: &Pkce) -> String {
    format!(
        "{AUTH_URL}?callback_url={}&code_challenge={}&code_challenge_method=S256&state={}&key_label=Fascia",
        percent_encode(callback),
        pkce.challenge,
        pkce.state
    )
}

/// The query parameters of a request line like `GET /callback?code=… HTTP/1.1`.
fn query_params(request_line: &str) -> Vec<(String, String)> {
    let target = request_line.split_whitespace().nth(1).unwrap_or_default();
    let Some((_, query)) = target.split_once('?') else {
        return Vec::new();
    };
    query
        .split('&')
        .map(|pair| {
            let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
            (percent_decode(key), percent_decode(value))
        })
        .collect()
}

fn respond(mut stream: TcpStream, title: &str, message: &str) {
    let body = format!(
        "<!doctype html><meta charset=utf-8><title>{title}</title>\
         <body style=\"font-family:system-ui;background:#1b1b1b;color:#ddd;display:grid;place-items:center;height:90vh\">\
         <div style=\"text-align:center\"><h2>{title}</h2><p>{message}</p></div>"
    );
    let _ = write!(
        stream,
        "HTTP/1.1 200 OK\r\ncontent-type: text/html; charset=utf-8\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
}

/// Opens `url` in the user's default browser.
pub fn open_browser(url: &str) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    let result = std::process::Command::new("rundll32")
        .args(["url.dll,FileProtocolHandler", url])
        .spawn();
    #[cfg(target_os = "macos")]
    let result = std::process::Command::new("open").arg(url).spawn();
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let result = std::process::Command::new("xdg-open").arg(url).spawn();
    result
        .map(|_| ())
        .map_err(|e| format!("couldn't open a browser ({e}); visit {url}"))
}

/// Runs the whole sign-in: opens the browser, waits for the redirect, and
/// exchanges the code. Returns the new API key. `cancel` aborts the wait.
pub fn openrouter_sign_in(cancel: &AtomicBool) -> Result<String, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("couldn't listen for the sign-in: {e}"))?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("couldn't listen for the sign-in: {e}"))?;
    let pkce = Pkce::new()?;
    open_browser(&auth_url(
        &format!("http://localhost:{port}/callback"),
        &pkce,
    ))?;

    let started = Instant::now();
    let code = loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("Sign-in cancelled.".into());
        }
        if started.elapsed() > SIGN_IN_TIMEOUT {
            return Err("Sign-in timed out; try again.".into());
        }
        let stream = match listener.accept() {
            Ok((stream, _)) => stream,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(100));
                continue;
            }
            Err(e) => return Err(format!("sign-in callback failed: {e}")),
        };
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let mut request_line = String::new();
        if BufReader::new(&stream)
            .read_line(&mut request_line)
            .is_err()
        {
            continue;
        }
        // Anything else the browser asks for (a favicon) is ignored.
        if !request_line.contains("/callback") {
            respond(stream, "Fascia", "");
            continue;
        }
        let params = query_params(&request_line);
        let get = |key: &str| {
            params
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.clone())
        };
        if get("state").as_deref() != Some(pkce.state.as_str()) {
            respond(
                stream,
                "Sign-in failed",
                "This sign-in link is stale. Start again from Fascia.",
            );
            return Err("Sign-in failed: the response didn't match this attempt.".into());
        }
        match get("code") {
            Some(code) if !code.is_empty() => {
                respond(
                    stream,
                    "Signed in to Fascia",
                    "You can close this tab and return to Fascia.",
                );
                break code;
            }
            _ => {
                let reason = get("error").unwrap_or_else(|| "no code was returned".into());
                respond(stream, "Sign-in cancelled", &reason);
                return Err(format!("Sign-in didn't complete: {reason}."));
            }
        }
    };

    let response = post_json(
        EXCHANGE_URL,
        &[],
        &json!({
            "code": code,
            "code_verifier": pkce.verifier,
            "code_challenge_method": "S256",
        }),
    )?;
    response["key"]
        .as_str()
        .filter(|key| !key.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("OpenRouter didn't return a key: {response}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_url_matches_rfc_4648_without_padding() {
        assert_eq!(base64_url(b""), "");
        assert_eq!(base64_url(b"f"), "Zg");
        assert_eq!(base64_url(b"fo"), "Zm8");
        assert_eq!(base64_url(b"foo"), "Zm9v");
        assert_eq!(base64_url(b"foob"), "Zm9vYg");
        assert_eq!(base64_url(&[0xfb, 0xff]), "-_8");
    }

    /// RFC 7636 appendix B's worked example.
    #[test]
    fn s256_challenge_matches_the_rfc_example() {
        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        assert_eq!(
            base64_url(&Sha256::digest(verifier.as_bytes())),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
    }

    #[test]
    fn auth_url_carries_the_challenge_and_an_encoded_callback() {
        let pkce = Pkce::new().unwrap();
        assert_eq!(pkce.verifier.len(), 43);
        let url = auth_url("http://localhost:4567/callback", &pkce);
        assert!(url.starts_with(
            "https://openrouter.ai/auth?callback_url=http%3A%2F%2Flocalhost%3A4567%2Fcallback&"
        ));
        assert!(url.contains(&format!("code_challenge={}", pkce.challenge)));
        assert!(url.contains("code_challenge_method=S256"));
    }

    #[test]
    fn callback_query_is_parsed_and_decoded() {
        let params = query_params("GET /callback?code=abc%2Bdef&state=x_y HTTP/1.1\r\n");
        assert_eq!(
            params,
            vec![
                ("code".to_string(), "abc+def".to_string()),
                ("state".to_string(), "x_y".to_string()),
            ]
        );
        assert!(query_params("GET /favicon.ico HTTP/1.1").is_empty());
        assert_eq!(percent_decode("100%"), "100%");
    }
}
