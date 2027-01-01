//! Web search through [TinyFish](https://docs.tinyfish.ai/tinysearch).
//!
//! Each call is one `GET` to the TinyFish Search API, which returns one page of ranked
//! results with title, URL, snippet and, when known, a date. The key comes
//! from `TINYFISH_API_KEY` or [`with_api_key`](TinyFishSearch::with_api_key) and is sent
//! in the `X-API-Key` header. Requests also name the calling app in `X-TF-Client-Name`
//! (`langchain-rust` unless [`with_client_name`](TinyFishSearch::with_client_name) says
//! otherwise).
//!
//! ```no_run
//! use langchain_rust::tools::{TinyFishSearch, Tool};
//! use serde_json::json;
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! // Reads TINYFISH_API_KEY.
//! let tinyfish = TinyFishSearch::new().with_max_results(3)?;
//! println!("{}", tinyfish.run(json!("tokio release notes")).await?);
//! # Ok(())
//! # }
//! ```

use std::{error::Error, time::Duration};

use async_trait::async_trait;
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::tools::Tool;

pub const TINYFISH_API_BASE: &str = "https://api.search.tinyfish.ai";
pub const DEFAULT_TINYFISH_MAX_RESULTS: u32 = 5;
pub const DEFAULT_TINYFISH_CLIENT_NAME: &str = "langchain-rust";
// The API has no count parameter, so results are capped client-side.
const MAX_RESULTS: u32 = 10;
const MAX_QUERY_CHARS: usize = 2000;
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_ERROR_CHARS: usize = 300;

#[derive(Debug, Deserialize)]
struct SearchResponse {
    results: Option<Vec<Value>>,
}

#[derive(Debug, Deserialize)]
struct RawResult {
    #[serde(default)]
    title: Option<Value>,
    #[serde(default)]
    url: Option<Value>,
    #[serde(default)]
    snippet: Option<Value>,
    #[serde(default)]
    date: Option<Value>,
    #[serde(default)]
    site_name: Option<Value>,
}

/// One search result.
#[derive(Debug, Clone, PartialEq)]
pub struct TinyFishResult {
    pub title: Option<String>,
    pub url: String,
    pub snippet: Option<String>,
    /// The page's date, when TinyFish knows it.
    pub published: Option<String>,
    pub site_name: Option<String>,
}

/// Web search tool backed by the TinyFish Search API.
///
/// Tool output: numbered `Title / URL` blocks followed by the snippet. No results gives a
/// plain message instead of an error. Use [`search`](Self::search) for typed results.
#[derive(Debug, Clone)]
pub struct TinyFishSearch {
    client: reqwest::Client,
    base_url: String,
    // SecretString keeps the key out of `{:?}` output.
    api_key: Option<SecretString>,
    client_name: String,
    max_results: u32,
    country: Option<String>,
}

impl Default for TinyFishSearch {
    fn default() -> Self {
        Self::new()
    }
}

impl TinyFishSearch {
    /// Reads the key from `TINYFISH_API_KEY`.
    pub fn new() -> Self {
        Self {
            client: build_client(DEFAULT_TIMEOUT),
            base_url: TINYFISH_API_BASE.to_string(),
            api_key: std::env::var("TINYFISH_API_KEY").ok().and_then(secret_key),
            client_name: DEFAULT_TINYFISH_CLIENT_NAME.to_string(),
            max_results: DEFAULT_TINYFISH_MAX_RESULTS,
            country: None,
        }
    }

    /// Use this key instead of `TINYFISH_API_KEY`.
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = secret_key(api_key.into());
        self
    }

    /// App name sent as `X-TF-Client-Name` (`langchain-rust` by default).
    pub fn with_client_name(mut self, client_name: impl Into<String>) -> Self {
        self.client_name = client_name.into();
        self
    }

    /// API origin, `https://api.search.tinyfish.ai` by default. Mostly for tests and proxies.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    /// Request timeout, 30 s by default.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.client = build_client(timeout);
        self
    }

    /// Results per query, 1 to 10 (default 5).
    pub fn with_max_results(mut self, max_results: u32) -> Result<Self, Box<dyn Error>> {
        if !(1..=MAX_RESULTS).contains(&max_results) {
            return Err(format!("max_results must be 1-{MAX_RESULTS}, got {max_results}").into());
        }
        self.max_results = max_results;
        Ok(self)
    }

    /// Two-letter country code for localized results, such as `US` or `DE`. When unset,
    /// TinyFish picks results for the US in English.
    pub fn with_country(mut self, country: impl Into<String>) -> Result<Self, Box<dyn Error>> {
        let country = country.into();
        let country = country.trim();
        if country.len() != 2 || !country.chars().all(|c| c.is_ascii_alphabetic()) {
            return Err(
                format!("location must be a two-letter country code, got {country:?}").into(),
            );
        }
        self.country = Some(country.to_ascii_uppercase());
        Ok(self)
    }

    /// Runs one search.
    pub async fn search(&self, query: &str) -> Result<Vec<TinyFishResult>, Box<dyn Error>> {
        if query.trim().is_empty() {
            return Err("query cannot be empty".into());
        }
        let key = self
            .api_key
            .as_ref()
            .ok_or("TinyFish needs an API key: set TINYFISH_API_KEY or use with_api_key")?
            .expose_secret();
        // Not every version of the `http` crate rejects these in a header value.
        if !key.chars().all(|c| matches!(c, ' '..='~')) {
            return Err("the TinyFish API key has characters that are not printable ASCII".into());
        }
        let mut params = vec![(
            "query",
            query.chars().take(MAX_QUERY_CHARS).collect::<String>(),
        )];
        if let Some(country) = &self.country {
            params.push(("location", country.clone()));
        }
        let response = self
            .client
            .get(format!("{}/", self.base_url))
            .header("X-API-Key", key)
            .header("X-TF-Client-Name", &self.client_name)
            .query(&params)
            .send()
            .await?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            let text: String = text.chars().take(MAX_ERROR_CHARS).collect();
            return Err(format!("TinyFish search failed ({status}): {text}").into());
        }
        let body = response.text().await?;
        let response: SearchResponse = serde_json::from_str(&body)
            .map_err(|_| "TinyFish search returned a body that is not JSON")?;
        let rows = response
            .results
            .ok_or("TinyFish search response has no results list")?;
        Ok(rows
            .into_iter()
            .filter_map(parse_row)
            .take(self.max_results as usize)
            .collect())
    }
}

fn build_client(timeout: Duration) -> reqwest::Client {
    // A redirect would resend the key header to another host.
    reqwest::Client::builder()
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("failed to build reqwest client")
}

/// Trims the key so a pasted trailing newline never reaches a header.
fn secret_key(key: String) -> Option<SecretString> {
    let key = key.trim();
    (!key.is_empty()).then(|| SecretString::from(key.to_string()))
}

fn string(value: Option<Value>) -> Option<String> {
    match value {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s),
        _ => None,
    }
}

/// Keeps a row only when it has an http(s) URL; other fields are optional text.
fn parse_row(row: Value) -> Option<TinyFishResult> {
    let raw: RawResult = serde_json::from_value(row).ok()?;
    let url = string(raw.url)?.trim().to_string();
    let parsed = reqwest::Url::parse(&url).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return None;
    }
    Some(TinyFishResult {
        title: string(raw.title),
        url,
        snippet: string(raw.snippet),
        published: string(raw.date),
        site_name: string(raw.site_name),
    })
}

fn format_results(results: &[TinyFishResult]) -> String {
    results
        .iter()
        .enumerate()
        .map(|(i, result)| {
            let title = result
                .title
                .as_deref()
                .map(str::trim)
                .unwrap_or("(untitled)");
            let mut text = format!("[{}] Title: {title}\nURL: {}", i + 1, result.url);
            if let Some(published) = result.published.as_deref() {
                text.push_str(&format!("\nPublished: {}", published.trim()));
            }
            if let Some(snippet) = result.snippet.as_deref() {
                text.push_str(&format!("\nSnippet: {}", snippet.trim()));
            }
            text
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[async_trait]
impl Tool for TinyFishSearch {
    fn name(&self) -> String {
        "tinyfish-search".to_string()
    }

    fn description(&self) -> String {
        "Searches the web with TinyFish and returns ranked results with title, URL and \
         snippet. Useful for current events and facts that need a source. Input should be \
         a search query."
            .to_string()
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The web search query"
                }
            },
            "required": ["query"]
        })
    }

    /// Accepts a raw query, `{"query": ...}` (tool calling) or `{"input": ...}`.
    async fn parse_input(&self, input: &str) -> Value {
        match serde_json::from_str::<Value>(input) {
            Ok(value @ Value::Object(_)) => value,
            _ => Value::String(input.to_string()),
        }
    }

    async fn run(&self, input: Value) -> Result<String, Box<dyn Error>> {
        let query = match &input {
            Value::String(query) => query.as_str(),
            Value::Object(map) => map
                .get("query")
                .and_then(Value::as_str)
                .or_else(|| map.get("input").and_then(Value::as_str))
                .ok_or("expected a string or an object with a `query` field")?,
            _ => return Err("expected a string or an object with a `query` field".into()),
        };
        let results = self.search(query).await?;
        if results.is_empty() {
            return Ok(format!("No results found for query: {query}"));
        }
        Ok(format_results(&results))
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
