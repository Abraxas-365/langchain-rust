//! Web search through [upAPI](https://upapi.io/docs).
//!
//! Needs an upAPI key: set `UPAPI_API_KEY` or call [`with_api_key`](UpapiSearch::with_api_key).
//! Calls go to `POST /web-search.post` with the key in the `X-Api-Key` header.
//!
//! ```no_run
//! use langchain_rust::tools::{Tool, UpapiSearch};
//! use serde_json::json;
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! // Reads UPAPI_API_KEY.
//! let upapi = UpapiSearch::new().with_max_results(3)?;
//! println!("{}", upapi.run(json!("tokio release notes")).await?);
//! # Ok(())
//! # }
//! ```

use std::{error::Error, time::Duration};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::tools::Tool;

pub const UPAPI_API_BASE: &str = "https://api.upapi.io";
pub const DEFAULT_UPAPI_MAX_RESULTS: u32 = 5;
const MAX_RESULTS: u32 = 100;
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_ERROR_BODY_CHARS: usize = 500;

#[derive(Debug, Deserialize)]
struct SearchResponse {
    #[serde(default)]
    results: Vec<UpapiResult>,
}

/// One search result.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct UpapiResult {
    #[serde(default)]
    pub position: Option<u32>,
    pub url: String,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub domain: Option<String>,
    #[serde(default)]
    pub snippet: Option<String>,
}

/// Web search tool backed by upAPI's `web-search.post` operation.
///
/// Tool output: numbered `Title / URL` blocks followed by the snippet. No results gives a
/// plain message instead of an error. Use [`search`](Self::search) for typed results.
#[derive(Debug, Clone)]
pub struct UpapiSearch {
    client: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
    max_results: u32,
}

impl Default for UpapiSearch {
    fn default() -> Self {
        Self::new()
    }
}

impl UpapiSearch {
    /// Reads the key from `UPAPI_API_KEY`.
    pub fn new() -> Self {
        Self {
            client: build_client(DEFAULT_TIMEOUT),
            base_url: UPAPI_API_BASE.to_string(),
            api_key: std::env::var("UPAPI_API_KEY")
                .ok()
                .filter(|k| !k.trim().is_empty()),
            max_results: DEFAULT_UPAPI_MAX_RESULTS,
        }
    }

    /// Use this key instead of `UPAPI_API_KEY`.
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        let api_key = api_key.into();
        self.api_key = (!api_key.trim().is_empty()).then_some(api_key);
        self
    }

    /// API origin, `https://api.upapi.io` by default. Mostly for tests and proxies.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    /// Request timeout, 30 s by default.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.client = build_client(timeout);
        self
    }

    /// Results per query, 1 to 100 (default 5).
    pub fn with_max_results(mut self, max_results: u32) -> Result<Self, Box<dyn Error>> {
        if !(1..=MAX_RESULTS).contains(&max_results) {
            return Err(format!("max_results must be 1-{MAX_RESULTS}, got {max_results}").into());
        }
        self.max_results = max_results;
        Ok(self)
    }

    /// Runs one search.
    ///
    /// A failed call returns the status, the start of the response body and, when the
    /// server sent `Retry-After`, how long it asks you to wait (a 429 or a 503).
    pub async fn search(&self, query: &str) -> Result<Vec<UpapiResult>, Box<dyn Error>> {
        if query.trim().is_empty() {
            return Err("query cannot be empty".into());
        }
        let api_key = self
            .api_key
            .as_deref()
            .ok_or("upAPI key missing: set UPAPI_API_KEY or call with_api_key")?;
        let body = json!({ "query": query, "maxResults": self.max_results });
        let response = self
            .client
            .post(format!("{}/web-search.post", self.base_url))
            .header("X-Api-Key", api_key)
            .json(&body)
            .send()
            .await?;
        let status = response.status();
        if !status.is_success() {
            let retry_after = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .map(str::to_string);
            let text = response.text().await.unwrap_or_default();
            let text: String = text.chars().take(MAX_ERROR_BODY_CHARS).collect();
            let hint = retry_after
                .map(|secs| format!(" (retry after {secs}s)"))
                .unwrap_or_default();
            return Err(format!("upAPI search failed ({status}){hint}: {text}").into());
        }
        let response: SearchResponse = response.json().await?;
        Ok(response.results)
    }
}

fn build_client(timeout: Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(timeout)
        .build()
        .expect("failed to build reqwest client")
}

fn non_empty(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|v| !v.is_empty())
}

fn format_results(results: &[UpapiResult]) -> String {
    results
        .iter()
        .enumerate()
        .map(|(i, result)| {
            let title = non_empty(result.title.as_deref()).unwrap_or("(untitled)");
            let mut text = format!("[{}] Title: {title}\nURL: {}", i + 1, result.url);
            if let Some(snippet) = non_empty(result.snippet.as_deref()) {
                text.push_str(&format!("\nSnippet: {snippet}"));
            }
            text
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[async_trait]
impl Tool for UpapiSearch {
    fn name(&self) -> String {
        "upapi-search".to_string()
    }

    fn description(&self) -> String {
        "Searches the web with upAPI and returns ranked results with title, URL and a \
         snippet of each page. Useful for current events and facts that need a source. \
         Input should be a search query."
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
                .or_else(|| map.get("input"))
                .and_then(Value::as_str)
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
