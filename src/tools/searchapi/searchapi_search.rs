//! Google web search through [SearchApi](https://www.searchapi.io/docs/google).
//!
//! Needs an API key, read from `SEARCHAPI_API_KEY` or set with
//! [`with_api_key`](SearchApiSearch::with_api_key). Calls `GET /api/v1/search?engine=google`
//! with the key as a Bearer token and maps `organic_results` to title, link and snippet.
//!
//! ```no_run
//! use langchain_rust::tools::{SearchApiSearch, Tool};
//! use serde_json::json;
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! // Reads SEARCHAPI_API_KEY.
//! let searchapi = SearchApiSearch::new().with_max_results(3)?;
//! println!("{}", searchapi.run(json!("tokio release notes")).await?);
//! # Ok(())
//! # }
//! ```

use std::{error::Error, time::Duration};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::tools::Tool;

pub const SEARCHAPI_API_BASE: &str = "https://www.searchapi.io";
pub const DEFAULT_SEARCHAPI_MAX_RESULTS: u32 = 5;
/// Google returns at most 10 organic results per page.
const MAX_RESULTS: u32 = 10;
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_ERROR_BODY_CHARS: usize = 500;
/// The `error` SearchApi sends with HTTP 200 when Google has nothing for the query.
const NO_RESULTS_ERROR: &str = "Google didn't return any results.";

#[derive(Debug, Deserialize)]
struct SearchResponse {
    #[serde(default)]
    organic_results: Vec<SearchApiResult>,
    #[serde(default)]
    error: Option<String>,
}

/// One organic Google result.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct SearchApiResult {
    #[serde(default)]
    pub position: Option<u32>,
    #[serde(default)]
    pub title: Option<String>,
    /// The result URL. Some are `https://www.google.com/goto?url=...` redirects that land on
    /// the page when opened; [`domain`](Self::domain) names the real site.
    #[serde(default)]
    pub link: String,
    #[serde(default)]
    pub snippet: Option<String>,
    /// Host of the page, e.g. `crates.io`. Not always present.
    #[serde(default)]
    pub domain: Option<String>,
    /// Publisher name as Google shows it, e.g. `Reddit · r/rust`.
    #[serde(default)]
    pub source: Option<String>,
}

/// Web search tool backed by SearchApi's Google engine.
///
/// Tool output: numbered `Title / URL / Site` blocks followed by the snippet. No results gives
/// a plain message instead of an error. Use [`search`](Self::search) for typed results.
#[derive(Debug, Clone)]
pub struct SearchApiSearch {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
    max_results: u32,
    location: Option<String>,
    gl: Option<String>,
    hl: Option<String>,
}

impl Default for SearchApiSearch {
    fn default() -> Self {
        Self::new()
    }
}

impl SearchApiSearch {
    /// Reads the key from `SEARCHAPI_API_KEY` (see [`with_api_key`](Self::with_api_key)).
    pub fn new() -> Self {
        Self {
            client: build_client(DEFAULT_TIMEOUT),
            base_url: SEARCHAPI_API_BASE.to_string(),
            api_key: std::env::var("SEARCHAPI_API_KEY").unwrap_or_default(),
            max_results: DEFAULT_SEARCHAPI_MAX_RESULTS,
            location: None,
            gl: None,
            hl: None,
        }
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = api_key.into();
        self
    }

    /// API origin, `https://www.searchapi.io` by default. Mostly for tests and proxies.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    /// Request timeout, 30 s by default.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.client = build_client(timeout);
        self
    }

    /// Results per query, 1 to 10 (default 5). Google returns up to 10 per page, so the
    /// list is cut on our side.
    pub fn with_max_results(mut self, max_results: u32) -> Result<Self, Box<dyn Error>> {
        if !(1..=MAX_RESULTS).contains(&max_results) {
            return Err(format!("max_results must be 1-{MAX_RESULTS}, got {max_results}").into());
        }
        self.max_results = max_results;
        Ok(self)
    }

    /// Where the search originates, e.g. `"Austin, Texas"`.
    pub fn with_location(mut self, location: impl Into<String>) -> Self {
        self.location = Some(location.into());
        self
    }

    /// Country code, e.g. `"us"`.
    pub fn with_gl(mut self, gl: impl Into<String>) -> Self {
        self.gl = Some(gl.into());
        self
    }

    /// Interface language, e.g. `"en"`.
    pub fn with_hl(mut self, hl: impl Into<String>) -> Self {
        self.hl = Some(hl.into());
        self
    }

    /// Runs one search.
    pub async fn search(&self, query: &str) -> Result<Vec<SearchApiResult>, Box<dyn Error>> {
        if query.trim().is_empty() {
            return Err("query cannot be empty".into());
        }
        if self.api_key.trim().is_empty() {
            return Err("SEARCHAPI_API_KEY is not set (or use with_api_key)".into());
        }
        let mut params = vec![("engine", "google"), ("q", query)];
        for (name, value) in [
            ("location", &self.location),
            ("gl", &self.gl),
            ("hl", &self.hl),
        ] {
            if let Some(value) = value {
                params.push((name, value.as_str()));
            }
        }
        let response = self
            .client
            .get(format!("{}/api/v1/search", self.base_url))
            .bearer_auth(&self.api_key)
            .query(&params)
            .send()
            .await?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            let text: String = text.chars().take(MAX_ERROR_BODY_CHARS).collect();
            return Err(format!("SearchApi search failed ({status}): {text}").into());
        }
        let response: SearchResponse = response.json().await?;
        match response.error.as_deref() {
            None | Some(NO_RESULTS_ERROR) => {}
            Some(error) => return Err(format!("SearchApi search failed: {error}").into()),
        }
        let mut results = response.organic_results;
        results.retain(|result| !result.link.trim().is_empty());
        results.truncate(self.max_results as usize);
        Ok(results)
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

fn format_results(results: &[SearchApiResult]) -> String {
    results
        .iter()
        .enumerate()
        .map(|(i, result)| {
            let title = non_empty(result.title.as_deref()).unwrap_or("(untitled)");
            let mut text = format!("[{}] Title: {title}\nURL: {}", i + 1, result.link);
            if let Some(site) =
                non_empty(result.domain.as_deref()).or(non_empty(result.source.as_deref()))
            {
                text.push_str(&format!("\nSite: {site}"));
            }
            if let Some(snippet) = non_empty(result.snippet.as_deref()) {
                text.push_str(&format!("\nSnippet: {snippet}"));
            }
            text
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[async_trait]
impl Tool for SearchApiSearch {
    fn name(&self) -> String {
        "searchapi-search".to_string()
    }

    fn description(&self) -> String {
        "Searches Google through SearchApi and returns the top organic results with title, \
         URL, site and snippet. Useful for current events and facts that need a source. \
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
