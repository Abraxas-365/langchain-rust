//! Web search with query-relevant Highlights through [Context.dev](https://docs.context.dev/api-reference/web-scraping/search).

use std::{error::Error, time::Duration};

use async_trait::async_trait;
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::tools::Tool;

const SEARCH_URL: &str = "https://api.context.dev/v1/web/search";
const MAX_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

/// A cited search result. `highlights` contains only successfully retrieved passages.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextSearchResult {
    pub title: String,
    pub url: String,
    pub description: Option<String>,
    pub highlights: Vec<String>,
}

/// Errors contain neither request credentials nor arbitrary upstream response bodies.
#[derive(Debug, thiserror::Error)]
pub enum ContextSearchError {
    #[error("{0}")]
    InvalidInput(&'static str),
    #[error("Context search request failed (HTTP {0})")]
    Http(u16),
    #[error("Context search request failed or timed out")]
    Request,
    #[error("Context search response exceeds 2 MiB")]
    ResponseTooLarge,
    #[error("Context search returned an invalid or partial response")]
    InvalidResponse,
}

/// Optional Context.dev search tool. Reads `CONTEXT_DEV_API_KEY` and requests Highlights
/// by default. Use [`search`](Self::search) for typed results or [`Tool::call`] in an agent.
/// Requests have a 30-second total timeout and a 2 MiB response limit.
#[derive(Debug, Clone)]
pub struct ContextSearch {
    client: reqwest::Client,
    api_key: SecretString,
    num_results: u32,
}

impl Default for ContextSearch {
    fn default() -> Self {
        Self::new()
    }
}

impl ContextSearch {
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(30))
                .redirect(reqwest::redirect::Policy::none())
                .retry(reqwest::retry::never())
                .https_only(true)
                .build()
                .expect("failed to build Context search client"),
            api_key: std::env::var("CONTEXT_DEV_API_KEY")
                .unwrap_or_default()
                .into(),
            num_results: 5,
        }
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = api_key.into().into();
        self
    }

    /// Results per query, 1 to 100 (default 5, like the other search tools).
    pub fn with_num_results(mut self, num_results: u32) -> Result<Self, ContextSearchError> {
        if !(1..=100).contains(&num_results) {
            return Err(ContextSearchError::InvalidInput(
                "num_results must be between 1 and 100",
            ));
        }
        self.num_results = num_results;
        Ok(self)
    }

    /// Searches the web and returns at most the requested number of cited results.
    /// Missing or unsuccessful Highlights leave `highlights` empty; descriptions remain
    /// search snippets, rather than being presented as retrieved page content.
    pub async fn search(
        &self,
        query: &str,
    ) -> Result<Vec<ContextSearchResult>, ContextSearchError> {
        if query.trim().is_empty() || query.chars().count() > 500 {
            return Err(ContextSearchError::InvalidInput(
                "query must contain between 1 and 500 characters",
            ));
        }
        let key = self.api_key.expose_secret();
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_graphic()) {
            return Err(ContextSearchError::InvalidInput(
                "CONTEXT_DEV_API_KEY must be a nonempty ASCII token",
            ));
        }
        let mut response = self
            .client
            .post(SEARCH_URL)
            .bearer_auth(key)
            .json(&json!({
                "query": query,
                "numResults": self.num_results,
                "highlightsOptions": {"enabled": true}
            }))
            .send()
            .await
            .map_err(|_| ContextSearchError::Request)?;
        if response.status() != reqwest::StatusCode::OK {
            return Err(ContextSearchError::Http(response.status().as_u16()));
        }
        if response
            .content_length()
            .is_some_and(|length| length > MAX_RESPONSE_BYTES as u64)
        {
            return Err(ContextSearchError::ResponseTooLarge);
        }
        let mut body = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| ContextSearchError::Request)?
        {
            if chunk.len() > MAX_RESPONSE_BYTES - body.len() {
                return Err(ContextSearchError::ResponseTooLarge);
            }
            body.extend_from_slice(&chunk);
        }
        decode_results(&body, self.num_results as usize)
    }
}

#[derive(Deserialize)]
struct SearchResponse {
    results: Vec<RawResult>,
}

#[derive(Deserialize)]
struct RawResult {
    title: String,
    url: String,
    description: Option<String>,
    highlights: Option<RawHighlights>,
}

#[derive(Deserialize)]
struct RawHighlights {
    code: String,
    highlights: Option<Vec<String>>,
}

fn decode_results(
    body: &[u8],
    limit: usize,
) -> Result<Vec<ContextSearchResult>, ContextSearchError> {
    if body.len() > MAX_RESPONSE_BYTES {
        return Err(ContextSearchError::ResponseTooLarge);
    }
    let value: Value =
        serde_json::from_slice(body).map_err(|_| ContextSearchError::InvalidResponse)?;
    if value.get("partial").is_some_and(|v| v != false) {
        return Err(ContextSearchError::InvalidResponse);
    }
    let response: SearchResponse =
        serde_json::from_value(value).map_err(|_| ContextSearchError::InvalidResponse)?;
    let mut results = Vec::new();
    for result in response.results {
        let url = url::Url::parse(&result.url).map_err(|_| ContextSearchError::InvalidResponse)?;
        if !matches!(url.scheme(), "http" | "https")
            || url.host_str().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.port_or_known_default() == Some(0)
            || result
                .url
                .chars()
                .any(|c| c.is_whitespace() || c.is_control() || c == '\\')
        {
            return Err(ContextSearchError::InvalidResponse);
        }
        let highlights = match result.highlights {
            Some(highlights) if highlights.code == "SUCCESS" => highlights
                .highlights
                .ok_or(ContextSearchError::InvalidResponse)?
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect(),
            _ => Vec::new(),
        };
        results.push(ContextSearchResult {
            title: result.title,
            url: result.url,
            description: result.description,
            highlights,
        });
    }
    results.truncate(limit);
    Ok(results)
}

fn format_results(results: &[ContextSearchResult]) -> String {
    results
        .iter()
        .enumerate()
        .map(|(i, result)| {
            let title = if result.title.trim().is_empty() {
                "(untitled)"
            } else {
                result.title.trim()
            };
            let mut text = format!("[{}] Title: {title}\nURL: {}", i + 1, result.url);
            if !result.highlights.is_empty() {
                text.push_str("\nHighlights:");
                for passage in &result.highlights {
                    text.push_str(&format!("\n- {passage}"));
                }
            } else if let Some(description) = result
                .description
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                text.push_str(&format!("\nDescription: {description}"));
            }
            text
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[async_trait]
impl Tool for ContextSearch {
    fn name(&self) -> String {
        "context-search".to_string()
    }

    fn description(&self) -> String {
        "Searches the web with Context.dev and returns cited Highlights relevant to the search query, or a labeled search description when passages are unavailable.".to_string()
    }

    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"query": {"type": "string", "description": "The web search query", "minLength": 1, "maxLength": 500}}, "required": ["query"]})
    }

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
                .ok_or(ContextSearchError::InvalidInput(
                    "expected a string or an object with a query field",
                ))?,
            _ => {
                return Err(ContextSearchError::InvalidInput(
                    "expected a string or an object with a query field",
                )
                .into())
            }
        };
        let results = self.search(query).await?;
        if results.is_empty() {
            return Ok("No results found.".to_string());
        }
        Ok(format_results(&results))
    }
}

#[cfg(test)]
#[path = "context/tests.rs"]
mod tests;
