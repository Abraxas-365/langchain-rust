use super::*;
use mockito::Matcher;

fn tool(server: &mockito::Server) -> UpapiSearch {
    UpapiSearch::new()
        .with_api_key("test-key")
        .with_base_url(server.url())
}

fn results_body() -> String {
    json!({
        "results": [
            {
                "position": 1,
                "url": "https://github.com/tokio-rs/tokio/releases",
                "title": "Releases · tokio-rs/tokio",
                "domain": "github.com",
                "snippet": "  runtime: stabilize `worker_index()`  "
            },
            {
                "position": 2,
                "url": "https://example.com/b",
                "title": "",
                "domain": "example.com",
                "snippet": "A page about b."
            },
            {
                "position": 3,
                "url": "https://example.com/c"
            }
        ]
    })
    .to_string()
}

#[tokio::test]
async fn sends_key_header_and_formats_results() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/web-search.post")
        .match_header("x-api-key", "test-key")
        .match_body(Matcher::Json(json!({"query": "tokio", "maxResults": 5})))
        .with_header("content-type", "application/json")
        .with_body(results_body())
        .create_async()
        .await;

    let out = tool(&server).run(json!("tokio")).await.unwrap();
    mock.assert_async().await;
    assert_eq!(
        out,
        "[1] Title: Releases · tokio-rs/tokio\n\
         URL: https://github.com/tokio-rs/tokio/releases\n\
         Snippet: runtime: stabilize `worker_index()`\n\n\
         [2] Title: (untitled)\n\
         URL: https://example.com/b\n\
         Snippet: A page about b.\n\n\
         [3] Title: (untitled)\n\
         URL: https://example.com/c"
    );
}

#[tokio::test]
async fn max_results_and_input_field() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("POST", "/web-search.post")
        .match_body(Matcher::Json(json!({"query": "rust", "maxResults": 2})))
        .with_header("content-type", "application/json")
        .with_body(json!({"results": []}).to_string())
        .create_async()
        .await;

    let tool = tool(&server).with_max_results(2).unwrap();
    let input = tool.parse_input(r#"{"input": "rust"}"#).await;
    let out = tool.run(input).await.unwrap();
    mock.assert_async().await;
    assert_eq!(out, "No results found for query: rust");
}

#[tokio::test]
async fn unauthorized_includes_status_and_body() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/web-search.post")
        .with_status(401)
        .with_body(r#"{"code":"UNAUTHORIZED"}"#)
        .create_async()
        .await;

    let err = tool(&server).search("rust").await.unwrap_err().to_string();
    assert!(err.contains("401"), "{err}");
    assert!(err.contains("UNAUTHORIZED"), "{err}");
}

#[tokio::test]
async fn rate_limit_reports_retry_after() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/web-search.post")
        .with_status(429)
        .with_header("retry-after", "15")
        .with_body(r#"{"code":"RATE_LIMITED"}"#)
        .create_async()
        .await;

    let err = tool(&server).search("rust").await.unwrap_err().to_string();
    assert!(err.contains("429"), "{err}");
    assert!(err.contains("retry after 15s"), "{err}");
    assert!(err.contains("RATE_LIMITED"), "{err}");
}

#[tokio::test]
async fn unavailable_reports_retry_after() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("POST", "/web-search.post")
        .with_status(503)
        .with_header("retry-after", "5")
        .with_body("search unavailable")
        .create_async()
        .await;

    let err = tool(&server).search("rust").await.unwrap_err().to_string();
    assert!(err.contains("503"), "{err}");
    assert!(err.contains("retry after 5s"), "{err}");
    assert!(err.contains("search unavailable"), "{err}");
}

#[tokio::test]
async fn missing_key_fails_before_any_request() {
    let err = UpapiSearch::new()
        .with_api_key("")
        .search("rust")
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("UPAPI_API_KEY"), "{err}");
}

#[tokio::test]
async fn rejects_bad_input() {
    assert!(UpapiSearch::new().with_max_results(0).is_err());
    assert!(UpapiSearch::new().with_max_results(101).is_err());
    assert!(UpapiSearch::new().search("  ").await.is_err());
    assert!(UpapiSearch::new().run(json!(42)).await.is_err());
}

/// Hits the real API: `UPAPI_API_KEY=... cargo test upapi -- --ignored`.
#[tokio::test]
#[ignore]
async fn live_search() {
    let results = UpapiSearch::new()
        .with_max_results(3)
        .unwrap()
        .search("tokio rust async runtime")
        .await
        .unwrap();
    assert!(!results.is_empty());
    assert!(results.iter().all(|r| r.url.starts_with("http")));
}
