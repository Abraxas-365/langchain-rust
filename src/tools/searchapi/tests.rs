use super::*;
use mockito::Matcher;

fn tool(server: &mockito::Server) -> SearchApiSearch {
    SearchApiSearch::new()
        .with_api_key("test-key")
        .with_base_url(server.url())
}

fn results_body() -> String {
    json!({
        "search_metadata": {"status": "Success"},
        "organic_results": [
            {
                "position": 1,
                "title": "tokio - Rust",
                "link": "https://docs.rs/tokio/latest/tokio/",
                "domain": "docs.rs",
                "source": "Docs.rs",
                "snippet": "  A runtime for writing reliable network applications.  "
            },
            {
                "position": 2,
                "title": "",
                "link": "https://www.google.com/goto?url=CAESabc",
                "source": "Reddit · r/rust",
                "snippet": "Which async runtime?"
            },
            {
                "position": 3,
                "title": "No link"
            },
            {
                "position": 4,
                "link": "https://example.com/d"
            }
        ]
    })
    .to_string()
}

#[tokio::test]
async fn search_sends_bearer_key_and_google_engine() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("GET", "/api/v1/search")
        .match_header("authorization", "Bearer test-key")
        .match_query(Matcher::AllOf(vec![
            Matcher::UrlEncoded("engine".into(), "google".into()),
            Matcher::UrlEncoded("q".into(), "tokio runtime".into()),
        ]))
        .with_header("content-type", "application/json")
        .with_body(results_body())
        .create_async()
        .await;

    let out = tool(&server).run(json!("tokio runtime")).await.unwrap();
    mock.assert_async().await;
    assert_eq!(
        out,
        "[1] Title: tokio - Rust\n\
         URL: https://docs.rs/tokio/latest/tokio/\n\
         Site: docs.rs\n\
         Snippet: A runtime for writing reliable network applications.\n\n\
         [2] Title: (untitled)\n\
         URL: https://www.google.com/goto?url=CAESabc\n\
         Site: Reddit · r/rust\n\
         Snippet: Which async runtime?\n\n\
         [3] Title: (untitled)\n\
         URL: https://example.com/d"
    );
}

#[tokio::test]
async fn does_not_send_num_and_trims_to_max_results() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("GET", "/api/v1/search")
        .match_query(Matcher::AllOf(vec![
            Matcher::UrlEncoded("engine".into(), "google".into()),
            Matcher::UrlEncoded("q".into(), "rust".into()),
            Matcher::UrlEncoded("gl".into(), "us".into()),
            Matcher::UrlEncoded("hl".into(), "en".into()),
            Matcher::UrlEncoded("location".into(), "Austin, Texas".into()),
        ]))
        .with_header("content-type", "application/json")
        .with_body(results_body())
        .create_async()
        .await;

    let results = tool(&server)
        .with_gl("us")
        .with_hl("en")
        .with_location("Austin, Texas")
        .with_max_results(1)
        .unwrap()
        .search("rust")
        .await
        .unwrap();
    mock.assert_async().await;
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].domain.as_deref(), Some("docs.rs"));

    // Only these parameters go out: no `num`, the cut happens on our side.
    let exact = server
        .mock("GET", "/api/v1/search")
        .match_query(Matcher::Regex("^engine=google&q=rust$".into()))
        .with_header("content-type", "application/json")
        .with_body(results_body())
        .create_async()
        .await;
    assert_eq!(tool(&server).search("rust").await.unwrap().len(), 3);
    exact.assert_async().await;
}

#[tokio::test]
async fn no_results_error_is_an_empty_list() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("GET", "/api/v1/search")
        .match_query(Matcher::Any)
        .with_header("content-type", "application/json")
        .with_body(
            json!({
                "search_metadata": {"status": "Success"},
                "error": "Google didn't return any results."
            })
            .to_string(),
        )
        .create_async()
        .await;

    let tool = tool(&server);
    let input = tool.parse_input(r#"{"input": "qwzxv"}"#).await;
    let out = tool.run(input).await.unwrap();
    mock.assert_async().await;
    assert_eq!(out, "No results found for query: qwzxv");
}

#[tokio::test]
async fn success_without_organic_results_is_an_empty_list() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("GET", "/api/v1/search")
        .match_query(Matcher::Any)
        .with_header("content-type", "application/json")
        .with_body(json!({"search_metadata": {"status": "Success"}}).to_string())
        .create_async()
        .await;

    let results = tool(&server).search("rust").await.unwrap();
    assert!(results.is_empty());
}

#[tokio::test]
async fn other_error_on_200_is_a_failure() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("GET", "/api/v1/search")
        .match_query(Matcher::Any)
        .with_header("content-type", "application/json")
        .with_body(json!({"error": "Unsupported `gl` parameter."}).to_string())
        .create_async()
        .await;

    let err = tool(&server).search("rust").await.unwrap_err().to_string();
    assert!(err.contains("Unsupported `gl` parameter."), "{err}");
}

#[tokio::test]
async fn http_error_includes_status_and_body() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("GET", "/api/v1/search")
        .match_query(Matcher::Any)
        .with_status(401)
        .with_body(r#"{"error":"Invalid API key."}"#)
        .create_async()
        .await;

    let err = tool(&server).search("rust").await.unwrap_err().to_string();
    assert!(err.contains("401"), "{err}");
    assert!(err.contains("Invalid API key."), "{err}");
}

#[tokio::test]
async fn rejects_bad_input() {
    assert!(SearchApiSearch::new().with_max_results(0).is_err());
    assert!(SearchApiSearch::new().with_max_results(11).is_err());
    assert!(SearchApiSearch::new().search("  ").await.is_err());
    assert!(SearchApiSearch::new().run(json!(42)).await.is_err());
    let err = SearchApiSearch::new()
        .with_api_key("")
        .search("rust")
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("SEARCHAPI_API_KEY"), "{err}");
}

/// Hits the real API (needs SEARCHAPI_API_KEY): `cargo test searchapi -- --ignored`.
#[tokio::test]
#[ignore]
async fn live_search() {
    let results = SearchApiSearch::new()
        .with_max_results(3)
        .unwrap()
        .search("tokio rust async runtime")
        .await
        .unwrap();
    assert!(!results.is_empty() && results.len() <= 3);
    assert!(results.iter().all(|r| r.link.starts_with("http")));
}
