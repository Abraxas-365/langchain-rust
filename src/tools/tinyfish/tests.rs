use super::*;
use mockito::Matcher;

fn keyed(server: &mockito::Server) -> TinyFishSearch {
    TinyFishSearch::new()
        .with_api_key("test-key")
        .with_base_url(server.url())
}

fn results_body() -> String {
    json!({
        "query": "tokio",
        "results": [
            {
                "position": 1,
                "site_name": "GitHub",
                "title": "Releases · tokio-rs/tokio",
                "url": "https://github.com/tokio-rs/tokio/releases",
                "snippet": "  Tokio is a runtime for writing reliable applications.  ",
                "date": "2026-11-21"
            },
            {"position": 2, "title": "No URL"},
            {"position": 3, "title": "Script", "url": "javascript:alert(1)"},
            "not a row",
            {"position": 4, "title": 7, "url": "https://example.com/b", "snippet": null},
            {"position": 5, "title": "C", "url": "https://example.com/c", "snippet": "About c."}
        ],
        "total_results": 6,
        "page": 0
    })
    .to_string()
}

#[tokio::test]
async fn search_sends_key_header_and_formats_results() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("GET", "/")
        .match_header("x-api-key", "test-key")
        .match_header("x-tf-client-name", "langchain-rust")
        .match_query(Matcher::AllOf(vec![
            Matcher::UrlEncoded("query".into(), "tokio".into()),
            Matcher::UrlEncoded("location".into(), "DE".into()),
        ]))
        .with_header("content-type", "application/json")
        .with_body(results_body())
        .create_async()
        .await;

    let tool = keyed(&server).with_country("de").unwrap();
    let out = tool.run(json!("tokio")).await.unwrap();
    mock.assert_async().await;
    assert_eq!(
        out,
        "[1] Title: Releases · tokio-rs/tokio\n\
         URL: https://github.com/tokio-rs/tokio/releases\n\
         Published: 2026-11-21\n\
         Snippet: Tokio is a runtime for writing reliable applications.\n\n\
         [2] Title: (untitled)\n\
         URL: https://example.com/b\n\n\
         [3] Title: C\n\
         URL: https://example.com/c\n\
         Snippet: About c."
    );
}

#[tokio::test]
async fn typed_results_are_capped_and_long_queries_cut() {
    let mut server = mockito::Server::new_async().await;
    let long = "q".repeat(2500);
    let mock = server
        .mock("GET", "/")
        .match_query(Matcher::UrlEncoded("query".into(), "q".repeat(2000)))
        .with_header("content-type", "application/json")
        .with_body(results_body())
        .expect(2)
        .create_async()
        .await;

    let tool = keyed(&server).with_max_results(2).unwrap();
    let results = tool.search(&long).await.unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].published.as_deref(), Some("2026-11-21"));
    assert_eq!(results[0].site_name.as_deref(), Some("GitHub"));
    assert_eq!(results[1].title, None);
    let input = tool.parse_input(&format!(r#"{{"input": "{long}"}}"#)).await;
    tool.run(input).await.unwrap();
    mock.assert_async().await;
}

#[tokio::test]
async fn empty_results_give_a_plain_message_and_missing_list_is_an_error() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("GET", "/")
        .match_query(Matcher::UrlEncoded("query".into(), "rust".into()))
        .with_header("content-type", "application/json")
        .with_body(json!({"results": []}).to_string())
        .create_async()
        .await;
    server
        .mock("GET", "/")
        .match_query(Matcher::UrlEncoded("query".into(), "odd".into()))
        .with_header("content-type", "application/json")
        .with_body(json!({"detail": "not a search body"}).to_string())
        .create_async()
        .await;

    let out = keyed(&server).run(json!({"query": "rust"})).await.unwrap();
    assert_eq!(out, "No results found for query: rust");
    let err = keyed(&server).search("odd").await.unwrap_err().to_string();
    assert!(err.contains("no results list"), "{err}");
}

#[tokio::test]
async fn http_errors_carry_status_and_redirects_are_not_followed() {
    let mut server = mockito::Server::new_async().await;
    let mut elsewhere = mockito::Server::new_async().await;
    let followed = elsewhere
        .mock("GET", Matcher::Any)
        .expect(0)
        .create_async()
        .await;
    server
        .mock("GET", "/")
        .match_query(Matcher::UrlEncoded("query".into(), "rust".into()))
        .with_status(401)
        .with_body("invalid key")
        .create_async()
        .await;
    server
        .mock("GET", "/")
        .match_query(Matcher::UrlEncoded("query".into(), "moved".into()))
        .with_status(302)
        .with_header("location", &elsewhere.url())
        .create_async()
        .await;

    let err = keyed(&server).search("rust").await.unwrap_err().to_string();
    assert!(err.contains("401") && err.contains("invalid key"), "{err}");
    let err = keyed(&server)
        .search("moved")
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("302"), "{err}");
    followed.assert_async().await;
}

#[tokio::test]
async fn no_key_sends_no_request() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("GET", Matcher::Any)
        .expect(0)
        .create_async()
        .await;

    let err = TinyFishSearch::new()
        .with_api_key("")
        .with_base_url(server.url())
        .search("rust")
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("TINYFISH_API_KEY"), "{err}");
    mock.assert_async().await;
}

#[tokio::test]
async fn rejects_bad_input() {
    assert!(TinyFishSearch::new().with_max_results(0).is_err());
    assert!(TinyFishSearch::new().with_max_results(11).is_err());
    assert!(TinyFishSearch::new().with_max_results(10).is_ok());
    assert!(TinyFishSearch::new().with_country("usa").is_err());
    assert!(TinyFishSearch::new().with_country("u1").is_err());
    assert!(TinyFishSearch::new().search("  ").await.is_err());
    assert!(TinyFishSearch::new().run(json!(42)).await.is_err());
}

#[tokio::test]
async fn key_is_trimmed_and_never_debug_printed() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("GET", "/")
        .match_header("x-api-key", "test-key")
        .match_header("x-tf-client-name", "my-app")
        .match_query(Matcher::Any)
        .with_header("content-type", "application/json")
        .with_body(json!({"results": []}).to_string())
        .create_async()
        .await;

    let tool = TinyFishSearch::new()
        .with_api_key("  test-key\n")
        .with_client_name("my-app")
        .with_base_url(server.url());
    assert!(!format!("{tool:?}").contains("test-key"));
    tool.search("rust").await.unwrap();
    mock.assert_async().await;
}

#[tokio::test]
async fn keys_with_control_or_non_ascii_chars_never_show_in_errors() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("GET", Matcher::Any)
        .expect(0)
        .create_async()
        .await;

    for key in ["bad\u{7}key-secret", "bad\nkey-secret", "ключ-secret"] {
        let tool = TinyFishSearch::new()
            .with_api_key(key)
            .with_base_url(server.url());
        let err = tool.search("rust").await.unwrap_err().to_string();
        assert!(!err.contains("secret"), "{err}");
    }
    mock.assert_async().await;
}

#[tokio::test]
async fn non_ascii_queries_are_cut_on_char_boundaries() {
    let mut server = mockito::Server::new_async().await;
    let mock = server
        .mock("GET", "/")
        .match_query(Matcher::UrlEncoded("query".into(), "é".repeat(2000)))
        .with_header("content-type", "application/json")
        .with_body(json!({"results": []}).to_string())
        .create_async()
        .await;

    keyed(&server).search(&"é".repeat(2500)).await.unwrap();
    mock.assert_async().await;
}

#[tokio::test]
async fn long_errors_are_cut_and_non_json_bodies_are_errors() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("GET", "/")
        .match_query(Matcher::UrlEncoded("query".into(), "long".into()))
        .with_status(500)
        .with_body("x".repeat(1000))
        .create_async()
        .await;
    server
        .mock("GET", "/")
        .match_query(Matcher::UrlEncoded("query".into(), "html".into()))
        .with_body("<html>proxy page</html>")
        .create_async()
        .await;

    let err = keyed(&server).search("long").await.unwrap_err().to_string();
    assert!(
        err.contains(&"x".repeat(300)) && !err.contains(&"x".repeat(301)),
        "{err}"
    );
    let err = keyed(&server).search("html").await.unwrap_err().to_string();
    assert!(err.contains("not JSON"), "{err}");
}

#[tokio::test]
async fn with_timeout_still_refuses_redirects() {
    let mut server = mockito::Server::new_async().await;
    let mut elsewhere = mockito::Server::new_async().await;
    let followed = elsewhere
        .mock("GET", Matcher::Any)
        .expect(0)
        .create_async()
        .await;
    server
        .mock("GET", "/")
        .match_query(Matcher::Any)
        .with_status(307)
        .with_header("location", &elsewhere.url())
        .create_async()
        .await;

    let err = keyed(&server)
        .with_timeout(Duration::from_secs(5))
        .search("rust")
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("307"), "{err}");
    followed.assert_async().await;
}

#[tokio::test]
async fn null_query_falls_back_to_input_and_odd_urls_are_dropped() {
    let mut server = mockito::Server::new_async().await;
    server
        .mock("GET", "/")
        .match_query(Matcher::UrlEncoded("query".into(), "rust".into()))
        .with_header("content-type", "application/json")
        .with_body(
            json!({"results": [
                {"title": "Bare", "url": "https://"},
                {"title": "Padded", "url": "  https://example.com/p  "}
            ]})
            .to_string(),
        )
        .create_async()
        .await;

    let tool = keyed(&server);
    let out = tool
        .run(json!({"query": null, "input": "rust"}))
        .await
        .unwrap();
    assert_eq!(out, "[1] Title: Padded\nURL: https://example.com/p");
}

/// Hits the real API: `TINYFISH_API_KEY=... cargo test tinyfish -- --ignored`.
#[tokio::test]
#[ignore]
async fn live_search() {
    let results = TinyFishSearch::new()
        .with_max_results(3)
        .unwrap()
        .search("tokio rust async runtime")
        .await
        .unwrap();
    assert!(!results.is_empty());
    assert!(results.iter().all(|r| r.url.starts_with("http")));
}
