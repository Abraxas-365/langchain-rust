use super::*;
use serde_json::json;

fn body(results: Value) -> Vec<u8> {
    serde_json::to_vec(&json!({"results": results})).unwrap()
}

fn result() -> Value {
    json!({
        "title": "Rust documentation", "url": "https://www.rust-lang.org/learn",
        "description": "Search snippet", "highlights": {"code": "SUCCESS", "highlights": ["Relevant passage.", "", " More detail. "]}
    })
}

#[test]
fn decodes_and_formats_cited_highlights() {
    let results = decode_results(&body(json!([result()])), 5).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].highlights, ["Relevant passage.", "More detail."]);
    assert_eq!(format_results(&results), "[1] Title: Rust documentation\nURL: https://www.rust-lang.org/learn\nHighlights:\n- Relevant passage.\n- More detail.");
}

#[test]
fn labels_descriptions_when_highlights_are_unavailable() {
    for highlights in [
        Value::Null,
        json!({"code": "FAILED"}),
        json!({"code": "FUTURE"}),
        json!({"code": "SUCCESS", "highlights": ["", " "]}),
    ] {
        let mut row = result();
        row["highlights"] = highlights;
        let results = decode_results(&body(json!([row])), 5).unwrap();
        assert!(results[0].highlights.is_empty());
        assert!(format_results(&results).ends_with("Description: Search snippet"));
    }
    let mut row = result();
    row.as_object_mut().unwrap().remove("highlights");
    row["title"] = json!("");
    row["description"] = Value::Null;
    let results = decode_results(&body(json!([row])), 5).unwrap();
    assert_eq!(
        format_results(&results),
        "[1] Title: (untitled)\nURL: https://www.rust-lang.org/learn"
    );
}

#[test]
fn bounds_results_and_accepts_empty_complete_responses() {
    assert!(decode_results(&body(json!([])), 5).unwrap().is_empty());
    let results = decode_results(&body(json!([result(), result(), result()])), 1).unwrap();
    assert_eq!(results.len(), 1);
    let complete = serde_json::to_vec(&json!({"results": [], "partial": false})).unwrap();
    assert!(decode_results(&complete, 5).unwrap().is_empty());
}

#[test]
fn rejects_malformed_and_partial_responses() {
    for value in [
        Value::Null,
        json!([]),
        json!({}),
        json!({"results": null}),
        json!({"results": {}}),
        json!({"results": [], "partial": true}),
        json!({"results": [], "partial": null}),
        json!({"results": [], "partial": "false"}),
        json!({"results": [null]}),
        json!({"results": [{"url": "https://example.com"}]}),
        json!({"results": [{"url": "https://example.com", "title": 1}]}),
    ] {
        assert!(
            decode_results(&serde_json::to_vec(&value).unwrap(), 5).is_err(),
            "{value}"
        );
    }
    for raw in [
        b"not json".as_slice(),
        b"{\"results\": []} trailing".as_slice(),
    ] {
        assert!(decode_results(raw, 5).is_err());
    }
    let mut oversized = body(json!([]));
    oversized.resize(2 * 1024 * 1024 + 1, b' ');
    assert!(decode_results(&oversized, 5).is_err());
}

#[test]
fn rejects_malformed_highlights_and_invalid_citations() {
    for highlights in [
        json!([]),
        json!({}),
        json!({"code": 1}),
        json!({"code": "SUCCESS"}),
        json!({"code": "SUCCESS", "highlights": null}),
        json!({"code": "SUCCESS", "highlights": [1]}),
        json!({"code": "FAILED", "highlights": "wrong"}),
    ] {
        let mut row = result();
        row["highlights"] = highlights;
        assert!(decode_results(&body(json!([row])), 5).is_err());
    }
    for url in [
        "",
        "example.com",
        "ftp://example.com",
        "https:///",
        "https://user:pass@example.com",
        "https://example.com/a b",
        "https://example.com/\\x",
        "https://example.com/\n",
        "https://example.com:0/",
        "https://example.com:65536/",
        "https://exa%20mple.com/",
    ] {
        let mut row = result();
        row["url"] = json!(url);
        assert!(decode_results(&body(json!([row])), 5).is_err(), "{url:?}");
    }
    let mut row = result();
    row["url"] = json!("https://example.com:8443/path");
    assert_eq!(
        decode_results(&body(json!([row])), 5).unwrap()[0].url,
        "https://example.com:8443/path"
    );
}

#[tokio::test]
async fn invalid_inputs_fail_before_network() {
    let search = ContextSearch::new().with_api_key("synthetic-key");
    for input in [
        json!(""),
        json!("  "),
        json!("x".repeat(501)),
        json!(42),
        json!({}),
        json!({"query": 1}),
        json!({"query": null, "input": "valid"}),
    ] {
        let err = search.run(input).await.unwrap_err();
        assert!(err.to_string().contains("query") || err.to_string().contains("string"));
        assert!(err.source().is_none());
    }
    for key in ["", " ", "bad\nkey", "bad\rkey", "bad\0key", "é"] {
        let err = ContextSearch::new()
            .with_api_key(key)
            .run(json!("valid query"))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("CONTEXT_DEV_API_KEY"));
        assert!(err.source().is_none());
    }
}

#[test]
fn validates_options_and_exposes_query_only_schema() {
    assert!(ContextSearch::new().with_num_results(0).is_err());
    assert!(ContextSearch::new().with_num_results(101).is_err());
    assert!(ContextSearch::new().with_num_results(1).is_ok());
    assert!(ContextSearch::new().with_num_results(100).is_ok());
    let tool = ContextSearch::new().with_api_key("synthetic-key");
    assert_eq!(tool.name(), "context-search");
    assert_eq!(tool.parameters()["required"], json!(["query"]));
    assert_eq!(
        tool.parameters()["properties"].as_object().unwrap().len(),
        1
    );
    assert!(!tool.parameters().to_string().contains("synthetic-key"));
    assert!(tool.description().contains("Highlights"));
}
