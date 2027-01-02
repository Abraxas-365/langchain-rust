//! Offline tests for the Responses client, on the JSON wire format.
use super::*;
use crate::language_models::ThinkingEffort;
use crate::observability::testing::capture;

fn request_json(llm: &OpenAIResponses<OpenAIConfig>, messages: &[Message]) -> Value {
    serde_json::to_value(llm.request(messages, false).unwrap()).unwrap()
}

fn request_for(model: &str, options: CallOptions) -> Value {
    let llm = OpenAIResponses::default()
        .with_model(model)
        .with_options(options);
    request_json(&llm, &[Message::new_human_message("x")])
}

fn llm_for(server: &mockito::ServerGuard) -> OpenAIResponses<OpenAIConfig> {
    OpenAIResponses::new(
        OpenAIConfig::new()
            .with_api_base(server.url())
            .with_api_key("test-key"),
    )
}

fn functions() -> Vec<FunctionDefinition> {
    vec![FunctionDefinition::new(
        "calc",
        "does math",
        json!({"type": "object", "properties": {"x": {"type": "string"}}}),
    )]
}

fn message(text: &str) -> Value {
    json!({
        "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}]
    })
}

fn reasoning() -> Value {
    json!({
        "type": "reasoning", "id": "rs_1", "encrypted_content": "ENC",
        "summary": [
            {"type": "summary_text", "text": "first"},
            {"type": "summary_text", "text": "second"}
        ]
    })
}

fn call() -> Value {
    json!({
        "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "calc",
        "arguments": "{\"x\":\"1\"}", "status": "completed"
    })
}

fn response(status: &str, output: Value, extra: Value) -> Value {
    let mut body = json!({
        "id": "resp_1", "object": "response", "created_at": 1, "status": status,
        "model": "gpt-6-luna", "output": output,
        "usage": {
            "input_tokens": 50, "output_tokens": 7, "total_tokens": 57,
            "input_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 4},
            "output_tokens_details": {"reasoning_tokens": 2}
        }
    });
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

async fn serve(server: &mut mockito::ServerGuard, body: String) -> mockito::Mock {
    server
        .mock("POST", "/responses")
        .match_header("authorization", "Bearer test-key")
        .with_header("content-type", "application/json")
        .with_body(body)
        .create_async()
        .await
}

async fn serve_events(server: &mut mockito::ServerGuard, events: &[Value]) -> mockito::Mock {
    let body: String = events
        .iter()
        .enumerate()
        .map(|(i, event)| {
            let mut event = event.clone();
            event["sequence_number"] = json!(i);
            let kind = event["type"].as_str().unwrap().to_string();
            format!("event: {kind}\ndata: {event}\n\n")
        })
        .collect();
    server
        .mock("POST", "/responses")
        .match_body(mockito::Matcher::PartialJson(json!({"stream": true})))
        .with_header("content-type", "text/event-stream")
        .with_body(body)
        .create_async()
        .await
}

fn text_delta(delta: &str) -> Value {
    json!({
        "type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0,
        "content_index": 0, "delta": delta
    })
}

fn summary_part(index: u32) -> Value {
    json!({
        "type": "response.reasoning_summary_part.added", "item_id": "rs_1", "output_index": 0,
        "summary_index": index, "part": {"type": "summary_text", "text": ""}
    })
}

fn summary_delta(index: u32, delta: &str) -> Value {
    json!({
        "type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "output_index": 0,
        "summary_index": index, "delta": delta
    })
}

async fn collect(llm: &OpenAIResponses<OpenAIConfig>) -> Vec<Result<LLMEvent, LLMError>> {
    let messages = [Message::new_human_message("x")];
    llm.generate_stream(&messages).collect().await
}

async fn legacy_stream(llm: &OpenAIResponses<OpenAIConfig>) -> Vec<Result<StreamData, LLMError>> {
    let messages = [Message::new_human_message("x")];
    llm.stream(&messages).await.unwrap().collect().await
}

#[test]
fn plain_request_is_stateless_and_leaves_reasoning_to_the_model() {
    let req = request_json(
        &OpenAIResponses::default(),
        &[Message::new_human_message("hi")],
    );
    assert_eq!(req["model"], "gpt-6-luna");
    assert_eq!(req["store"], false);
    assert_eq!(req["include"], json!(["reasoning.encrypted_content"]));
    assert_eq!(
        req["input"],
        json!([{"type": "message", "role": "user", "content": "hi"}])
    );
    for key in ["reasoning", "tools", "tool_choice", "stream", "temperature"] {
        assert!(req.get(key).is_none_or(Value::is_null), "{key}");
    }
}

#[test]
fn conversation_maps_to_input_items() {
    let calls = [ToolCall::new("call_1", "calc", r#"{"x":"1"}"#)];
    let messages = [
        Message::new_system_message("be nice"),
        Message::new_human_message("look").with_images(vec!["http://a/img.png"]),
        Message::new_ai_message_with_tool_calls("", &calls).with_thinking(vec![
            ThinkingBlock::Encrypted {
                id: "rs_1".into(),
                summary: "hmm".into(),
                data: "ENC".into(),
            },
            ThinkingBlock::text("from another provider"),
        ]),
        Message::new_tool_message("2", "call_1"),
        Message::new_ai_message("done"),
    ];
    let req = request_json(&OpenAIResponses::default(), &messages);
    assert_eq!(
        req["input"],
        json!([
            {"type": "message", "role": "system", "content": "be nice"},
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "look"},
                {"type": "input_image", "image_url": "http://a/img.png", "detail": "auto"}
            ]},
            {
                "type": "reasoning", "id": "rs_1", "encrypted_content": "ENC",
                "summary": [{"type": "summary_text", "text": "hmm"}]
            },
            {
                "type": "function_call", "call_id": "call_1", "name": "calc",
                "arguments": "{\"x\":\"1\"}"
            },
            {"type": "function_call_output", "call_id": "call_1", "output": "2"},
            {"type": "message", "role": "assistant", "content": "done"}
        ])
    );
}

#[test]
fn options_map_to_the_request() {
    let options = CallOptions::new()
        .with_max_tokens(5)
        .with_stop_words(vec!["STOP".into()])
        .with_seed(1)
        .with_functions(functions())
        .with_function_call_behavior(FunctionCallBehavior::Named("calc".into()))
        .with_response_format(ResponseFormat::JsonSchema {
            description: None,
            name: "out".into(),
            schema: Some(json!({"type": "object"})),
            strict: Some(true),
        })
        .with_thinking(
            ThinkingConfig::enabled()
                .with_effort(ThinkingEffort::High)
                .with_display(ThinkingDisplay::Summarized),
        );
    let req = request_for("gpt-6.3-astra", options);
    assert_eq!(req["max_output_tokens"], 16);
    assert_eq!(
        req["reasoning"],
        json!({"effort": "high", "summary": "auto"})
    );
    assert_eq!(req["tools"][0]["type"], "function");
    assert_eq!(req["tools"][0]["name"], "calc");
    assert_eq!(req["tools"][0]["strict"], false);
    assert_eq!(
        req["tool_choice"],
        json!({"type": "function", "name": "calc"})
    );
    assert_eq!(req["text"]["format"]["type"], "json_schema");
    assert_eq!(req["text"]["format"]["name"], "out");
    assert_eq!(req["text"]["format"]["strict"], true);
    for key in ["stop", "seed"] {
        assert!(req.get(key).is_none(), "{key}");
    }

    for (behavior, expected) in [
        (FunctionCallBehavior::Auto, "auto"),
        (FunctionCallBehavior::None, "none"),
    ] {
        let options = CallOptions::new()
            .with_functions(functions())
            .with_function_call_behavior(behavior.clone());
        assert_eq!(request_for("gpt-6-luna", options)["tool_choice"], expected);
        // Without functions there is nothing to choose.
        let options = CallOptions::new().with_function_call_behavior(behavior);
        assert!(request_for("gpt-6-luna", options)
            .get("tool_choice")
            .is_none());
    }
}

#[test]
fn sampling_and_reasoning_depend_on_the_model() {
    let low = Some(ThinkingConfig::enabled().with_effort(ThinkingEffort::Low));
    let off = Some(ThinkingConfig::disabled());
    for (model, thinking, effort, sampling) in [
        ("gpt-6-luna", None, Value::Null, false),
        ("gpt-6-luna", off.clone(), json!("none"), true),
        ("gpt-6-luna", low.clone(), json!("low"), false),
        ("gpt-6.3-astra", off.clone(), Value::Null, false),
        ("gpt-5.4-mini", None, Value::Null, true),
        ("gpt-4.1", None, Value::Null, true),
        ("gpt-4.1", off.clone(), Value::Null, true),
    ] {
        let mut options = CallOptions::new()
            .with_temperature(0.5)
            .with_top_p(0.5)
            .with_functions(functions());
        options.thinking = thinking;
        let req = request_for(model, options);
        assert_eq!(req["reasoning"]["effort"], effort, "{model}");
        for key in ["temperature", "top_p"] {
            assert_eq!(req.get(key).is_some(), sampling, "{model} {key}");
        }
    }
}

#[tokio::test]
async fn generate_returns_text_usage_and_reasoning() {
    let mut server = mockito::Server::new_async().await;
    let body = response("completed", json!([reasoning(), message("Hi")]), json!({}));
    let mock = serve(&mut server, body.to_string()).await;

    let result = llm_for(&server)
        .generate(&[Message::new_human_message("x")])
        .await
        .unwrap();
    mock.assert_async().await;
    assert_eq!(result.generation, "Hi");
    assert_eq!(result.thinking_text(), "first\n\nsecond");
    assert_eq!(
        result.thinking,
        [ThinkingBlock::Encrypted {
            id: "rs_1".into(),
            summary: "first\n\nsecond".into(),
            data: "ENC".into()
        }]
    );
    let tokens = result.tokens.unwrap();
    assert_eq!(
        (
            tokens.prompt_tokens,
            tokens.completion_tokens,
            tokens.total_tokens
        ),
        (50, 7, 57)
    );
    assert_eq!(
        (tokens.cache_read_tokens, tokens.cache_creation_tokens),
        (30, 4)
    );
}

#[tokio::test]
async fn generate_returns_tool_calls() {
    let mut server = mockito::Server::new_async().await;
    let body = response("completed", json!([reasoning(), call()]), json!({}));
    let _mock = serve(&mut server, body.to_string()).await;

    let result = llm_for(&server)
        .generate(&[Message::new_human_message("x")])
        .await
        .unwrap();
    let expected = [ToolCall::new("call_1", "calc", r#"{"x":"1"}"#)];
    assert_eq!(result.tool_calls, expected);
    assert_eq!(ToolCall::parse_list(&result.generation).unwrap(), expected);
    assert_eq!(result.thinking.len(), 1);
}

#[tokio::test]
async fn cut_responses_keep_partial_text_but_not_partial_calls() {
    let mut cut_call = call();
    cut_call["status"] = json!("incomplete");
    cut_call["arguments"] = json!("{\"x\":\"");
    let cut = json!({"incomplete_details": {"reason": "max_output_tokens"}});
    for (output, expected) in [
        (json!([message("par")]), Some("par")),
        (json!([reasoning()]), None),
        (json!([message("par"), cut_call]), None),
    ] {
        let body = response("incomplete", output, cut.clone());
        let mut server = mockito::Server::new_async().await;
        let _mock = serve(&mut server, body.to_string()).await;
        let result = llm_for(&server).invoke("x").await;

        let mut server = mockito::Server::new_async().await;
        let event = json!({"type": "response.incomplete", "response": body});
        let _mock = serve_events(&mut server, &[event]).await;
        let legacy = legacy_stream(&llm_for(&server)).await.pop().unwrap();

        match expected {
            Some(text) => {
                assert_eq!(result.unwrap(), text);
                assert_eq!(legacy.unwrap().tokens.unwrap().total_tokens, 57);
            }
            None => {
                for err in [result.unwrap_err(), legacy.unwrap_err()] {
                    assert!(err.to_string().contains("max_output_tokens"), "{err}");
                }
            }
        }
    }
}

#[tokio::test]
async fn output_items_of_unknown_types_are_skipped() {
    let output = json!([{"type": "brand_new_item", "id": "x"}, message("Hi")]);
    let body = response("completed", output, json!({}));

    let mut server = mockito::Server::new_async().await;
    let _mock = serve(&mut server, body.to_string()).await;
    assert_eq!(llm_for(&server).invoke("x").await.unwrap(), "Hi");

    let mut server = mockito::Server::new_async().await;
    let event = json!({"type": "response.completed", "response": body});
    let _mock = serve_events(&mut server, &[event]).await;
    let events = collect(&llm_for(&server)).await;
    assert!(matches!(&events[..], [Ok(LLMEvent::Done(r))] if r.generation == "Hi"));
}

#[test]
fn a_tool_message_without_its_call_id_is_an_error() {
    let mut message = Message::new_tool_message("2", "call_1");
    message.id = None;
    let result = OpenAIResponses::default().request(&[message], false);
    assert!(result.unwrap_err().to_string().contains("tool message"));
}

#[tokio::test]
async fn failures_are_errors() {
    let failed = json!({"error": {"code": "server_error", "message": "boom"}});
    let body = response("failed", json!([]), failed);

    let mut server = mockito::Server::new_async().await;
    let _mock = serve(&mut server, body.to_string()).await;
    let err = llm_for(&server).invoke("x").await.unwrap_err();
    assert!(err.to_string().contains("boom"), "{err}");

    for event in [
        json!({"type": "response.failed", "response": body}),
        json!({"type": "error", "code": null, "message": "boom", "param": null}),
    ] {
        let mut server = mockito::Server::new_async().await;
        let _mock = serve_events(&mut server, &[text_delta("a"), event]).await;
        let events = collect(&llm_for(&server)).await;
        assert_eq!(events.len(), 2);
        let err = events[1].as_ref().unwrap_err().to_string();
        assert!(err.contains("boom"), "{err}");
    }

    let mut server = mockito::Server::new_async().await;
    let _mock = server
        .mock("POST", "/responses")
        .with_status(401)
        .with_body(json!({"error": {"message": "bad key", "type": "x"}}).to_string())
        .create_async()
        .await;
    let err = llm_for(&server).invoke("x").await.unwrap_err();
    assert!(err.to_string().contains("bad key"), "{err}");
}

#[tokio::test]
async fn generate_stream_yields_thinking_text_and_the_final_result() {
    let done = response(
        "completed",
        json!([reasoning(), message("Hi there")]),
        json!({}),
    );
    let mut server = mockito::Server::new_async().await;
    let _mock = serve_events(
        &mut server,
        &[
            summary_part(0),
            summary_delta(0, "first"),
            summary_part(1),
            summary_delta(1, "second"),
            json!({"type": "response.brand_new_event", "data": 1}),
            text_delta("Hi "),
            text_delta("there"),
            json!({"type": "response.completed", "response": done}),
        ],
    )
    .await;

    let (mut thinking, mut text, mut result) = (String::new(), String::new(), None);
    for event in collect(&llm_for(&server)).await {
        match event.unwrap() {
            LLMEvent::Thinking(t) => thinking.push_str(&t),
            LLMEvent::Text(t) => text.push_str(&t),
            LLMEvent::Done(r) => result = Some(r),
        }
    }
    let result = result.unwrap();
    assert_eq!(text, "Hi there");
    assert_eq!(result.generation, text);
    assert_eq!(result.thinking_text(), thinking);
    assert_eq!(result.tokens.unwrap().total_tokens, 57);
}

#[tokio::test]
async fn a_stream_that_stops_early_is_an_error() {
    let mut server = mockito::Server::new_async().await;
    let _mock = serve_events(&mut server, &[text_delta("Hi")]).await;
    let events = collect(&llm_for(&server)).await;
    assert!(matches!(&events[0], Ok(LLMEvent::Text(t)) if t == "Hi"));
    assert!(events[1].is_err());

    let chunks = legacy_stream(&llm_for(&server)).await;
    assert_eq!(chunks[0].as_ref().unwrap().content, "Hi");
    assert!(chunks[1].is_err());
}

#[tokio::test]
async fn streaming_func_gets_text_and_generate_keeps_tool_calls() {
    let done = response("completed", json!([message("a b"), call()]), json!({}));
    let mut server = mockito::Server::new_async().await;
    let _mock = serve_events(
        &mut server,
        &[
            text_delta("a "),
            text_delta("b"),
            json!({"type": "response.completed", "response": done}),
        ],
    )
    .await;

    let seen = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let sink = seen.clone();
    let options = CallOptions::new().with_streaming_func(move |text| {
        sink.lock().unwrap().push_str(&text);
        async { Ok(()) }
    });
    let result = llm_for(&server)
        .with_options(options)
        .generate(&[Message::new_human_message("x")])
        .await
        .unwrap();
    assert_eq!(*seen.lock().unwrap(), "a b");
    assert_eq!(result.tool_calls.len(), 1);
}

#[tokio::test]
async fn legacy_stream_yields_text_then_usage() {
    let done = response("completed", json!([message("a b")]), json!({}));
    let mut server = mockito::Server::new_async().await;
    let _mock = serve_events(
        &mut server,
        &[
            text_delta("a "),
            text_delta("b"),
            json!({"type": "response.completed", "response": done}),
        ],
    )
    .await;

    let chunks: Vec<StreamData> = legacy_stream(&llm_for(&server))
        .await
        .into_iter()
        .map(Result::unwrap)
        .collect();
    let text: String = chunks.iter().map(|c| c.content.as_str()).collect();
    assert_eq!(text, "a b");
    assert_eq!(chunks[0].value["type"], "response.output_text.delta");
    let usage = chunks.last().unwrap().tokens.as_ref().unwrap();
    assert_eq!(usage.total_tokens, 57);
}

#[tokio::test]
async fn generate_runs_in_an_llm_span() {
    let mut server = mockito::Server::new_async().await;
    let body = response("completed", json!([message("Hi")]), json!({}));
    let _mock = serve(&mut server, body.to_string()).await;
    let (spans, _guard) = capture();
    llm_for(&server).invoke("x").await.unwrap();
    let span = &spans.named("llm.generate")[0];
    assert_eq!(span.field("provider"), Some("openai"));
    assert_eq!(span.field("model"), Some("gpt-6-luna"));
    assert_eq!(span.field("total_tokens"), Some("57"));
}
