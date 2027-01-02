use std::pin::Pin;

use async_openai::{
    config::{Config, OpenAIConfig},
    error::OpenAIError,
    types::responses::{
        CreateResponse, EasyInputContent, EasyInputMessage, FunctionCallOutput,
        FunctionCallOutputItemParam, FunctionTool, FunctionToolCall, IncludeEnum, InputContent,
        InputImageContent, InputItem, InputParam, InputTextContent, Item, OutputItem,
        OutputMessageContent, OutputStatus, Reasoning, ReasoningEffort, ReasoningItem,
        ReasoningSummary, Response, ResponseFormatJsonSchema, ResponseStreamEvent,
        ResponseTextParam, ResponseUsage, Role, Status, SummaryPart, SummaryTextContent,
        TextResponseFormatConfiguration, Tool, ToolChoiceFunction, ToolChoiceOptions,
        ToolChoiceParam,
    },
    Client,
};
use async_trait::async_trait;
use futures::{Stream, StreamExt};
use serde::de::DeserializeOwned;
use serde_json::{json, Value};

use super::{
    models::{effort_param, model_capabilities},
    openai_image_url, OpenAIModel, PROVIDER,
};
use crate::{
    language_models::{
        box_llm_events, llm::LLM, options::CallOptions, GenerateResult, LLMError, LLMEvent,
        LLMEventStream, ThinkingBlock, ThinkingConfig, ThinkingDisplay, TokenUsage,
    },
    observability::{traced_event_stream, traced_generate},
    schemas::{
        messages::{Message, MessageType},
        FunctionCallBehavior, FunctionDefinition, ResponseFormat, StreamData, ToolCall,
    },
};

/// Smallest `max_output_tokens` the API accepts.
const MIN_OUTPUT_TOKENS: u32 = 16;

/// OpenAI models through the [Responses API](https://developers.openai.com/api/docs/guides/migrate-to-responses).
///
/// Models can reason and call functions in the same request. For servers that only have Chat
/// Completions, use [`OpenAI`](super::OpenAI). [`AzureConfig`](super::AzureConfig) doesn't work
/// here: it builds per-deployment URLs, which don't serve this API.
///
/// ```rust,no_run
/// use langchain_rust::{
///     language_models::{llm::LLM, options::CallOptions, ThinkingConfig, ThinkingEffort},
///     llm::openai::OpenAIResponses,
/// };
///
/// # async fn run() -> Result<(), Box<dyn std::error::Error>> {
/// let llm = OpenAIResponses::default()
///     .with_model("gpt-6.3-astra")
///     .with_options(CallOptions::new().with_thinking(
///         ThinkingConfig::enabled().with_effort(ThinkingEffort::Low),
///     ));
/// println!("{}", llm.invoke("What is 17 * 23?").await?);
/// # Ok(())
/// # }
/// ```
///
/// - The model reasons by its own default unless [`CallOptions::with_thinking`] says
///   otherwise. [`ThinkingConfig::disabled`] has no effect on models that always reason.
///   [`ThinkingDisplay::Summarized`] asks for a summary of the reasoning.
/// - Responses are not stored at OpenAI. The reasoning comes back encrypted in
///   [`GenerateResult::thinking`]; messages that carry it let the model go on from it, which
///   the agents do between tool calls.
/// - `max_tokens` covers reasoning and answer together, and is at least 16. A response that
///   spends it all before answering, or in the middle of a function call, is an error.
/// - The API has no stop words, `seed`, `n` or penalties, so those options are not sent.
///   `temperature` and `top_p` are left out while the model reasons.
/// - A `streaming_func` gets the text as it arrives.
#[derive(Clone)]
pub struct OpenAIResponses<C: Config> {
    config: C,
    options: CallOptions,
    model: String,
}

impl<C: Config> OpenAIResponses<C> {
    pub fn new(config: C) -> Self {
        Self {
            config,
            options: CallOptions::default(),
            model: OpenAIModel::Gpt6Luna.to_string(),
        }
    }

    pub fn with_model<S: Into<String>>(mut self, model: S) -> Self {
        self.model = model.into();
        self
    }

    pub fn with_config(mut self, config: C) -> Self {
        self.config = config;
        self
    }

    pub fn with_options(mut self, options: CallOptions) -> Self {
        self.options = options;
        self
    }

    pub(super) fn request(
        &self,
        messages: &[Message],
        stream: bool,
    ) -> Result<CreateResponse, LLMError> {
        let options = &self.options;
        let caps = model_capabilities(&self.model);
        let reasoning = reasoning_param(options.thinking.as_ref(), caps.reasoning_can_be_off);
        let effort = reasoning.as_ref().and_then(|r| r.effort.as_ref());
        let sampling = caps.allows_sampling(effort);
        let functions = options.functions.as_ref().filter(|f| !f.is_empty());
        Ok(CreateResponse {
            model: Some(self.model.clone()),
            input: InputParam::Items(input_items(messages)?),
            store: Some(false),
            include: Some(vec![IncludeEnum::ReasoningEncryptedContent]),
            stream: stream.then_some(true),
            max_output_tokens: options.max_tokens.map(|max| max.max(MIN_OUTPUT_TOKENS)),
            temperature: options.temperature.filter(|_| sampling),
            top_p: options.top_p.filter(|_| sampling),
            reasoning,
            tools: functions.map(|f| f.iter().map(function_tool).collect()),
            tool_choice: functions
                .and(options.function_call_behavior.as_ref())
                .map(tool_choice),
            text: options.response_format.as_ref().map(text_param),
            ..Default::default()
        })
    }
}

impl Default for OpenAIResponses<OpenAIConfig> {
    fn default() -> Self {
        Self::new(OpenAIConfig::default())
    }
}

impl<C: Config + Clone + Send + Sync + 'static> OpenAIResponses<C> {
    async fn generate_untraced(&self, messages: &[Message]) -> Result<GenerateResult, LLMError> {
        let Some(func) = &self.options.streaming_func else {
            let request = self.request(messages, false)?;
            let client = Client::with_config(self.config.clone());
            let response = match client.responses().create(request).await {
                Err(OpenAIError::JSONDeserialize(error, body)) => {
                    without_unknown_items(error, body, "/output")?
                }
                response => response?,
            };
            return result_from_response(response);
        };
        let mut events = self.events(messages);
        while let Some(event) = events.next().await {
            match event? {
                LLMEvent::Text(text) => {
                    let mut func = func.lock().await;
                    let _ = func(text).await;
                }
                LLMEvent::Thinking(_) => {}
                LLMEvent::Done(result) => return Ok(result),
            }
        }
        Err(unfinished_stream())
    }

    fn events<'a>(&'a self, messages: &'a [Message]) -> LLMEventStream<'a> {
        box_llm_events(async_stream::try_stream! {
            let request = self.request(messages, true)?;
            let client = Client::with_config(self.config.clone());
            let mut stream = client.responses().create_stream(request).await?;
            let mut thought = false;
            while let Some(event) = stream.next().await {
                let Some(event) = known_event(event)? else { continue };
                match event {
                    ResponseStreamEvent::ResponseOutputTextDelta(e) => {
                        yield LLMEvent::Text(e.delta);
                    }
                    ResponseStreamEvent::ResponseRefusalDelta(e) => {
                        yield LLMEvent::Text(e.delta);
                    }
                    ResponseStreamEvent::ResponseReasoningSummaryPartAdded(_) if thought => {
                        yield LLMEvent::Thinking("\n\n".into());
                    }
                    ResponseStreamEvent::ResponseReasoningSummaryTextDelta(e) => {
                        thought = true;
                        yield LLMEvent::Thinking(e.delta);
                    }
                    event => {
                        if let Some(response) = final_response(event)? {
                            yield LLMEvent::Done(result_from_response(response)?);
                            return;
                        }
                    }
                }
            }
            Err(unfinished_stream())?;
        })
    }
}

#[async_trait]
impl<C: Config + Clone + Send + Sync + 'static> LLM for OpenAIResponses<C> {
    async fn generate(&self, messages: &[Message]) -> Result<GenerateResult, LLMError> {
        traced_generate(PROVIDER, &self.model, self.generate_untraced(messages)).await
    }

    async fn invoke(&self, prompt: &str) -> Result<String, LLMError> {
        self.generate(&[Message::new_human_message(prompt)])
            .await
            .map(|res| res.generation)
    }

    /// Text chunks as they arrive, then an empty one with the token usage. `value` is the
    /// API event.
    async fn stream(
        &self,
        messages: &[Message],
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamData, LLMError>> + Send>>, LLMError> {
        let request = self.request(messages, true)?;
        let client = Client::with_config(self.config.clone());
        let mut stream = client.responses().create_stream(request).await?;
        Ok(Box::pin(async_stream::try_stream! {
            while let Some(event) = stream.next().await {
                let Some(event) = known_event(event)? else { continue };
                let value = serde_json::to_value(&event)?;
                match event {
                    ResponseStreamEvent::ResponseOutputTextDelta(e) => {
                        yield StreamData::new(value, None, e.delta);
                    }
                    ResponseStreamEvent::ResponseRefusalDelta(e) => {
                        yield StreamData::new(value, None, e.delta);
                    }
                    event => {
                        if let Some(response) = final_response(event)? {
                            let result = result_from_response(response)?;
                            yield StreamData::new(value, result.tokens, "");
                            return;
                        }
                    }
                }
            }
            Err(unfinished_stream())?;
        }))
    }

    fn generate_stream<'a>(&'a self, messages: &'a [Message]) -> LLMEventStream<'a> {
        traced_event_stream(PROVIDER, &self.model, self.events(messages))
    }

    fn add_options(&mut self, options: CallOptions) {
        self.options.merge_options(options)
    }
}

fn unfinished_stream() -> LLMError {
    LLMError::OtherError("OpenAI response stream ended before the response was complete".into())
}

/// Drops events of types async-openai doesn't know, so that a new one doesn't end the stream.
fn known_event(
    event: Result<ResponseStreamEvent, OpenAIError>,
) -> Result<Option<ResponseStreamEvent>, LLMError> {
    let (error, body) = match event {
        Err(OpenAIError::JSONDeserialize(error, body)) => (error, body),
        event => return Ok(Some(event?)),
    };
    let value: Value = serde_json::from_str(&body).unwrap_or_default();
    match value["type"].as_str() {
        Some("response.completed" | "response.incomplete" | "response.failed") => {
            without_unknown_items(error, body, "/response/output").map(Some)
        }
        None | Some("response.output_text.delta" | "response.refusal.delta" | "error") => {
            Err(OpenAIError::JSONDeserialize(error, body).into())
        }
        Some(_) => Ok(None),
    }
}

/// Reads a `body` that failed with `error` again, leaving out the output items that this
/// client doesn't use: async-openai rejects the whole response for one of an unknown type.
fn without_unknown_items<T: DeserializeOwned>(
    error: serde_json::Error,
    body: String,
    output: &str,
) -> Result<T, LLMError> {
    let mut value: Value = serde_json::from_str(&body).unwrap_or_default();
    if let Some(items) = value.pointer_mut(output).and_then(Value::as_array_mut) {
        items.retain(|item| {
            matches!(
                item["type"].as_str(),
                Some("message" | "reasoning" | "function_call")
            )
        });
    }
    serde_json::from_value(value).map_err(|_| OpenAIError::JSONDeserialize(error, body).into())
}

/// The response of an event that ends the stream, `None` for the others.
fn final_response(event: ResponseStreamEvent) -> Result<Option<Response>, LLMError> {
    match event {
        ResponseStreamEvent::ResponseCompleted(e) => Ok(Some(e.response)),
        ResponseStreamEvent::ResponseIncomplete(e) => Ok(Some(e.response)),
        ResponseStreamEvent::ResponseFailed(e) => Err(failure(&e.response)),
        ResponseStreamEvent::ResponseError(e) => Err(LLMError::OtherError(format!(
            "OpenAI response failed: {}",
            e.message
        ))),
        _ => Ok(None),
    }
}

fn failure(response: &Response) -> LLMError {
    let reason = response
        .error
        .as_ref()
        .map_or("no reason given", |e| e.message.as_str());
    LLMError::OtherError(format!("OpenAI response failed: {reason}"))
}

fn token_usage(usage: &ResponseUsage) -> TokenUsage {
    let details = &usage.input_tokens_details;
    let written = details.cache_write_tokens.unwrap_or_default();
    TokenUsage {
        total_tokens: usage.total_tokens,
        ..TokenUsage::new(usage.input_tokens, usage.output_tokens)
    }
    .with_cache_tokens(
        details.cached_tokens,
        u32::try_from(written).unwrap_or_default(),
    )
}

fn result_from_response(response: Response) -> Result<GenerateResult, LLMError> {
    if matches!(response.status, Status::Failed | Status::Cancelled) {
        return Err(failure(&response));
    }
    let mut text = String::new();
    let mut calls = Vec::new();
    let mut thinking = Vec::new();
    let mut cut_call = false;
    for item in response.output {
        match item {
            OutputItem::Message(message) => {
                for content in message.content {
                    text.push_str(match &content {
                        OutputMessageContent::OutputText(t) => &t.text,
                        OutputMessageContent::Refusal(r) => &r.refusal,
                    });
                }
            }
            OutputItem::FunctionCall(call) => {
                cut_call |= matches!(call.status, Some(OutputStatus::Incomplete));
                calls.push(ToolCall::new(call.call_id, call.name, call.arguments));
            }
            OutputItem::Reasoning(item) => thinking.extend(thinking_block(item)),
            _ => {}
        }
    }
    let unanswered = text.is_empty() && calls.is_empty();
    if matches!(response.status, Status::Incomplete) && (cut_call || unanswered) {
        let reason = response
            .incomplete_details
            .map_or("no reason given".into(), |details| details.reason);
        return Err(LLMError::OtherError(format!(
            "OpenAI response ended before its answer was complete: {reason}"
        )));
    }
    Ok(GenerateResult {
        tokens: response.usage.as_ref().map(token_usage),
        generation: text,
        ..Default::default()
    }
    .with_thinking(thinking)
    .with_tool_calls(calls))
}

fn thinking_block(item: ReasoningItem) -> Option<ThinkingBlock> {
    let summary = item
        .summary
        .iter()
        .map(|SummaryPart::SummaryText(part)| part.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    match (item.id, item.encrypted_content) {
        (Some(id), Some(data)) => Some(ThinkingBlock::Encrypted { id, summary, data }),
        _ => (!summary.is_empty()).then(|| ThinkingBlock::text(summary)),
    }
}

/// `reasoning` for a request, or `None` to leave it out. Models without reasoning reject it.
fn reasoning_param(config: Option<&ThinkingConfig>, can_be_off: bool) -> Option<Reasoning> {
    let config = config?;
    if !config.enabled {
        return can_be_off.then(|| Reasoning {
            effort: Some(ReasoningEffort::None),
            ..Default::default()
        });
    }
    let effort = config.effort.map(effort_param);
    let summary =
        (config.display == Some(ThinkingDisplay::Summarized)).then_some(ReasoningSummary::Auto);
    (effort.is_some() || summary.is_some()).then(|| Reasoning {
        effort,
        summary,
        ..Default::default()
    })
}

/// `strict` is set because the API turns it on when it is missing, which rejects schemas with
/// optional parameters.
fn function_tool(function: &FunctionDefinition) -> Tool {
    Tool::Function(FunctionTool {
        name: function.name.clone(),
        description: Some(function.description.clone()),
        parameters: Some(function.parameters.clone()),
        strict: Some(false),
        ..Default::default()
    })
}

fn tool_choice(behavior: &FunctionCallBehavior) -> ToolChoiceParam {
    match behavior {
        FunctionCallBehavior::None => ToolChoiceParam::Option(ToolChoiceOptions::None),
        FunctionCallBehavior::Auto => ToolChoiceParam::Option(ToolChoiceOptions::Auto),
        FunctionCallBehavior::Named(name) => {
            ToolChoiceParam::Function(ToolChoiceFunction { name: name.clone() })
        }
    }
}

fn text_param(format: &ResponseFormat) -> ResponseTextParam {
    let format = match format {
        ResponseFormat::Text => TextResponseFormatConfiguration::Text,
        ResponseFormat::JsonObject => TextResponseFormatConfiguration::JsonObject,
        ResponseFormat::JsonSchema {
            description,
            name,
            schema,
            strict,
        } => TextResponseFormatConfiguration::JsonSchema(ResponseFormatJsonSchema {
            description: description.clone(),
            name: name.clone(),
            schema: schema.clone().unwrap_or_else(|| json!({})),
            strict: *strict,
        }),
    };
    ResponseTextParam {
        format,
        verbosity: None,
    }
}

fn message_item(role: Role, content: EasyInputContent) -> InputItem {
    InputItem::EasyMessage(EasyInputMessage {
        role,
        content,
        ..Default::default()
    })
}

fn input_items(messages: &[Message]) -> Result<Vec<InputItem>, LLMError> {
    let mut items = Vec::with_capacity(messages.len());
    for m in messages {
        let text = || EasyInputContent::Text(m.content.clone());
        match m.message_type {
            MessageType::SystemMessage => items.push(message_item(Role::System, text())),
            MessageType::HumanMessage => items.push(message_item(Role::User, user_content(m)?)),
            MessageType::AIMessage => {
                items.extend(m.thinking.iter().filter_map(reasoning_item));
                if !m.content.is_empty() {
                    items.push(message_item(Role::Assistant, text()));
                }
                if let Some(calls) = &m.tool_calls {
                    let calls: Vec<ToolCall> = serde_json::from_value(calls.clone())?;
                    items.extend(calls.into_iter().map(|call| {
                        InputItem::Item(Item::FunctionCall(FunctionToolCall {
                            call_id: call.id,
                            name: call.name,
                            arguments: call.arguments,
                            ..Default::default()
                        }))
                    }));
                }
            }
            MessageType::ToolMessage => items.push(InputItem::Item(Item::FunctionCallOutput(
                FunctionCallOutputItemParam {
                    call_id: Some(call_id(m)?),
                    output: FunctionCallOutput::Text(m.content.clone()),
                    id: None,
                    status: None,
                    name: None,
                    namespace: None,
                    caller: None,
                },
            ))),
        }
    }
    Ok(items)
}

fn call_id(message: &Message) -> Result<String, LLMError> {
    message.id.clone().ok_or_else(|| {
        LLMError::OtherError("a tool message needs the id of the call it answers".into())
    })
}

fn user_content(message: &Message) -> Result<EasyInputContent, LLMError> {
    let images = message.images.as_deref().unwrap_or_default();
    if images.is_empty() {
        return Ok(EasyInputContent::Text(message.content.clone()));
    }
    let mut parts = Vec::with_capacity(images.len() + 1);
    if !message.content.is_empty() {
        parts.push(InputContent::InputText(InputTextContent {
            text: message.content.clone(),
            ..Default::default()
        }));
    }
    for image in images {
        let image = openai_image_url(image)?;
        parts.push(InputContent::InputImage(InputImageContent {
            detail: image.detail.unwrap_or_default(),
            image_url: Some(image.url),
            ..Default::default()
        }));
    }
    Ok(EasyInputContent::ContentList(parts))
}

/// Reasoning of other providers is left out: the API only takes back its own.
fn reasoning_item(block: &ThinkingBlock) -> Option<InputItem> {
    let ThinkingBlock::Encrypted { id, summary, data } = block else {
        return None;
    };
    let summary = (!summary.is_empty()).then(|| {
        SummaryPart::SummaryText(SummaryTextContent {
            text: summary.clone(),
        })
    });
    Some(InputItem::Item(Item::Reasoning(ReasoningItem {
        id: Some(id.clone()),
        summary: summary.into_iter().collect(),
        content: None,
        encrypted_content: Some(data.clone()),
        status: None,
    })))
}

#[cfg(test)]
#[path = "responses_tests.rs"]
mod tests;
