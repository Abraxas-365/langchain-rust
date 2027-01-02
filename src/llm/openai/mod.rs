use std::pin::Pin;

pub use async_openai::config::{AzureConfig, Config, OpenAIConfig};

use async_openai::types::chat::{
    ChatChoiceStream, ChatCompletionMessageToolCalls, ChatCompletionRequestAssistantMessageArgs,
    ChatCompletionRequestMessage, ChatCompletionRequestMessageContentPartImageArgs,
    ChatCompletionRequestMessageContentPartTextArgs, ChatCompletionRequestSystemMessageArgs,
    ChatCompletionRequestToolMessageArgs, ChatCompletionRequestUserMessageArgs,
    ChatCompletionRequestUserMessageContent, ChatCompletionRequestUserMessageContentPart,
    ChatCompletionStreamOptions, ChatCompletionToolChoiceOption, ChatCompletionTools,
    CompletionUsage, CreateChatCompletionRequest, CreateChatCompletionRequestArgs,
    CreateChatCompletionStreamResponse, ImageDetail, ImageUrl, ResponseFormat, StopConfiguration,
};
use async_openai::{error::OpenAIError, Client};
use async_trait::async_trait;
use futures::{Stream, StreamExt};

use crate::observability::{traced_event_stream, traced_generate};
use crate::schemas::convert::{LangchainIntoOpenAI, TryLangchainIntoOpenAI};
use crate::{
    language_models::{
        box_llm_events, llm::LLM, options::CallOptions, GenerateResult, LLMError, LLMEvent,
        LLMEventStream, TokenUsage,
    },
    schemas::{
        messages::{ImageContent, Message, MessageType},
        StreamData, ToolCall,
    },
};

mod models;
use models::{model_capabilities, reasoning_effort, Capabilities};

mod responses;
pub use responses::OpenAIResponses;

/// OpenAI model IDs. Any other ID can be passed to [`OpenAI::with_model`] as a string.
#[derive(Clone)]
#[non_exhaustive]
pub enum OpenAIModel {
    /// With [`OpenAI`], reasoning is off unless [`CallOptions::with_thinking`] turns it on,
    /// and always off in calls with functions, because Chat Completions rejects the two
    /// together; [`OpenAIResponses`] can do both. Stop words and the frequency and presence
    /// penalties are not sent, and temperature and top_p only while reasoning is off.
    Gpt6Luna,
    #[deprecated(note = "retired by OpenAI; use OpenAIModel::Gpt6Luna")]
    Gpt35,
    #[deprecated(note = "retired by OpenAI; use OpenAIModel::Gpt6Luna")]
    Gpt4,
    #[deprecated(note = "retired by OpenAI; use OpenAIModel::Gpt6Luna")]
    Gpt4Turbo,
    #[deprecated(note = "retired by OpenAI on 2027-01-14; use OpenAIModel::Gpt6Luna")]
    Gpt4o,
    #[deprecated(note = "retired by OpenAI on 2027-01-14; use OpenAIModel::Gpt6Luna")]
    Gpt4oMini,
}

impl ToString for OpenAIModel {
    #[allow(deprecated)]
    fn to_string(&self) -> String {
        match self {
            OpenAIModel::Gpt6Luna => "gpt-6-luna".to_string(),
            OpenAIModel::Gpt35 => "gpt-3.5-turbo".to_string(),
            OpenAIModel::Gpt4 => "gpt-4".to_string(),
            OpenAIModel::Gpt4Turbo => "gpt-4-turbo-preview".to_string(),
            OpenAIModel::Gpt4o => "gpt-4o".to_string(),
            OpenAIModel::Gpt4oMini => "gpt-4o-mini".to_string(),
        }
    }
}

impl Into<String> for OpenAIModel {
    fn into(self) -> String {
        self.to_string()
    }
}

/// OpenAI models, and any OpenAI-compatible server, through the Chat Completions API.
///
/// Options that an OpenAI model rejects are left out of the request. [`OpenAIResponses`] uses
/// the Responses API, where models can also call functions while they reason.
#[derive(Clone)]
pub struct OpenAI<C: Config> {
    config: C,
    options: CallOptions,
    model: String,
    /// Whether the caller picked `model`, as opposed to getting the default.
    model_chosen: bool,
}

/// `provider` field of the `llm.generate` span. OpenAI-compatible servers report as "openai".
const PROVIDER: &str = "openai";

impl<C: Config> OpenAI<C> {
    pub fn new(config: C) -> Self {
        Self {
            config,
            options: CallOptions::default(),
            model: OpenAIModel::Gpt6Luna.to_string(),
            model_chosen: false,
        }
    }

    /// Sets the model ID, which also decides which parameters a request may contain. On
    /// Azure, pass the ID of the deployed model when it is a reasoning model.
    pub fn with_model<S: Into<String>>(mut self, model: S) -> Self {
        self.model = model.into();
        self.model_chosen = true;
        self
    }

    /// On Azure the deployment in the URL picks the model, so the default model ID says
    /// nothing about what the request may contain.
    fn capabilities(&self) -> Capabilities {
        if !self.model_chosen && self.config.url("").contains("/openai/deployments/") {
            return Capabilities::default();
        }
        model_capabilities(&self.model)
    }

    pub fn with_config(mut self, config: C) -> Self {
        self.config = config;
        self
    }

    pub fn with_options(mut self, options: CallOptions) -> Self {
        self.options = options;
        self
    }
}

impl Default for OpenAI<OpenAIConfig> {
    fn default() -> Self {
        Self::new(OpenAIConfig::default())
    }
}

impl<C: Config + Clone + Send + Sync + 'static> OpenAI<C> {
    async fn generate_untraced(&self, prompt: &[Message]) -> Result<GenerateResult, LLMError> {
        let client = Client::with_config(self.config.clone());
        let request = self.generate_request(prompt, self.options.streaming_func.is_some())?;
        match &self.options.streaming_func {
            Some(func) => {
                let mut stream = client.chat().create_stream(request).await?;
                // Same accumulator as generate_stream, so tool calls survive here too.
                let mut acc = StreamAccumulator::default();
                while let Some(result) = stream.next().await {
                    match result {
                        Ok(response) => {
                            for chat_choice in response.choices.iter() {
                                let chat_choice: ChatChoiceStream = chat_choice.clone();
                                let mut func = func.lock().await;
                                let _ =
                                    func(serde_json::to_string(&chat_choice).unwrap_or("".into()))
                                        .await;
                            }
                            acc.push(response);
                        }
                        Err(err) => {
                            // Used to be printed and dropped, returning a truncated answer.
                            return Err(err.into());
                        }
                    }
                }
                Ok(acc.finish())
            }
            None => {
                let response = client.chat().create(request).await?;
                let mut generate_result = GenerateResult::default();

                if let Some(usage) = response.usage {
                    generate_result.tokens = Some(token_usage(&usage));
                }

                if let Some(choice) = &response.choices.first() {
                    generate_result.generation = choice.message.content.clone().unwrap_or_default();
                    if let Some(calls) = &choice.message.tool_calls {
                        let typed: Vec<ToolCall> = calls
                            .iter()
                            .filter_map(|c| match c {
                                ChatCompletionMessageToolCalls::Function(f) => Some(ToolCall::new(
                                    &f.id,
                                    &f.function.name,
                                    &f.function.arguments,
                                )),
                                _ => None,
                            })
                            .collect();
                        if typed.is_empty() {
                            // Only non-function (custom) tool calls: keep the raw JSON.
                            generate_result.generation =
                                serde_json::to_string(&calls).unwrap_or_default();
                        } else {
                            generate_result = generate_result.with_tool_calls(typed);
                        }
                    }
                } else {
                    generate_result.generation = "".to_string();
                }

                Ok(generate_result)
            }
        }
    }
}

#[async_trait]
impl<C: Config + Clone + Send + Sync + 'static> LLM for OpenAI<C> {
    async fn generate(&self, prompt: &[Message]) -> Result<GenerateResult, LLMError> {
        traced_generate(PROVIDER, &self.model, self.generate_untraced(prompt)).await
    }

    async fn invoke(&self, prompt: &str) -> Result<String, LLMError> {
        self.generate(&[Message::new_human_message(prompt)])
            .await
            .map(|res| res.generation)
    }

    async fn stream(
        &self,
        messages: &[Message],
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamData, LLMError>> + Send>>, LLMError> {
        let client = Client::with_config(self.config.clone());
        let request = self.generate_request(messages, true)?;

        let original_stream = client.chat().create_stream(request).await?;

        let new_stream = original_stream.map(|result| match result {
            Ok(completion) => {
                let value_completion = serde_json::to_value(completion).map_err(LLMError::from)?;
                let tokens = match value_completion.pointer("/usage") {
                    Some(usage) if !usage.is_null() => Some(
                        serde_json::from_value::<TokenUsage>(usage.clone())
                            .map_err(LLMError::from)?,
                    ),
                    _ => None,
                };
                // Some OpenAI-compatible providers send usage together with the last
                // content delta (#290), so the content is read even when usage is present.
                let content = value_completion.pointer("/choices/0/delta/content");
                if tokens.is_none() && content.is_none() {
                    return Err(LLMError::ContentNotFound(
                        "/choices/0/delta/content".to_string(),
                    ));
                }
                let content = content
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_string();

                Ok(StreamData::new(value_completion, tokens, content))
            }
            Err(e) => Err(LLMError::from(e)),
        });

        Ok(Box::pin(new_stream))
    }

    fn generate_stream<'a>(&'a self, messages: &'a [Message]) -> LLMEventStream<'a> {
        let events = box_llm_events(async_stream::try_stream! {
            let client = Client::with_config(self.config.clone());
            let request = self.generate_request(messages, true)?;
            let mut stream = client.chat().create_stream(request).await?;

            let mut acc = StreamAccumulator::default();
            while let Some(chunk) = stream.next().await {
                if let Some(text) = acc.push(chunk?) {
                    yield LLMEvent::Text(text);
                }
            }
            yield LLMEvent::Done(acc.finish());
        });
        traced_event_stream(PROVIDER, &self.model, events)
    }

    fn add_options(&mut self, options: CallOptions) {
        self.options.merge_options(options)
    }
}

/// OpenAI caches long prompts automatically; `cached_tokens` is the part read from it.
fn token_usage(usage: &CompletionUsage) -> TokenUsage {
    let cached = usage
        .prompt_tokens_details
        .as_ref()
        .and_then(|d| d.cached_tokens)
        .unwrap_or(0);
    TokenUsage {
        prompt_tokens: usage.prompt_tokens,
        completion_tokens: usage.completion_tokens,
        total_tokens: usage.total_tokens,
        cache_read_tokens: cached,
        cache_creation_tokens: 0,
    }
}

/// Rebuilds a [`GenerateResult`] from OpenAI stream chunks. Tool calls arrive as
/// fragments keyed by `index`: the first carries `id` and `name`, the rest append to
/// `arguments`. Some OpenAI-compatible servers repeat `id` and `name` on every
/// fragment, so those two are kept from the first non-empty value, not appended.
#[derive(Default)]
struct StreamAccumulator {
    text: String,
    calls: std::collections::BTreeMap<u32, ToolCall>,
    tokens: Option<TokenUsage>,
}

impl StreamAccumulator {
    /// Applies one chunk; returns its text delta, if any. Only the first choice is used.
    fn push(&mut self, chunk: CreateChatCompletionStreamResponse) -> Option<String> {
        if let Some(usage) = chunk.usage {
            self.tokens = Some(token_usage(&usage));
        }
        let delta = chunk.choices.into_iter().find(|c| c.index == 0)?.delta;
        for part in delta.tool_calls.unwrap_or_default() {
            let call = self.calls.entry(part.index).or_default();
            if let Some(id) = part.id.filter(|_| call.id.is_empty()) {
                call.id = id;
            }
            if let Some(function) = part.function {
                if let Some(name) = function.name.filter(|_| call.name.is_empty()) {
                    call.name = name;
                }
                call.arguments
                    .push_str(function.arguments.as_deref().unwrap_or_default());
            }
        }
        let text = delta.content.filter(|t| !t.is_empty())?;
        self.text.push_str(&text);
        Some(text)
    }

    fn finish(self) -> GenerateResult {
        GenerateResult {
            tokens: self.tokens,
            generation: self.text,
            ..Default::default()
        }
        .with_tool_calls(self.calls.into_values().collect())
    }
}

/// An image as an OpenAI `image_url` part: http(s) URLs pass through, base64 data
/// becomes a `data:` URL, and `detail` maps to OpenAI's levels.
fn openai_image_url(image: &ImageContent) -> Result<ImageUrl, OpenAIError> {
    let detail = match image.detail.as_deref().map(str::to_ascii_lowercase) {
        None => None,
        Some(d) if d == "auto" => Some(ImageDetail::Auto),
        Some(d) if d == "low" => Some(ImageDetail::Low),
        Some(d) if d == "high" => Some(ImageDetail::High),
        Some(other) => {
            return Err(OpenAIError::InvalidArgument(format!(
                "unknown image detail {other:?}, expected auto, low or high"
            )))
        }
    };
    Ok(ImageUrl {
        url: image.source().to_url(),
        detail,
    })
}

impl<C: Config> OpenAI<C> {
    fn to_openai_messages(
        &self,
        messages: &[Message],
    ) -> Result<Vec<ChatCompletionRequestMessage>, LLMError> {
        let mut openai_messages: Vec<ChatCompletionRequestMessage> = Vec::new();
        for m in messages {
            match m.message_type {
                MessageType::AIMessage => openai_messages.push(match &m.tool_calls {
                    Some(value) => {
                        let function: Vec<ChatCompletionMessageToolCalls> =
                            serde_json::from_value(value.clone())?;
                        ChatCompletionRequestAssistantMessageArgs::default()
                            .tool_calls(function)
                            .content(m.content.clone())
                            .build()?
                            .into()
                    }
                    None => ChatCompletionRequestAssistantMessageArgs::default()
                        .content(m.content.clone())
                        .build()?
                        .into(),
                }),
                MessageType::HumanMessage => {
                    let content: ChatCompletionRequestUserMessageContent = match &m.images {
                        Some(images) if !images.is_empty() => {
                            let mut parts: Vec<ChatCompletionRequestUserMessageContentPart> =
                                Vec::with_capacity(images.len() + 1);
                            if !m.content.is_empty() {
                                parts.push(
                                    ChatCompletionRequestMessageContentPartTextArgs::default()
                                        .text(m.content.clone())
                                        .build()?
                                        .into(),
                                );
                            }
                            for image in images {
                                parts.push(
                                    ChatCompletionRequestMessageContentPartImageArgs::default()
                                        .image_url(openai_image_url(image)?)
                                        .build()?
                                        .into(),
                                );
                            }
                            parts.into()
                        }
                        _ => m.content.clone().into(),
                    };

                    openai_messages.push(
                        ChatCompletionRequestUserMessageArgs::default()
                            .content(content)
                            .build()?
                            .into(),
                    )
                }
                MessageType::SystemMessage => openai_messages.push(
                    ChatCompletionRequestSystemMessageArgs::default()
                        .content(m.content.clone())
                        .build()?
                        .into(),
                ),
                MessageType::ToolMessage => {
                    openai_messages.push(
                        ChatCompletionRequestToolMessageArgs::default()
                            .content(m.content.clone())
                            .tool_call_id(m.id.clone().unwrap_or_default())
                            .build()?
                            .into(),
                    );
                }
            }
        }
        Ok(openai_messages)
    }

    fn generate_request(
        &self,
        messages: &[Message],
        stream: bool,
    ) -> Result<CreateChatCompletionRequest, LLMError> {
        let messages: Vec<ChatCompletionRequestMessage> = self.to_openai_messages(messages)?;
        let mut request_builder = CreateChatCompletionRequestArgs::default();
        let caps = self.capabilities();
        let has_tools = self
            .options
            .functions
            .as_ref()
            .is_some_and(|f| !f.is_empty());
        let effort = reasoning_effort(caps, self.options.thinking.as_ref(), has_tools);
        let sampling = caps.allows_sampling(effort.as_ref());
        let penalties = sampling && !caps.no_penalties;
        if let Some(temperature) = self.options.temperature.filter(|_| sampling) {
            request_builder.temperature(temperature);
        }
        if let Some(max_tokens) = self.options.max_tokens {
            if caps.completion_token_limit {
                request_builder.max_completion_tokens(max_tokens);
            } else {
                request_builder.max_tokens(max_tokens);
            }
        }
        if let Some(top_p) = self.options.top_p.filter(|_| sampling) {
            request_builder.top_p(top_p);
        }
        if let Some(seed) = self.options.seed.and_then(|s| i64::try_from(s).ok()) {
            request_builder.seed(seed);
        }
        if let Some(frequency_penalty) = self.options.frequency_penalty.filter(|_| penalties) {
            request_builder.frequency_penalty(frequency_penalty);
        }
        if let Some(presence_penalty) = self.options.presence_penalty.filter(|_| penalties) {
            request_builder.presence_penalty(presence_penalty);
        }
        let n = self.options.n.filter(|_| !caps.no_n);
        if let Some(n) = n.and_then(|n| u8::try_from(n).ok()) {
            request_builder.n(n);
        }
        if stream {
            request_builder.stream(true);
            if let Some(include_usage) = self.options.stream_usage {
                request_builder.stream_options(ChatCompletionStreamOptions {
                    include_usage: Some(include_usage),
                    include_obfuscation: None,
                });
            }
        }
        request_builder.model(self.model.to_string());
        if let Some(stop_words) = self.options.stop_words.as_ref().filter(|_| !caps.no_stop) {
            request_builder.stop(StopConfiguration::StringArray(stop_words.clone()));
        }

        if let Some(functions) = &self.options.functions {
            let functions: Result<Vec<ChatCompletionTools>, OpenAIError> = functions
                .clone()
                .into_iter()
                .map(|f| f.try_into_openai())
                .collect();
            request_builder.tools(functions?);
        }

        if let Some(behavior) = &self.options.function_call_behavior {
            request_builder
                .tool_choice::<ChatCompletionToolChoiceOption>(behavior.clone().into_openai());
        }

        if let Some(response_format) = &self.options.response_format {
            request_builder
                .response_format::<ResponseFormat>(response_format.clone().into_openai());
        }

        if let Some(effort) = effort {
            request_builder.reasoning_effort(effort);
        }

        request_builder.messages(messages);
        Ok(request_builder.build()?)
    }
}

#[cfg(test)]
mod mock_tests;

#[cfg(test)]
mod tests {
    use crate::schemas::FunctionDefinition;

    use super::*;

    use base64::prelude::*;
    use serde_json::json;
    use std::sync::Arc;
    use tokio::sync::Mutex;
    use tokio::test;

    #[test]
    #[ignore]
    async fn test_invoke() {
        let message_complete = Arc::new(Mutex::new(String::new()));

        // Define the streaming function
        // This function will append the content received from the stream to `message_complete`
        let streaming_func = {
            let message_complete = message_complete.clone();
            move |content: String| {
                let message_complete = message_complete.clone();
                async move {
                    let mut message_complete_lock = message_complete.lock().await;
                    println!("Content: {:?}", content);
                    message_complete_lock.push_str(&content);
                    Ok(())
                }
            }
        };
        let options = CallOptions::new().with_streaming_func(streaming_func);
        // Setup the OpenAI client with the necessary options
        let open_ai = OpenAI::new(OpenAIConfig::default())
            .with_model(OpenAIModel::Gpt6Luna.to_string()) // You can change the model as needed
            .with_options(options);

        // Define a set of messages to send to the generate function

        // Call the generate function
        match open_ai.invoke("hola").await {
            Ok(result) => {
                // Print the response from the generate function
                println!("Generate Result: {:?}", result);
                println!("Message Complete: {:?}", message_complete.lock().await);
            }
            Err(e) => {
                // Handle any errors
                eprintln!("Error calling generate: {:?}", e);
            }
        }
    }

    #[test]
    #[ignore]
    async fn test_generate_function() {
        let message_complete = Arc::new(Mutex::new(String::new()));

        // Define the streaming function
        // This function will append the content received from the stream to `message_complete`
        let streaming_func = {
            let message_complete = message_complete.clone();
            move |content: String| {
                let message_complete = message_complete.clone();
                async move {
                    let content = serde_json::from_str::<ChatChoiceStream>(&content).unwrap();
                    if content.finish_reason.is_some() {
                        return Ok(());
                    }
                    let mut message_complete_lock = message_complete.lock().await;
                    println!("Content: {:?}", content);
                    message_complete_lock.push_str(&content.delta.content.unwrap());
                    Ok(())
                }
            }
        };
        // Define the streaming function as an async block without capturing external references directly
        let options = CallOptions::new().with_streaming_func(streaming_func);
        // Setup the OpenAI client with the necessary options
        let open_ai = OpenAI::new(OpenAIConfig::default())
            .with_model(OpenAIModel::Gpt6Luna.to_string()) // You can change the model as needed
            .with_options(options);

        // Define a set of messages to send to the generate function
        let messages = vec![Message::new_human_message("Hello, how are you?")];

        // Call the generate function
        match open_ai.generate(&messages).await {
            Ok(result) => {
                // Print the response from the generate function
                println!("Generate Result: {:?}", result);
                println!("Message Complete: {:?}", message_complete.lock().await);
            }
            Err(e) => {
                // Handle any errors
                eprintln!("Error calling generate: {:?}", e);
            }
        }
    }

    #[test]
    #[ignore]
    async fn test_openai_stream() {
        // Setup the OpenAI client with the necessary options
        let open_ai = OpenAI::default().with_model(OpenAIModel::Gpt6Luna.to_string());

        // Define a set of messages to send to the generate function
        let messages = vec![Message::new_human_message("Hello, how are you?")];

        open_ai
            .stream(&messages)
            .await
            .unwrap()
            .for_each(|result| async {
                match result {
                    Ok(stream_data) => {
                        println!("Stream Data: {:?}", stream_data.content);
                    }
                    Err(e) => {
                        eprintln!("Error calling generate: {:?}", e);
                    }
                }
            })
            .await;
    }

    #[test]
    #[ignore]
    async fn test_function() {
        let mut functions = Vec::new();
        functions.push(FunctionDefinition {
            name: "cli".to_string(),
            description: "Use the Ubuntu command line to preform any action you wish.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The raw command you want executed"
                    }
                },
                "required": ["command"]
            }),
        });

        let llm = OpenAI::default()
            .with_model(OpenAIModel::Gpt6Luna)
            .with_config(OpenAIConfig::new())
            .with_options(CallOptions::new().with_functions(functions));
        let response = llm
            .invoke("Use the command line to create a new rust project. Execute the first command.")
            .await
            .unwrap();
        println!("{}", response)
    }

    #[test]
    #[ignore]
    async fn test_generate_with_image_message() {
        // Setup the OpenAI client with the necessary options
        let open_ai =
            OpenAI::new(OpenAIConfig::default()).with_model(OpenAIModel::Gpt6Luna.to_string());

        // Convert image to base64
        let image = std::fs::read("./src/llm/test_data/example.jpg").unwrap();
        let image_base64 = BASE64_STANDARD.encode(image);

        // Define a set of messages to send to the generate function
        let image_urls = vec![format!("data:image/jpeg;base64,{image_base64}")];
        let messages = vec![
            Message::new_human_message("Describe this image"),
            Message::new_human_message_with_images(image_urls),
        ];

        // Call the generate function
        let response = open_ai.generate(&messages).await.unwrap();
        println!("Response: {:?}", response);
    }
}
