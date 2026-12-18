#![allow(dead_code)]
//! LangChain Rust connects language models to prompt templates, conversation
//! memory, external tools, and document retrieval.
//!
//! # Documentation
//!
//! - [API reference](https://docs.rs/langchain-rust/latest/langchain_rust/)
//! - [Runnable examples](https://github.com/Abraxas-365/langchain-rust/tree/main/examples)
//! - [Tracing example](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/tracing.rs)
//!
//! # Quick start
//!
//! Set `OPENAI_API_KEY` to run this example. The chain fills in the prompt's
//! `topic` variable and sends the resulting message to OpenAI.
//!
//! ```no_run
//! use langchain_rust::{
//!     chain::{Chain, LLMChainBuilder},
//!     llm::openai::OpenAI,
//!     prompt::HumanMessagePromptTemplate,
//!     prompt_args, template_fstring,
//! };
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let prompt = HumanMessagePromptTemplate::new(template_fstring!(
//!         "Explain {topic} in one sentence.", "topic"
//!     ));
//!     let chain = LLMChainBuilder::new()
//!         .prompt(prompt)
//!         .llm(OpenAI::default())
//!         .build()?;
//!
//!     let answer = chain.invoke(prompt_args! { "topic" => "Rust ownership" }).await?;
//!     println!("{answer}");
//!     Ok(())
//! }
//! ```
//!
//! # Modules
//!
//! - [`llm`] connects to a language model provider.
//! - [`chain`] combines prompts, models, and memory.
//! - [`agent`] lets a model choose which tools to call.
//! - [`vectorstore`] stores documents and retrieves them by similarity.
//!
//! # Observability and debugging
//!
//! The crate is instrumented with [`tracing`]: every LLM call runs in an `llm.generate`
//! span (provider, model, token usage, tool call count, error), embeddings in
//! `embed.documents` / `embed.query`, `LLMChain` in `chain.call`, and agent runs in
//! `agent.run` with an `agent.plan` span per step and a `tool.call` span per tool.
//!
//! Install a [`tracing`] subscriber to see these spans. The tracing example uses
//! `tracing-subscriber` with an environment filter. Set `RUST_LOG=langchain_rust=info`
//! to see the crate's info-level spans. You can also export spans to OpenTelemetry or Langfuse.
//! Without one, log events are forwarded to the [`log`](https://docs.rs/log) crate, so
//! `env_logger` keeps working.
pub mod agent;
mod blocking;
pub mod chain;
pub mod document_loaders;
pub mod embedding;
pub mod language_models;
pub mod llm;
pub mod memory;
mod observability;
pub mod output_parsers;
pub mod prompt;
pub mod schemas;
pub mod semantic_router;
pub mod text_splitter;
pub mod tools;
pub mod vectorstore;

#[cfg(test)]
pub(crate) mod test_utils;

pub use url;
