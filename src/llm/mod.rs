//! Choose a language model provider.
//!
//! OpenAI, Claude, Ollama, Qwen, and DeepSeek implement the same
//! [`LLM`](crate::language_models::llm::LLM) trait. Use it to invoke a model
//! directly or pass the configured model to a [chain](crate::chain).
//!
//! See the provider examples for [OpenAI](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/llm_openai.rs),
//! [Claude](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/llm_anthropic_claude.rs),
//! [Ollama](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/llm_ollama.rs),
//! [Qwen](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/llm_alibaba_qwen.rs), and
//! [DeepSeek](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/llm_deepseek.rs).

pub mod openai;
pub use openai::*;

pub mod claude;
pub use claude::*;

pub mod ollama;
pub use ollama::*;

pub mod qwen;
pub use qwen::*;

pub mod deepseek;
pub use deepseek::*;

mod cache;
pub use cache::{CachedLLM, InMemoryLLMCache, LLMCache};

#[cfg(feature = "budget")]
mod budget;
#[cfg(feature = "budget")]
pub use budget::{BudgetedLLM, Limit};

mod sse;

#[cfg(test)]
mod http_mock_tests;

#[cfg(feature = "bedrock")]
pub mod bedrock;

#[cfg(feature = "bedrock")]
pub use bedrock::*;
