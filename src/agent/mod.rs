//! Run agents that choose tools in response to user input.
//!
//! An [`Agent`] decides what to do next. [`AgentExecutor`] runs the selected
//! tools and returns their results to the agent until it produces an answer
//! or reaches a limit. Compare the [tool-calling agent](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/open_ai_tools_agent.rs)
//! with the [ReAct agent](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/react_agent.rs), which alternates actions and observations.
//!
//! Use [`AgentExecutor::stream_events`] to follow a [run as it happens](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/streaming_agent.rs)
//! and [`AgentExecutor::with_cancellation`] to supply a cancellation token.

mod agent;
pub use agent::*;

mod executor;
pub use executor::*;

mod chat;
pub use chat::*;

mod open_ai_tools;
pub use open_ai_tools::*;

mod react;
pub use react::*;

mod error;
pub use error::*;

#[cfg(test)]
mod tests;
