//! OpenAI's Responses API: the model reasons and calls functions in the same run, which Chat
//! Completions (the `OpenAI` client) doesn't allow with GPT-6 models.
//!
//! `OPENAI_API_KEY=... cargo run --example llm_openai_responses`

use std::{error::Error, io::Write, sync::Arc};

use async_trait::async_trait;
use futures::StreamExt;
use langchain_rust::{
    agent::{AgentExecutor, AgentStreamEvent, OpenAiToolAgentBuilder},
    language_models::{options::CallOptions, ThinkingConfig, ThinkingDisplay, ThinkingEffort},
    llm::openai::OpenAIResponses,
    prompt_args,
    tools::Tool,
};
use serde_json::Value;

struct Stock;

#[async_trait]
impl Tool for Stock {
    fn name(&self) -> String {
        "warehouse_stock".into()
    }

    fn description(&self) -> String {
        "Returns how many units of a product are in the warehouse. Input: the product name.".into()
    }

    async fn run(&self, input: Value) -> Result<String, Box<dyn Error>> {
        let blue = input.to_string().to_lowercase().contains("blue");
        Ok(if blue { "7319 units" } else { "2681 units" }.into())
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let llm = OpenAIResponses::default()
        .with_model("gpt-6-luna")
        .with_options(
            CallOptions::new().with_thinking(
                ThinkingConfig::enabled()
                    .with_effort(ThinkingEffort::Medium)
                    .with_display(ThinkingDisplay::Summarized),
            ),
        );
    let agent = OpenAiToolAgentBuilder::new()
        .tools(&[Arc::new(Stock)])
        .build(llm)?;

    let executor = AgentExecutor::from_agent(agent);
    let mut events = executor.stream_events(prompt_args! {
        "input" => "A box holds 12 pens. How many full boxes can I fill with all the blue and red pens in the warehouse, if each box has one color?"
    });
    while let Some(event) = events.next().await {
        match event? {
            AgentStreamEvent::Thinking(chunk) => print!("\x1b[2m{chunk}\x1b[0m"),
            AgentStreamEvent::ToolStart { tool, input } => println!("\n-> {tool}({input})"),
            AgentStreamEvent::ToolEnd { output, .. } => println!("<- {output}"),
            AgentStreamEvent::Finish { output } => println!("\n{output}"),
            _ => {}
        }
        std::io::stdout().flush()?;
    }
    Ok(())
}
