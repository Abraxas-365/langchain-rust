//! Web search with upAPI, alone and inside a tools agent.
//!
//! `UPAPI_API_KEY=... OPENAI_API_KEY=... cargo run --example upapi_search`
//!
//! Any OpenAI-compatible endpoint works for the agent half: set `OPENAI_BASE_URL` and
//! `OPENAI_MODEL` next to the key.

use std::{error::Error, sync::Arc};

use futures::StreamExt;
use langchain_rust::{
    agent::{AgentExecutor, AgentStreamEvent, OpenAiToolAgentBuilder},
    llm::openai::{OpenAI, OpenAIModel},
    prompt_args,
    tools::UpapiSearch,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let search = UpapiSearch::new().with_max_results(3)?;

    // Typed results, no model involved.
    for result in search.search("tokio release notes").await? {
        println!("{} - {}", result.title.unwrap_or_default(), result.url);
    }

    // As a tool: the agent's own model reads the snippets and answers.
    let model =
        std::env::var("OPENAI_MODEL").unwrap_or_else(|_| OpenAIModel::Gpt4oMini.to_string());
    let agent = OpenAiToolAgentBuilder::new()
        .tools(&[Arc::new(search)])
        .build(OpenAI::default().with_model(model))?;
    let executor = AgentExecutor::from_agent(agent);
    let mut events = executor.stream_events(prompt_args! {
        "input" => "When was Tokio 1.0 released? Cite the URL."
    });
    while let Some(event) = events.next().await {
        match event? {
            AgentStreamEvent::ToolStart { tool, input } => println!("\n-> {tool}({input})"),
            AgentStreamEvent::ToolEnd { output, .. } => {
                // The first hit is enough to see what the tool returned.
                let first_hit: Vec<_> = output.lines().take(3).collect();
                println!("<- {}", first_hit.join("\n"));
            }
            AgentStreamEvent::Finish { output } => println!("\n{output}"),
            _ => {}
        }
    }
    Ok(())
}
