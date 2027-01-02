use langchain_rust::llm::OpenAIConfig;

use langchain_rust::{language_models::llm::LLM, llm::openai::OpenAI};

#[tokio::main]
async fn main() {
    // Reads the key from OPENAI_API_KEY.
    let open_ai = OpenAI::default();
    let response = open_ai.invoke("hola").await.unwrap();
    println!("{}", response);

    // The key, the base URL and the model can also be set in code. The base URL can point to
    // any OpenAI-compatible server.
    let key = std::env::var("OPENAI_API_KEY").expect("OPENAI_API_KEY must be set");
    let open_ai = OpenAI::default()
        .with_config(
            OpenAIConfig::default()
                .with_api_base("https://api.openai.com/v1")
                .with_api_key(key),
        )
        .with_model("gpt-6-luna");
    let response = open_ai.invoke("hola").await.unwrap();
    println!("{}", response);
}
