//! `CONTEXT_DEV_API_KEY=... cargo run --example context_search`

use langchain_rust::tools::{ContextSearch, Tool};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let search = ContextSearch::new().with_num_results(3)?;
    println!("{}", search.call("Rust release notes").await?);
    Ok(())
}
