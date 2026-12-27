// Set GREENPT_API_KEY to an API-credit key and run cargo run --example embedding_greenpt.
// https://docs.greenpt.ai/embeddings
use langchain_rust::embedding::{
    cosine_similarity,
    openai::{OpenAIConfig, OpenAiEmbedder},
    Embedder,
};

fn nearest(query: &[f64], vectors: &[Vec<f64>]) -> Option<usize> {
    vectors
        .iter()
        .enumerate()
        .map(|(i, v)| (i, cosine_similarity(query, v)))
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let key = std::env::var("GREENPT_API_KEY")?;
    if key.trim().is_empty() {
        return Err("GREENPT_API_KEY cannot be empty".into());
    }
    let config = OpenAIConfig::default()
        .with_api_base("https://api.greenpt.ai/v1")
        .with_api_key(key);
    let embedder = OpenAiEmbedder::new(config).with_model("green-embedding");

    let documents = [
        String::from("The library closes at six on Fridays."),
        String::from("The next train to Paris leaves from platform three."),
    ];
    let vectors = embedder.embed_documents(&documents).await?;
    let query = embedder.embed_query("Where do I board the train?").await?;
    if vectors.len() != documents.len()
        || query.is_empty()
        || vectors.iter().any(|v| v.len() != query.len())
    {
        return Err("unexpected embedding count or dimension".into());
    }
    if let Some(i) = nearest(&query, &vectors) {
        println!("{}", documents[i]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_by_direction_not_magnitude() {
        let vectors = vec![vec![100.0, 100.0], vec![1.0, 0.0]];
        assert_eq!(nearest(&[1.0, 0.0], &vectors), Some(1));
        assert_eq!(nearest(&[1.0, 0.0], &[]), None);
    }
}
