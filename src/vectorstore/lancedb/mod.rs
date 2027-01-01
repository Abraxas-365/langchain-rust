//! Embedded LanceDB vector storage.

use std::{error::Error, path::Path, sync::Arc};

use async_trait::async_trait;
use futures::TryStreamExt;
use lancedb::{
    arrow::{
        arrow_array::{types::Float32Type, FixedSizeListArray, RecordBatch, StringArray},
        arrow_schema::{DataType, Field, Schema},
    },
    query::{ExecutableQuery, QueryBase, Select},
    Table,
};
use serde_json::Value;
use uuid::Uuid;

use super::{VecStoreOptions, VectorStore};
use crate::{embedding::Embedder, schemas::Document};

/// A local LanceDB table. Each append assigns fresh UUIDs, ignoring caller IDs.
pub struct LanceDB {
    table: Table,
    schema: Arc<Schema>,
    embedder: Box<dyn Embedder>,
    dimension: i32,
}

impl LanceDB {
    /// Open or create a table using the embedding model's output dimension.
    pub async fn new(
        path: impl AsRef<Path>,
        table_name: &str,
        embedder: impl Embedder + 'static,
        dimension: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let dimension = i32::try_from(dimension)?;
        if dimension == 0 {
            return Err("LanceDB vector dimension must be positive".into());
        }
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("content", DataType::Utf8, false),
            Field::new("metadata", DataType::Utf8, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dimension,
                ),
                false,
            ),
        ]));
        let path = path.as_ref().to_str().ok_or("LanceDB path must be UTF-8")?;
        let db = lancedb::connect(path).execute().await?;
        let table = match db.open_table(table_name).execute().await {
            Ok(table) => {
                if table.schema().await?.fields() != schema.fields() {
                    return Err(format!("Incompatible LanceDB schema for {table_name}, expected {dimension}-dimensional vectors and id, content, metadata columns").into());
                }
                table
            }
            Err(lancedb::Error::TableNotFound { .. }) => {
                db.create_empty_table(table_name, schema.clone())
                    .execute()
                    .await?
            }
            Err(err) => return Err(err.into()),
        };
        Ok(Self {
            table,
            schema,
            embedder: Box::new(embedder),
            dimension,
        })
    }

    fn embedder<'a>(
        &'a self,
        opt: &'a VecStoreOptions<Value>,
    ) -> Result<&'a dyn Embedder, Box<dyn Error>> {
        if opt.name_space.is_some() || opt.filters.is_some() || opt.score_threshold.is_some() {
            return Err("LanceDB does not support namespaces, filters or score thresholds".into());
        }
        Ok(opt.embedder.as_deref().unwrap_or(self.embedder.as_ref()))
    }

    fn validate(&self, vector: &[f64]) -> Result<(), Box<dyn Error>> {
        if vector.len() != self.dimension as usize {
            return Err(format!(
                "Expected embedding dimension {}, got {}",
                self.dimension,
                vector.len()
            )
            .into());
        }
        Ok(())
    }
}

#[async_trait]
impl VectorStore for LanceDB {
    type Options = VecStoreOptions<Value>;

    async fn add_documents(
        &self,
        docs: &[Document],
        opt: &Self::Options,
    ) -> Result<Vec<String>, Box<dyn Error>> {
        let embedder = self.embedder(opt)?;
        if docs.is_empty() {
            return Ok(vec![]);
        }
        let texts: Vec<_> = docs.iter().map(|doc| doc.page_content.clone()).collect();
        let embeddings = embedder.embed_documents(&texts).await?;
        if embeddings.len() != docs.len() {
            return Err(format!(
                "Expected {} embeddings, got {}",
                docs.len(),
                embeddings.len()
            )
            .into());
        }
        for vector in &embeddings {
            self.validate(vector)?;
        }
        let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            embeddings
                .into_iter()
                .map(|v| Some(v.into_iter().map(|x| Some(x as f32)))),
            self.dimension,
        );
        let ids: Vec<_> = docs.iter().map(|_| Uuid::new_v4().to_string()).collect();
        let metadata = docs
            .iter()
            .map(|doc| serde_json::to_string(&doc.metadata))
            .collect::<Result<Vec<_>, _>>()?;
        let batch = RecordBatch::try_new(
            self.schema.clone(),
            vec![
                Arc::new(StringArray::from_iter_values(&ids)),
                Arc::new(StringArray::from_iter_values(texts)),
                Arc::new(StringArray::from_iter_values(metadata)),
                Arc::new(vectors),
            ],
        )?;
        self.table.add(batch).execute().await?;
        Ok(ids)
    }

    async fn similarity_search(
        &self,
        query: &str,
        limit: usize,
        opt: &Self::Options,
    ) -> Result<Vec<Document>, Box<dyn Error>> {
        let embedder = self.embedder(opt)?;
        if limit == 0 {
            return Ok(vec![]);
        }
        let vector = embedder.embed_query(query).await?;
        self.validate(&vector)?;
        let vector: Vec<_> = vector.into_iter().map(|x| x as f32).collect();
        let mut batches = self
            .table
            .query()
            .nearest_to(vector)?
            .limit(limit)
            .select(Select::columns(&["id", "content", "metadata"]))
            .execute()
            .await?;
        let mut docs = Vec::new();
        while let Some(batch) = batches.try_next().await? {
            let strings = |name: &str| {
                batch
                    .column_by_name(name)
                    .and_then(|a| a.as_any().downcast_ref::<StringArray>())
                    .ok_or_else(|| format!("Expected LanceDB string column {name}"))
            };
            let ids = strings("id")?;
            let content = strings("content")?;
            let metadata = strings("metadata")?;
            for row in 0..batch.num_rows() {
                docs.push(
                    Document::new(content.value(row))
                        .with_id(ids.value(row))
                        .with_metadata(serde_json::from_str(metadata.value(row))?),
                );
            }
        }
        Ok(docs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::EmbedderError;
    use serde_json::json;
    use tempfile::tempdir;

    struct Fake;

    #[async_trait]
    impl Embedder for Fake {
        async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f64>>, EmbedderError> {
            let mut vectors = vec![];
            for text in texts {
                if text != "missing" {
                    vectors.push(self.embed_query(text).await?);
                }
            }
            Ok(vectors)
        }

        async fn embed_query(&self, text: &str) -> Result<Vec<f64>, EmbedderError> {
            Ok(match text {
                "short" => vec![1.0],
                "far" => vec![-1.0, 0.0],
                "middle" => vec![0.0, 1.0],
                _ => vec![1.0, 0.0],
            })
        }
    }

    #[tokio::test]
    async fn ranked_results_survive_reopen() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        let opt = VecStoreOptions::default();
        let store = LanceDB::new(dir.path(), "docs", Fake, 2).await?;
        let docs = ["far", "near", "middle"].map(|text| {
            Document::new(text)
                .with_metadata([("source".into(), json!({"tags": [text, 42]}))].into())
        });
        let ids = store.add_documents(&docs, &opt).await?;
        assert_eq!(ids.len(), 3);
        assert_eq!(
            ids.iter().collect::<std::collections::HashSet<_>>().len(),
            3
        );
        let hits = store.similarity_search("query", 2, &opt).await?;
        assert_eq!(hits.len(), 2);
        for (hit, index) in hits.iter().zip([1, 2]) {
            assert_eq!(hit.id.as_ref(), Some(&ids[index]));
            assert_eq!(hit.page_content, docs[index].page_content);
            assert_eq!(hit.metadata, docs[index].metadata);
        }
        drop(store);
        assert!(LanceDB::new(dir.path(), "docs", Fake, 3).await.is_err());
        let store = LanceDB::new(dir.path(), "docs", Fake, 2).await?;
        let hits = store.similarity_search("far", 3, &opt).await?;
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].page_content, "far");
        assert_eq!(hits[0].metadata, docs[0].metadata);
        Ok(())
    }

    #[tokio::test]
    async fn empty_inputs_and_invalid_embeddings() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        let store = LanceDB::new(dir.path(), "docs", Fake, 2).await?;
        let opt = VecStoreOptions::default();
        assert!(store.add_documents(&[], &opt).await?.is_empty());
        assert!(store.similarity_search("query", 1, &opt).await?.is_empty());
        store.add_documents(&[Document::new("far")], &opt).await?;
        assert!(store.similarity_search("short", 0, &opt).await?.is_empty());
        assert!(store.similarity_search("short", 1, &opt).await.is_err());
        for bad in ["short", "missing"] {
            let batch = [Document::new("near"), Document::new(bad)];
            assert!(store.add_documents(&batch, &opt).await.is_err());
        }
        let hits = store.similarity_search("query", 5, &opt).await?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].page_content, "far");
        let filtered = opt.with_filters(json!({}));
        assert!(store
            .similarity_search("query", 1, &filtered)
            .await
            .is_err());
        Ok(())
    }
}
