//! Store documents and search for similar text with [`VectorStore`].
//!
//! Configure the store with an [`Embedder`](crate::embedding::Embedder) to
//! convert documents and queries into vectors. Use the same embedding model
//! for indexing and search.
//!
//! Enable the Cargo feature for your backend, such as `postgres` for pgvector
//! or `qdrant` for Qdrant. The `vector_store_*` examples show how to connect
//! to each backend, including [PostgreSQL](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/vector_store_postgres.rs)
//! and [Qdrant](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/vector_store_qdrant.rs).

mod options;

#[cfg(feature = "lancedb")]
pub mod lancedb;

#[cfg(feature = "postgres")]
pub mod pgvector;

#[cfg(feature = "redis")]
pub mod redis;

#[cfg(feature = "sqlite-vss")]
pub mod sqlite_vss;

#[cfg(feature = "sqlite-vec")]
pub mod sqlite_vec;

#[cfg(any(feature = "sqlite-vec", feature = "sqlite-vss"))]
mod sqlite_rows;

#[cfg(feature = "surrealdb")]
pub mod surrealdb;

#[cfg(feature = "weaviate")]
pub mod weaviate;

#[cfg(feature = "milvus")]
pub mod milvus;

#[cfg(feature = "opensearch")]
pub mod opensearch;

#[cfg(feature = "qdrant")]
pub mod qdrant;

#[cfg(feature = "mongodb")]
pub mod mongodb;

#[cfg(feature = "chroma")]
pub mod chroma;

#[cfg(feature = "pinecone")]
pub mod pinecone;

#[cfg(feature = "mariadb")]
pub mod mariadb;

mod vectorstore;

pub use options::*;
pub use vectorstore::*;
