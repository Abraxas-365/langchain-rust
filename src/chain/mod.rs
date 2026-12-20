//! Compose prompts and models into reusable chains.
//!
//! Use [`LLMChainBuilder`] to pair a prompt template with a model, then pass
//! the template variables to [`Chain::invoke`]. A conversational chain adds
//! memory so the prompt can include earlier messages.
//!
//! Start with a [single prompt](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/llm_chain.rs)
//! or a [conversation](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/conversational_chain.rs).
//! Higher-level chains can [run steps in sequence](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/sequential_chain.rs),
//! [route inputs](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/router_chain.rs), or
//! [answer questions about documents](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/qa_chain.rs).

pub mod chain_trait;
pub use chain_trait::*;

pub mod conversational;
pub use conversational::*;

pub use llm_chain::*;
pub mod llm_chain;

mod sequential;
pub use sequential::*;

pub mod sql_datbase;
pub use sql_datbase::*;

mod stuff_documents;
pub use stuff_documents::*;

mod combine_documents;
pub use combine_documents::*;

mod question_answering;
pub use question_answering::*;

mod conversational_retrieval_qa;
pub use conversational_retrieval_qa::*;

mod router;
pub use router::*;

mod api;
pub use api::{
    APIChain, API_CHAIN_DEFAULT_INPUT_KEY, API_CHAIN_DEFAULT_OUTPUT_KEY, API_CHAIN_REQUEST_KEY,
    API_CHAIN_RESPONSE_KEY,
};

mod constitutional;
pub use constitutional::{
    ConstitutionalChain, ConstitutionalOutput, ConstitutionalPrinciple, CritiqueRevision,
    CONSTITUTIONAL_INITIAL_OUTPUT_KEY, CONSTITUTIONAL_STEPS_KEY,
};

mod error;
pub use error::*;

mod llm_math;
pub use llm_math::{
    LLMMathChain, MathAnswer, LLM_MATH_DEFAULT_INPUT_KEY, LLM_MATH_DEFAULT_OUTPUT_KEY,
    LLM_MATH_EXPRESSION_KEY,
};

mod transform;
pub use transform::TransformChain;

pub mod options;

#[cfg(test)]
mod tests;
