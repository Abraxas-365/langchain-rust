//! What each OpenAI model accepts on Chat Completions.

use async_openai::types::chat::ReasoningEffort;

use crate::language_models::{ThinkingConfig, ThinkingEffort};

/// Request differences between model families. The default fits `gpt-4`-style models and
/// the models of OpenAI-compatible servers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Capabilities {
    /// The limit goes in `max_completion_tokens`; `max_tokens` is rejected.
    pub completion_token_limit: bool,
    /// `stop` is rejected.
    pub no_stop: bool,
    /// `temperature` and `top_p` are rejected unless `reasoning_effort` is `none`.
    pub sampling_needs_no_reasoning: bool,
    /// Accepts `reasoning_effort: "none"`, and function tools only with it.
    pub tools_need_no_reasoning: bool,
    /// Reasoning stays off until the caller asks for it, so that a token limit is spent on
    /// the answer.
    pub reasoning_is_opt_in: bool,
}

/// Capabilities by model ID prefix. IDs with a vendor prefix (`openai/gpt-6-luna`) belong
/// to gateways with their own parameter rules and get the default.
pub(crate) fn model_capabilities(model: &str) -> Capabilities {
    let is = |id: &str| {
        model
            .strip_prefix(id)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('-'))
    };
    let gpt6 = model.starts_with("gpt-6");
    let luna = is("gpt-6-luna");
    Capabilities {
        completion_token_limit: gpt6
            || model.starts_with("gpt-5")
            || is("o1")
            || is("o3")
            || is("o4"),
        no_stop: gpt6,
        sampling_needs_no_reasoning: gpt6,
        tools_need_no_reasoning: luna || is("gpt-6-sol"),
        reasoning_is_opt_in: luna,
    }
}

/// `reasoning_effort` for a request, or `None` to leave it out. Models without reasoning
/// reject the parameter, so without an explicit effort it is only sent to turn reasoning
/// off where the model has that switch.
pub(crate) fn reasoning_effort(
    caps: Capabilities,
    config: Option<&ThinkingConfig>,
    has_tools: bool,
) -> Option<ReasoningEffort> {
    if caps.tools_need_no_reasoning {
        let off = match config {
            Some(config) => !config.enabled,
            None => caps.reasoning_is_opt_in,
        };
        if off || has_tools {
            return Some(ReasoningEffort::None);
        }
    }
    let config = config.filter(|config| config.enabled)?;
    Some(match config.effort? {
        ThinkingEffort::Low => ReasoningEffort::Low,
        ThinkingEffort::Medium => ReasoningEffort::Medium,
        ThinkingEffort::High => ReasoningEffort::High,
        ThinkingEffort::XHigh => ReasoningEffort::Xhigh,
        ThinkingEffort::Max => ReasoningEffort::Max,
    })
}
