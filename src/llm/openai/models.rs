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
    /// `n` is rejected.
    pub no_n: bool,
    /// The frequency and presence penalties fail even with reasoning off.
    pub no_penalties: bool,
    /// `temperature`, `top_p` and the penalties are rejected while the model reasons.
    pub no_sampling_while_reasoning: bool,
    /// The model reasons when `reasoning_effort` is left out.
    pub reasons_by_default: bool,
    /// Accepts `reasoning_effort: "none"`.
    pub reasoning_can_be_off: bool,
    /// Function tools are rejected unless `reasoning_effort` is `none`.
    pub tools_need_no_reasoning: bool,
    /// Function tools are rejected next to an effort, but accepted when it is left out.
    pub tools_reject_effort: bool,
    /// Reasoning stays off until the caller asks for it, so that a token limit is spent on
    /// the answer.
    pub reasoning_is_opt_in: bool,
}

impl Capabilities {
    /// Whether `temperature`, `top_p` and the penalties can go next to `effort`.
    pub fn allows_sampling(&self, effort: Option<&ReasoningEffort>) -> bool {
        let reasons = match effort {
            Some(effort) => *effort != ReasoningEffort::None,
            None => self.reasons_by_default,
        };
        !(self.no_sampling_while_reasoning && reasons)
    }
}

/// Capabilities by model ID prefix. IDs with a vendor prefix (`openai/gpt-6-luna`) belong
/// to gateways with their own parameter rules and get the default.
pub(crate) fn model_capabilities(model: &str) -> Capabilities {
    let is = |id: &str| {
        model
            .strip_prefix(id)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('-'))
    };
    let gpt5_or_6 = model.starts_with("gpt-5") || model.starts_with("gpt-6");
    let luna = is("gpt-6-luna");
    let off_by_default = is("gpt-5.1") || is("gpt-5.2") || is("gpt-5.4");
    let tools_reject_effort = is("gpt-5.4") || is("gpt-5.5");
    let tools_need_no_reasoning =
        model.starts_with("gpt-5.6") || luna || is("gpt-6-sol") || is("gpt-6.1-terra");
    Capabilities {
        completion_token_limit: gpt5_or_6 || is("o1") || is("o3") || is("o4"),
        no_stop: gpt5_or_6,
        no_n: model.starts_with("gpt-6.2") || model.starts_with("gpt-6.3"),
        no_penalties: luna,
        no_sampling_while_reasoning: gpt5_or_6,
        reasons_by_default: gpt5_or_6 && !off_by_default,
        reasoning_can_be_off: off_by_default || tools_reject_effort || tools_need_no_reasoning,
        tools_need_no_reasoning,
        tools_reject_effort,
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
    let off = match config {
        Some(config) => !config.enabled,
        None => caps.reasoning_is_opt_in,
    };
    if caps.reasoning_can_be_off && (off || (has_tools && caps.tools_need_no_reasoning)) {
        return Some(ReasoningEffort::None);
    }
    if has_tools && caps.tools_reject_effort {
        return None;
    }
    let config = config.filter(|config| config.enabled)?;
    config.effort.map(effort_param)
}

pub(crate) fn effort_param(effort: ThinkingEffort) -> ReasoningEffort {
    match effort {
        ThinkingEffort::Low => ReasoningEffort::Low,
        ThinkingEffort::Medium => ReasoningEffort::Medium,
        ThinkingEffort::High => ReasoningEffort::High,
        ThinkingEffort::XHigh => ReasoningEffort::Xhigh,
        ThinkingEffort::Max => ReasoningEffort::Max,
    }
}
