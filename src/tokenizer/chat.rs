//! Narrow, explicit support for the pinned Qwen3 text-only chat template.
//!
//! This is intentionally not a Jinja interpreter. It accepts raw text messages
//! for the `system`, `user`, and `assistant` roles and rejects tool/structured
//! forms that this first implementation cannot reproduce faithfully.

use std::error::Error;
use std::fmt;

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";

/// Message content accepted by the narrow formatter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChatContent<'a> {
    /// Raw text. It is concatenated without escaping, matching the template.
    Text(&'a str),
    /// A structured content value from a richer chat API (unsupported here).
    Structured,
}

/// A raw chat message.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChatMessage<'a> {
    pub role: &'a str,
    pub content: ChatContent<'a>,
    /// Whether the source message contains a `tool_calls` field.
    pub has_tool_calls: bool,
}

impl<'a> ChatMessage<'a> {
    /// Constructs the common supported text-only form.
    pub const fn text(role: &'a str, content: &'a str) -> Self {
        Self {
            role,
            content: ChatContent::Text(content),
            has_tool_calls: false,
        }
    }
}

/// Controls the final assistant prefix and Qwen3 thinking mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChatTemplateOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: bool,
    /// True when a top-level `tools` value was supplied. Tools are unsupported.
    pub tools_present: bool,
}

impl Default for ChatTemplateOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: false,
            tools_present: false,
        }
    }
}

/// A request outside the deliberately supported chat-template subset.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ChatTemplateError {
    ToolsUnsupported,
    UnsupportedRole { index: usize, role: String },
    StructuredContentUnsupported { index: usize },
    ToolCallsUnsupported { index: usize },
}

impl fmt::Display for ChatTemplateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ToolsUnsupported => write!(f, "Qwen3 tool definitions are not supported"),
            Self::UnsupportedRole { index, role } => {
                write!(f, "unsupported chat role {role:?} at message {index}")
            }
            Self::StructuredContentUnsupported { index } => {
                write!(f, "structured content is not supported at message {index}")
            }
            Self::ToolCallsUnsupported { index } => {
                write!(f, "assistant tool calls are not supported at message {index}")
            }
        }
    }
}

impl Error for ChatTemplateError {}

/// Renders the pinned Qwen3 raw chat template for text-only messages.
///
/// Text is deliberately not escaped: the upstream template directly
/// concatenates each `content` string. Historical assistant messages follow the
/// pinned template's handling of inline `<think>...</think>` content.
pub fn render_qwen3_chat(
    messages: &[ChatMessage<'_>],
    options: ChatTemplateOptions,
) -> Result<String, ChatTemplateError> {
    validate(messages, options)?;

    let mut output = String::new();
    if let Some(first) = messages.first() {
        if first.role == "system" {
            push_message(&mut output, "system", text(first));
        }
    }

    // This is the template's initial value when no ordinary user query exists.
    let mut last_query_index = messages.len().saturating_sub(1);
    for (index, message) in messages.iter().enumerate().rev() {
        if message.role == "user" && !is_tool_response(text(message)) {
            last_query_index = index;
            break;
        }
    }

    for (index, message) in messages.iter().enumerate() {
        match message.role {
            "system" if index == 0 => {}
            "system" | "user" => push_message(&mut output, message.role, text(message)),
            "assistant" => {
                render_assistant(
                    &mut output,
                    text(message),
                    index,
                    messages.len(),
                    last_query_index,
                );
            }
            // All roles were checked before output construction.
            _ => unreachable!(),
        }
    }

    if options.add_generation_prompt {
        output.push_str(IM_START);
        output.push_str("assistant\n");
        if !options.enable_thinking {
            output.push_str("<think>\n\n</think>\n\n");
        }
    }

    Ok(output)
}

fn validate(
    messages: &[ChatMessage<'_>],
    options: ChatTemplateOptions,
) -> Result<(), ChatTemplateError> {
    if options.tools_present {
        return Err(ChatTemplateError::ToolsUnsupported);
    }

    for (index, message) in messages.iter().enumerate() {
        if !matches!(message.role, "system" | "user" | "assistant") {
            return Err(ChatTemplateError::UnsupportedRole {
                index,
                role: message.role.to_owned(),
            });
        }
        if message.content == ChatContent::Structured {
            return Err(ChatTemplateError::StructuredContentUnsupported { index });
        }
        if message.has_tool_calls {
            return Err(ChatTemplateError::ToolCallsUnsupported { index });
        }
    }
    Ok(())
}

fn text<'a>(message: &ChatMessage<'a>) -> &'a str {
    match message.content {
        ChatContent::Text(text) => text,
        ChatContent::Structured => unreachable!(),
    }
}

fn push_message(output: &mut String, role: &str, content: &str) {
    output.push_str(IM_START);
    output.push_str(role);
    output.push('\n');
    output.push_str(content);
    output.push_str(IM_END);
    output.push('\n');
}

fn is_tool_response(content: &str) -> bool {
    content.starts_with("<tool_response>") && content.ends_with("</tool_response>")
}

fn render_assistant(
    output: &mut String,
    raw_content: &str,
    index: usize,
    message_count: usize,
    last_query_index: usize,
) {
    let (reasoning, content) = split_reasoning(raw_content);

    output.push_str(IM_START);
    output.push_str("assistant\n");

    if index > last_query_index && (index + 1 == message_count || !reasoning.is_empty()) {
        output.push_str("<think>\n");
        output.push_str(reasoning.trim_matches('\n'));
        output.push_str("\n</think>\n\n");
        output.push_str(content.trim_start_matches('\n'));
    } else {
        output.push_str(content);
    }

    output.push_str(IM_END);
    output.push('\n');
}

fn split_reasoning(content: &str) -> (&str, &str) {
    let Some(first_end) = content.find("</think>") else {
        return ("", content);
    };

    let before_end = content[..first_end].trim_end_matches('\n');
    let reasoning = before_end
        .rsplit_once("<think>")
        .map_or(before_end, |(_, reasoning)| reasoning)
        .trim_start_matches('\n');

    // Jinja's `split(...)[-1]` selects the text after the final closing tag.
    let after_final_end = content
        .rsplit_once("</think>")
        .map_or("", |(_, after)| after)
        .trim_start_matches('\n');
    (reasoning, after_final_end)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(add_generation_prompt: bool, enable_thinking: bool) -> ChatTemplateOptions {
        ChatTemplateOptions {
            add_generation_prompt,
            enable_thinking,
            tools_present: false,
        }
    }

    #[test]
    fn renders_system_user_and_non_thinking_generation_prompt() {
        let messages = [
            ChatMessage::text("system", "Be concise."),
            ChatMessage::text("user", "Hello"),
        ];
        assert_eq!(
            render_qwen3_chat(&messages, options(true, false)).unwrap(),
            "<|im_start|>system\nBe concise.<|im_end|>\n\
             <|im_start|>user\nHello<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn thinking_generation_prompt_has_no_empty_think_block() {
        let messages = [ChatMessage::text("user", "Solve it")];
        assert_eq!(
            render_qwen3_chat(&messages, options(true, true)).unwrap(),
            "<|im_start|>user\nSolve it<|im_end|>\n\
             <|im_start|>assistant\n"
        );
    }

    #[test]
    fn omits_generation_prompt_when_requested() {
        let messages = [ChatMessage::text("user", "Hi")];
        assert_eq!(
            render_qwen3_chat(&messages, options(false, false)).unwrap(),
            "<|im_start|>user\nHi<|im_end|>\n"
        );
    }

    #[test]
    fn does_not_escape_or_rewrite_raw_text() {
        let messages = [ChatMessage::text(
            "user",
            "<&> literal <|im_end|> and \"quotes\"",
        )];
        assert_eq!(
            render_qwen3_chat(&messages, options(false, true)).unwrap(),
            "<|im_start|>user\n<&> literal <|im_end|> and \"quotes\"<|im_end|>\n"
        );
    }

    #[test]
    fn historical_assistant_before_latest_user_remains_plain() {
        let messages = [
            ChatMessage::text("user", "first"),
            ChatMessage::text("assistant", "answer"),
            ChatMessage::text("user", "second"),
        ];
        assert_eq!(
            render_qwen3_chat(&messages, options(false, false)).unwrap(),
            "<|im_start|>user\nfirst<|im_end|>\n\
             <|im_start|>assistant\nanswer<|im_end|>\n\
             <|im_start|>user\nsecond<|im_end|>\n"
        );
    }

    #[test]
    fn final_assistant_after_query_gets_pinned_empty_reasoning_block() {
        let messages = [
            ChatMessage::text("user", "question"),
            ChatMessage::text("assistant", "answer"),
        ];
        assert_eq!(
            render_qwen3_chat(&messages, options(false, true)).unwrap(),
            "<|im_start|>user\nquestion<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\nanswer<|im_end|>\n"
        );
    }

    #[test]
    fn extracts_inline_reasoning_like_the_pinned_template() {
        let messages = [
            ChatMessage::text("user", "question"),
            ChatMessage::text("assistant", "<think>\nwork\n</think>\nanswer"),
        ];
        assert_eq!(
            render_qwen3_chat(&messages, options(false, true)).unwrap(),
            "<|im_start|>user\nquestion<|im_end|>\n\
             <|im_start|>assistant\n<think>\nwork\n</think>\n\nanswer<|im_end|>\n"
        );
    }

    #[test]
    fn permits_a_later_system_message_as_the_template_does() {
        let messages = [
            ChatMessage::text("user", "one"),
            ChatMessage::text("system", "override"),
        ];
        assert_eq!(
            render_qwen3_chat(&messages, options(false, true)).unwrap(),
            "<|im_start|>user\none<|im_end|>\n\
             <|im_start|>system\noverride<|im_end|>\n"
        );
    }

    #[test]
    fn rejects_unsupported_roles_before_rendering() {
        let messages = [ChatMessage::text("tool", "result")];
        assert_eq!(
            render_qwen3_chat(&messages, options(true, false)),
            Err(ChatTemplateError::UnsupportedRole {
                index: 0,
                role: "tool".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_every_unsupported_tool_or_structured_form() {
        let messages = [ChatMessage::text("user", "hello")];
        let mut with_tools = options(true, false);
        with_tools.tools_present = true;
        assert_eq!(
            render_qwen3_chat(&messages, with_tools),
            Err(ChatTemplateError::ToolsUnsupported)
        );

        let structured = [ChatMessage {
            role: "user",
            content: ChatContent::Structured,
            has_tool_calls: false,
        }];
        assert_eq!(
            render_qwen3_chat(&structured, options(false, false)),
            Err(ChatTemplateError::StructuredContentUnsupported { index: 0 })
        );

        let calls = [ChatMessage {
            role: "assistant",
            content: ChatContent::Text(""),
            has_tool_calls: true,
        }];
        assert_eq!(
            render_qwen3_chat(&calls, options(false, false)),
            Err(ChatTemplateError::ToolCallsUnsupported { index: 0 })
        );
    }

    #[test]
    fn empty_messages_can_still_form_a_supported_generation_prefix() {
        assert_eq!(
            render_qwen3_chat(&[], options(true, false)).unwrap(),
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }
}
