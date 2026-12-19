//! A shared boundary is derived from structured inputs, never a delimiter
//! search, a client token count or the common part of two conversations.
use super::*;
use saragossa::decoder::PrefixDiskSession;

#[cfg(test)]
mod mtp_tests;
#[cfg(test)]
mod tests;

impl LoadedModel {
    pub(super) fn disk_session(
        &self,
        request: &ChatCompletionRequest,
        tokens: &[usize],
        session: Option<&str>,
        use_mtp: bool,
    ) -> ServeResult<PrefixDiskSession> {
        if !PrefixDiskSession::sharing() {
            return Ok(PrefixDiskSession::enter(session));
        }
        let Some(boundary) = self.shared_prefix_len(request, tokens, use_mtp)? else {
            return Ok(PrefixDiskSession::enter(session));
        };
        Ok(PrefixDiskSession::enter_with_prefix(
            session,
            &tokens[..boundary],
        ))
    }

    fn shared_prefix_len(
        &self,
        request: &ChatCompletionRequest,
        tokens: &[usize],
        use_mtp: bool,
    ) -> ServeResult<Option<usize>> {
        let assets = &self.llm.assets;
        let decoder = &self.llm.decoder;
        let resident = decoder.prefix_extend_as_cheap_as_cold(tokens.len());
        // MTP and DFlash must extend through the same resident path as cold
        // prefill. AR retains its existing break-even rule for row extension.
        if (use_mtp && !resident) || !prefix_blocks_usable(assets.config.is_flint(), resident) {
            return Ok(None);
        }
        let block = self.prefix_cache.block_tokens();
        let tail = match decoder.prefix_resume_align().filter(|_| resident) {
            Some((align, tail)) if block.is_multiple_of(align) && block >= tail => tail,
            Some(_) => return Ok(None),
            None => 0,
        };
        let Some(rendered) = render_preamble(assets, request)? else {
            return Ok(None);
        };
        // NOTE: re-tokenize the preamble once per shared request. Revisit
        // only if profiling justifies caching a second tokenization.
        let preamble = encode_full_rendered_prompt(&assets.config, &assets.tokenizer, &rendered)?;
        // Tokenization can merge across the join. Fail closed even if the
        // differing token would have fallen outside the last complete block.
        if !tokens.starts_with(&preamble) {
            return Ok(None);
        }
        Ok(shared_block_len(preamble.len(), tokens.len(), block, tail))
    }
}

fn shared_block_len(preamble: usize, prompt: usize, block: usize, tail: usize) -> Option<usize> {
    let length = preamble.min(prompt.saturating_sub(tail)) / block * block;
    (length > 0 && preamble < prompt).then_some(length)
}

/// Only split where an eligible shared block adds to the current RAM hit.
pub(super) fn block_split(
    shared: Option<usize>,
    minimum: usize,
    full_blocks: usize,
) -> Option<usize> {
    shared.filter(|&boundary| boundary > minimum && boundary <= full_blocks)
}

fn render_preamble(
    assets: &ModelAssets,
    request: &ChatCompletionRequest,
) -> ServeResult<Option<String>> {
    let system: Vec<_> = request
        .messages
        .iter()
        .take_while(|message| message.role == "system")
        .map(|message| saragossa::ChatTemplateMessage::new("system", message.content_text()))
        .collect();
    let tools: Vec<_> = request
        .active_tools()?
        .iter()
        .map(|tool| tool.json.clone())
        .collect();
    if system.is_empty() && tools.is_empty() {
        return Ok(None);
    }
    let config = &assets.config;
    let rendered = if config.is_flint() {
        render_flint_chat(&system, &tools, false)
    } else if config.is_gemma4() {
        saragossa::chat_template::render_gemma4_chat_with_tools(&system, &tools, false, false)
    } else if config.model_type.starts_with("qwen") {
        saragossa::chat_template::render_qwen_chatml_profile(
            &system,
            &tools,
            false,
            false,
            assets.tokenizer.qwen_profile()?,
        )
    } else {
        // Other templates can fold the instructions into the first user turn.
        return Ok(None);
    };
    Ok(Some(rendered))
}
