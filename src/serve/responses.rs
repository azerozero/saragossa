//! Responses profile for text/functions. The history comes from the client or from a
//! response stored in memory (`store`, `previous_response_id`, voir [`store`]).

use std::io::Write;
use std::sync::Arc;

use serde_json::{json, Value};

use super::error::{ServeError, ServeResult};
use super::flint_output::FlintEvent;
use super::http::{send_json, write_headers};
use super::protocol::{created_now, ChatCompletionChunk, LogprobEntry, ToolCall};
use super::state::{ServeState, ServedCompletion};
use super::streaming::{CompletionSink, CompletionStreamEvent};
use super::tool_output::ToolOutputParser;

mod request;
pub(super) mod store;
#[cfg(test)]
mod tests;
use request::Request;
use store::ResponseStore;

pub(super) fn handle<S: Write>(
    stream: &mut S,
    state: &mut ServeState,
    body: &[u8],
) -> ServeResult<()> {
    let store = state.responses();
    let mut request = Request::parse(body, state.max_tokens_cap(), Some(store.as_ref()))?;
    // Store disabled (`--responses-store-mib 0`): the response says `store: false`.
    request.store &= store.enabled();
    let parser = state.response_output_parser(&request.chat)?;
    let mut response = Response::new(&request);
    let keep = request.store.then_some(request.input_items);
    if request.chat.stream {
        let mut sink = ResponsesSse::new(stream, response, parser);
        sink.keep = keep.map(|items| (store, items));
        let result = state.complete_streaming(request.chat, None, |event| sink.event(event));
        sink.finish(result)
    } else {
        let completion = state.complete(request.chat, None)?;
        response.value["output"] = output(&completion.content, parser, completion.finish_reason);
        // NOTE: all logprobs go to the first text, tool calls included.
        if let Some(logprobs) = &completion.logprobs {
            if let Some(item) = response.value["output"]
                .as_array_mut()
                .and_then(|items| items.iter_mut().find(|item| item["type"] == "message"))
            {
                item["content"][0]["logprobs"] = json!(logprobs);
            }
        }
        response.complete(&completion);
        if let Some(items) = keep {
            response.keep(&store, items);
        }
        send_json(stream, 200, &response.value, completion.metric_headers())
    }
}

/// Store read routes, served outside the engine thread:
/// `GET|DELETE /v1/responses/{id}` and `GET /v1/responses/{id}/input_items`.
/// `None`: path or method unrelated to the store.
pub(super) fn route_stored<S: Write>(
    stream: &mut S,
    store: &ResponseStore,
    method: &str,
    path: &str,
    query: &str,
) -> Option<ServeResult<()>> {
    let rest = path.strip_prefix("/v1/responses/")?;
    let (id, items) = match rest.split_once('/') {
        Some((id, "input_items")) => (id, true),
        Some(_) => return None,
        None => (rest, false),
    };
    if id.is_empty() || !matches!((method, items), ("GET", _) | ("DELETE", false)) {
        return None;
    }
    let not_found = |stream: &mut S| {
        let body = json!({"error":{"message":format!("Response with id '{id}' not found."),
            "type":"invalid_request_error","param":null,"code":null}});
        send_json(stream, 404, &body, Vec::new())
    };
    if method == "DELETE" {
        return Some(if store.delete(id) {
            send_json(
                stream,
                200,
                &json!({"id":id,"object":"response","deleted":true}),
                Vec::new(),
            )
        } else {
            not_found(stream)
        });
    }
    let Some(stored) = store.get(id) else {
        return Some(not_found(stream));
    };
    if !items {
        return Some(send_json(stream, 200, stored.response.as_ref(), Vec::new()));
    }
    Some(match ItemsPage::parse(query) {
        Ok(page) => send_json(stream, 200, &page.list(&stored.input_items), Vec::new()),
        Err(error) => Err(error),
    })
}

/// Pagination of `input_items`: `limit` (1 to 100, default 20), `order`
/// (`desc` by default, as in OpenAI) and `after` cursor.
struct ItemsPage {
    limit: usize,
    ascending: bool,
    after: Option<String>,
}

impl ItemsPage {
    fn parse(query: &str) -> ServeResult<Self> {
        let mut page = Self {
            limit: 20,
            ascending: false,
            after: None,
        };
        for pair in query.split('&').filter(|pair| !pair.is_empty()) {
            let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
            match key {
                "limit" => {
                    page.limit = value
                        .parse()
                        .ok()
                        .filter(|limit| (1..=100).contains(limit))
                        .ok_or(ServeError::InvalidParameter {
                            param: "limit",
                            message: "integer from 1 to 100",
                        })?;
                }
                "order" => {
                    page.ascending = match value {
                        "asc" => true,
                        "desc" => false,
                        _ => {
                            return Err(ServeError::InvalidParameter {
                                param: "order",
                                message: "asc or desc",
                            })
                        }
                    };
                }
                "after" => page.after = Some(value.to_owned()),
                // `include[]` and other display options: no effect here.
                _ => {}
            }
        }
        Ok(page)
    }

    fn list(&self, items: &[Value]) -> Value {
        let mut ordered: Vec<&Value> = items.iter().collect();
        if !self.ascending {
            ordered.reverse();
        }
        let start = self.after.as_deref().map_or(0, |after| {
            ordered
                .iter()
                .position(|item| item["id"] == after)
                .map_or(ordered.len(), |index| index + 1)
        });
        let rest = &ordered[start.min(ordered.len())..];
        let data: Vec<&Value> = rest.iter().take(self.limit).copied().collect();
        json!({"object":"list","data":data,
            "first_id":data.first().map(|item| &item["id"]),
            "last_id":data.last().map(|item| &item["id"]),
            "has_more":rest.len() > data.len()})
    }
}

/// Unique (process counter) and unpredictable identifier: the id of a stored
/// response is enough to read or delete it, so it must not be guessable.
fn identity(prefix: &str) -> String {
    format!(
        "{prefix}_{}_{:032x}",
        ChatCompletionChunk::stream_id(),
        random_u128()
    )
}

/// 128 bits from the operating system's cryptographic random source.
/// NOTE: falls back to SipHash with the process's random keys if the system
/// refuses, so building a response never fails on its identifier.
fn random_u128() -> u128 {
    let mut bytes = [0u8; 16];
    if getrandom::fill(&mut bytes).is_ok() {
        return u128::from_le_bytes(bytes);
    }
    use std::hash::{BuildHasher, Hasher};
    let half = || {
        std::collections::hash_map::RandomState::new()
            .build_hasher()
            .finish()
    };
    (u128::from(half()) << 64) | u128::from(half())
}

fn message(text: &str, status: &str) -> Value {
    json!({"id":identity("msg"),"type":"message","role":"assistant","status":status,
        "content":[part(text)]})
}

fn part(text: &str) -> Value {
    json!({"type":"output_text","text":text,"annotations":[],"logprobs":[]})
}

fn function(call: ToolCall) -> Value {
    json!({"id":identity("fc"),"type":"function_call","status":"completed",
        "call_id":call.id,"name":call.function.name,"arguments":call.function.arguments})
}

fn output(content: &str, parser: Option<ToolOutputParser>, finish_reason: &str) -> Value {
    let mut items = Vec::new();
    let final_status = if finish_reason == "length" {
        "incomplete"
    } else {
        "completed"
    };
    match parser {
        Some(parser) => {
            let mut text = None::<String>;
            for event in parser.parse_events(content) {
                match event {
                    FlintEvent::Reasoning(_) => {}
                    FlintEvent::Content(delta) => text.get_or_insert_default().push_str(&delta),
                    FlintEvent::ToolCall(call) => {
                        if let Some(text) = text.take() {
                            items.push(message(&text, "completed"));
                        }
                        items.push(function(call));
                    }
                }
            }
            if let Some(text) = text {
                items.push(message(&text, final_status));
            }
        }
        None => items.push(message(content, final_status)),
    }
    Value::Array(items)
}

struct Response {
    value: Value,
}

impl Response {
    fn new(request: &Request) -> Self {
        Self {
            value: json!({
                "id":identity("resp"),"object":"response","created_at":created_now(),
                "status":"in_progress","model":request.chat.model,"output":[],"error":null,
                "incomplete_details":null,"usage":null,
                "store":request.store,"background":false,
                "instructions":request.options.get("instructions"),
                "max_output_tokens":request.chat.max_tokens(),
                "temperature":request.chat.temperature.unwrap_or(0.0),
                "top_p":request.chat.top_p.unwrap_or(1.0),
                "parallel_tool_calls":request.chat.parallel_tool_calls(),
                "tool_choice":request.options.get("tool_choice").filter(|v| !v.is_null()).cloned().unwrap_or(json!("auto")),
                "tools":request.options.get("tools").cloned().unwrap_or(json!([])),
                "text":{"format":{"type":"text"}},"truncation":"disabled",
                "metadata":{},"previous_response_id":request.previous_response_id
            }),
        }
    }

    /// Stores the finished response; rejected by the store (larger than
    /// its cap), it announces `store: false`.
    fn keep(&mut self, store: &ResponseStore, items: Vec<Value>) {
        if !store.insert(self.value.clone(), items) {
            self.value["store"] = json!(false);
        }
    }

    fn complete(&mut self, completion: &ServedCompletion) {
        self.value["model"] = json!(completion.model);
        let incomplete = completion.finish_reason == "length";
        self.value["status"] = json!(if incomplete {
            "incomplete"
        } else {
            "completed"
        });
        if incomplete {
            self.value["incomplete_details"] = json!({"reason":"max_output_tokens"});
        }
        let usage = completion.usage;
        self.value["usage"] = json!({
            "input_tokens":usage.prompt_tokens(),
            "input_tokens_details":{"cached_tokens":completion.reused_prefix_tokens,"cache_write_tokens":0},
            "output_tokens":usage.completion_tokens(),
            "output_tokens_details":{"reasoning_tokens":0},
            "total_tokens":usage.prompt_tokens() + usage.completion_tokens()
        });
    }
}

/// Calls are published after full validation by the shared parser: the
/// arguments arrive in a single JSON delta, without exposing an invalid fragment.
struct ResponsesSse<'a, S> {
    stream: &'a mut S,
    response: Response,
    parser: Option<ToolOutputParser>,
    started: bool,
    terminal: bool,
    sequence: u64,
    items: Vec<Value>,
    text_index: Option<usize>,
    /// Logprobs received whose text has not been emitted yet.
    logprobs: Vec<LogprobEntry>,
    /// Store and input context if `store`: the finished response enters it
    /// before the final event, which then carries the effective `store`.
    keep: Option<(Arc<ResponseStore>, Vec<Value>)>,
}

impl<'a, S: Write> ResponsesSse<'a, S> {
    fn new(stream: &'a mut S, response: Response, parser: Option<ToolOutputParser>) -> Self {
        Self {
            stream,
            response,
            parser,
            started: false,
            terminal: false,
            sequence: 0,
            items: Vec::new(),
            text_index: None,
            logprobs: Vec::new(),
            keep: None,
        }
    }

    fn emit(&mut self, kind: &str, mut event: Value) -> ServeResult<()> {
        event["type"] = json!(kind);
        event["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        let data =
            serde_json::to_string(&event).map_err(|e| ServeError::json("Responses event", e))?;
        write!(self.stream, "event: {kind}\ndata: {data}\n\n")
            .map_err(|e| ServeError::io("SSE Responses", e))?;
        self.stream
            .flush()
            .map_err(|e| ServeError::io("flush Responses", e))
    }

    fn text(&mut self, delta: &str) -> ServeResult<()> {
        let index = match self.text_index {
            Some(index) => index,
            None => {
                let index = self.items.len();
                let mut item = message("", "in_progress");
                item["content"] = json!([]);
                self.emit(
                    "response.output_item.added",
                    json!({"output_index":index,"item":item}),
                )?;
                item["content"] = json!([part("")]);
                self.emit(
                    "response.content_part.added",
                    json!({"item_id":item["id"],"output_index":index,
                    "content_index":0,"part":part("")}),
                )?;
                self.items.push(item);
                self.text_index = Some(index);
                index
            }
        };
        if !delta.is_empty() {
            let logprobs = std::mem::take(&mut self.logprobs);
            self.emit(
                "response.output_text.delta",
                json!({"item_id":self.items[index]["id"],
                "output_index":index,"content_index":0,"delta":delta,"logprobs":logprobs}),
            )?;
            if let Value::Array(all) = &mut self.items[index]["content"][0]["logprobs"] {
                all.extend(logprobs.iter().map(|entry| json!(entry)));
            }
            if let Value::String(text) = &mut self.items[index]["content"][0]["text"] {
                text.push_str(delta);
            }
        }
        Ok(())
    }

    fn close_text(&mut self, status: &str) -> ServeResult<()> {
        let Some(index) = self.text_index.take() else {
            return Ok(());
        };
        self.items[index]["status"] = json!(status);
        let item = self.items[index].clone();
        self.emit(
            "response.output_text.done",
            json!({"item_id":item["id"],"output_index":index,
            "content_index":0,"text":item["content"][0]["text"],
            "logprobs":item["content"][0]["logprobs"]}),
        )?;
        self.emit(
            "response.content_part.done",
            json!({"item_id":item["id"],"output_index":index,
            "content_index":0,"part":item["content"][0]}),
        )?;
        self.emit(
            "response.output_item.done",
            json!({"output_index":index,"item":item}),
        )
    }

    fn tool_events(&mut self, events: Vec<FlintEvent>) -> ServeResult<()> {
        for event in events {
            match event {
                // The profile provides neither reasoning output nor a way to resume it.
                FlintEvent::Reasoning(_) => {}
                FlintEvent::Content(delta) => self.text(&delta)?,
                FlintEvent::ToolCall(call) => {
                    self.close_text("completed")?;
                    let index = self.items.len();
                    let item = function(call);
                    let mut added = item.clone();
                    added["arguments"] = json!("");
                    added["status"] = json!("in_progress");
                    self.emit(
                        "response.output_item.added",
                        json!({"output_index":index,"item":added}),
                    )?;
                    self.emit(
                        "response.function_call_arguments.delta",
                        json!({"item_id":item["id"],
                        "output_index":index,"delta":item["arguments"]}),
                    )?;
                    self.emit(
                        "response.function_call_arguments.done",
                        json!({"item_id":item["id"],
                        "output_index":index,"arguments":item["arguments"],"name":item["name"]}),
                    )?;
                    self.emit(
                        "response.output_item.done",
                        json!({"output_index":index,"item":item}),
                    )?;
                    self.items.push(item);
                }
            }
        }
        Ok(())
    }

    fn fail(&mut self, message: &str) -> ServeResult<()> {
        self.fail_with_error(json!({"code":"server_error","message":message}))
    }

    fn fail_with_error(&mut self, error: Value) -> ServeResult<()> {
        if self.terminal {
            return Ok(());
        }
        self.terminal = true;
        self.response.value["status"] = json!("failed");
        self.response.value["error"] = error;
        self.response.value["output"] = json!(self.items);
        self.emit("response.failed", json!({"response":self.response.value}))
    }
}

impl<S: Write> CompletionSink for ResponsesSse<'_, S> {
    fn event(&mut self, event: CompletionStreamEvent<'_>) -> ServeResult<()> {
        if self.terminal {
            return Ok(());
        }
        match event {
            CompletionStreamEvent::Start(start) => {
                self.started = true;
                self.response.value["model"] = json!(start.model);
                write_headers(
                    self.stream,
                    200,
                    "OK",
                    "text/event-stream; charset=utf-8",
                    None,
                    start.metric_headers(),
                )?;
                self.emit("response.created", json!({"response":self.response.value}))?;
                self.emit(
                    "response.in_progress",
                    json!({"response":self.response.value}),
                )
            }
            CompletionStreamEvent::Delta(delta) => match self.parser.as_mut() {
                Some(parser) => {
                    let events = parser.push(delta);
                    self.tool_events(events)
                }
                None => self.text(delta),
            },
            CompletionStreamEvent::TerminalError(error) => self.fail(error.message),
            CompletionStreamEvent::Logprob(entry) => {
                self.logprobs.push(entry.clone());
                Ok(())
            }
        }
    }

    fn finish(&mut self, result: ServeResult<ServedCompletion>) -> ServeResult<()> {
        super::http::finish_sse(self.started, self.write_end(result))
    }
}

impl<S: Write> ResponsesSse<'_, S> {
    fn write_end(&mut self, result: ServeResult<ServedCompletion>) -> ServeResult<()> {
        if self.terminal {
            return Ok(());
        }
        let completion = match result {
            Ok(completion) => completion,
            Err(error @ ServeError::Io { .. }) => return Err(error),
            Err(error) if self.started => {
                return match super::http::thermal_pause_error(&error) {
                    Some(error) => self.fail_with_error(error),
                    None => self.fail(&error.to_string()),
                };
            }
            Err(error) => return Err(error),
        };
        if let Some(parser) = self.parser.as_mut() {
            let events = parser.finish();
            self.tool_events(events)?;
        } else if self.items.is_empty() {
            self.text("")?;
        }
        // Tokens without visible text (stop, end of stream): attached to the text.
        let pending = std::mem::take(&mut self.logprobs);
        if let Some(index) = self.text_index {
            if let Value::Array(all) = &mut self.items[index]["content"][0]["logprobs"] {
                all.extend(pending.iter().map(|entry| json!(entry)));
            }
        }
        self.close_text(if completion.finish_reason == "length" {
            "incomplete"
        } else {
            "completed"
        })?;
        self.response.value["output"] = json!(self.items);
        self.response.complete(&completion);
        if let Some((store, items)) = self.keep.take() {
            self.response.keep(&store, items);
        }
        self.terminal = true;
        let kind = if completion.finish_reason == "length" {
            "response.incomplete"
        } else {
            "response.completed"
        };
        self.emit(kind, json!({"response":self.response.value}))
    }
}
