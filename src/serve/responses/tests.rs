use std::time::Duration;

use super::*;
use crate::serve::protocol::{LogprobEntry, Usage};
use crate::serve::streaming::{StreamTerminalError, StreamingCompletionStart};

fn request(extra: Value) -> Request {
    let mut body = json!({"model":"fixture","input":"Bonjour"});
    body.as_object_mut()
        .expect("invariant: objet")
        .extend(extra.as_object().expect("invariant: options").clone());
    Request::parse(
        &serde_json::to_vec(&body).expect("invariant: JSON"),
        512,
        None,
    )
    .expect("invariant: valid request")
}

fn completion(reason: &'static str) -> ServedCompletion {
    ServedCompletion {
        logprobs: None,
        model: "fixture".into(),
        content: "Bonjour 🌍".into(),
        finish_reason: reason,
        matched_stop: None,
        usage: Usage::new(12, 3),
        prompt_tokens: 12,
        reused_prefix_tokens: 4,
        timings: saragossa::decoder::GenerationTimings::default(),
        total: Duration::ZERO,
    }
}

fn start() -> StreamingCompletionStart {
    StreamingCompletionStart {
        model: "fixture".into(),
        prompt_tokens: 12,
        reused_prefix_tokens: 4,
        prefill: Duration::ZERO,
    }
}

fn events(bytes: Vec<u8>) -> Vec<Value> {
    let wire = String::from_utf8(bytes).expect("invariant: UTF-8");
    assert_eq!(wire.matches("HTTP/1.1").count(), 1);
    assert!(!wire.contains("[DONE]"));
    let events: Vec<Value> = wire
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).expect("invariant: JSON event"))
        .collect();
    for (index, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], index);
        assert!(wire.contains(&format!(
            "event: {}\n",
            event["type"].as_str().expect("invariant: type")
        )));
    }
    events
}

#[test]
fn tools_keep_main_sorted_bytes_and_argument_strings_keep_source_order() {
    let expected_tool = r#"{"function":{"description":"D","name":"f","parameters":{"properties":{"a":{"type":"string"},"z":{"type":"integer"}},"type":"object"},"strict":false},"type":"function"}"#;
    let arguments = r#"{"z":2,"a":"é"}"#;
    for parameters in [
        r#"{"type":"object","properties":{"z":{"type":"integer"},"a":{"type":"string"}}}"#,
        r#"{"properties":{"a":{"type":"string"},"z":{"type":"integer"}},"type":"object"}"#,
    ] {
        let parameters: Value = serde_json::from_str(parameters).expect("invariant: valid JSON");
        let req = request(json!({
            "tools":[{"type":"function","name":"f","description":"D","parameters":parameters}],
            "input":[
                {"type":"function_call","call_id":"c","name":"f","arguments":arguments},
                {"type":"function_call_output","call_id":"c","output":"ok"}
            ]
        }));
        assert_eq!(
            req.chat.active_tools().expect("invariant: outils actifs")[0]
                .json
                .as_bytes(),
            expected_tool.as_bytes()
        );
        assert_eq!(
            req.chat.template_messages()[0].tool_calls[0],
            r#"{"function":{"arguments":"{\"z\":2,\"a\":\"é\"}","name":"f"},"id":"c","type":"function"}"#
        );
    }
}

#[test]
fn converts_roles_instructions_and_text_parts() {
    let req = request(json!({"instructions":"règle", "input":[
        {"role":"developer","content":"contrainte"},
        {"role":"system","content":"système"},
        {"role":"user","content":[{"type":"input_text","text":"é"}]},
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"🌍","annotations":[]}]}
    ],"max_output_tokens":7,"temperature":0.5,"top_p":0.8,"store":false}));
    let messages = req.chat.template_messages();
    assert_eq!(messages.len(), 5);
    assert_eq!(messages[0].content.as_deref(), Some("règle"));
    assert_eq!(messages[1].role, "system");
    assert_eq!(messages[4].content.as_deref(), Some("🌍"));
    assert_eq!(req.chat.max_tokens(), 7);
}

#[test]
fn converts_function_history_and_checks_call_ids() {
    let req = request(
        json!({"tools":[{"type":"function","name":"weather","parameters":{"type":"object"},"strict":false}],
        "input":[{"type":"function_call","id":"fc_1","call_id":"call_1","name":"weather","arguments":"{\"city\":\"Paris\"}"},
        {"type":"function_call_output","call_id":"call_1","output":"soleil"}]}),
    );
    let messages = req.chat.template_messages();
    assert_eq!(messages[0].tool_calls.len(), 1);
    assert!(messages[0].tool_calls[0].contains("call_1"));
    assert_eq!(messages[1].role, "tool");
    assert_eq!(
        req.chat.active_tools().expect("invariant: outils")[0].value["function"]["name"],
        "weather"
    );
    for input in [
        json!([{"type":"function_call_output","call_id":"absent","output":"x"}]),
        json!([{"type":"function_call","call_id":"c","name":"f","arguments":"{}"}]),
    ] {
        let bytes =
            serde_json::to_vec(&json!({"model":"fixture","input":input})).expect("invariant: JSON");
        assert!(Request::parse(&bytes, 512, None).is_err());
    }
}

#[test]
fn rejects_unsupported_and_invalid_options_before_loading() {
    for extra in [
        json!({"previous_response_id":"r"}),
        json!({"store":"yes"}),
        json!({"previous_response_id":3}),
        json!({"input":[42, "x", null]}),
        json!({"background":false}),
        json!({"include":["file_search_call.results"]}),
        json!({"include":"message.output_text.logprobs"}),
        json!({"top_logprobs":21}),
        json!({"tools":[{"type":"web_search"}]}),
        json!({"input":[{"role":"user","content":[{"type":"input_image","image_url":"x"}]}]}),
        json!({"tool_choice":"required"}),
        json!({"temperature":3}),
        json!({"max_output_tokens":0}),
        json!({"max_output_tokens":513}),
        json!({"input":[{"role":"bogus","content":"secret"}]}),
        json!({"reasoning":{"effort":"high"}}),
    ] {
        let mut body = json!({"model":"fixture","input":"Bonjour"});
        body.as_object_mut()
            .expect("invariant: objet")
            .extend(extra.as_object().expect("invariant: options").clone());
        assert!(
            Request::parse(
                &serde_json::to_vec(&body).expect("invariant: JSON"),
                512,
                None
            )
            .is_err(),
            "{body}"
        );
    }
}

#[test]
fn non_stream_shape_and_usage() {
    let mut response = Response::new(&request(json!({})));
    response.value["output"] = output("Bonjour 🌍", None, "stop");
    response.complete(&completion("stop"));
    assert_eq!(response.value["object"], "response");
    assert_eq!(response.value["status"], "completed");
    assert_eq!(
        response.value["output"][0]["content"][0]["text"],
        "Bonjour 🌍"
    );
    assert_eq!(response.value["usage"]["total_tokens"], 15);
    assert_eq!(
        response.value["usage"]["input_tokens_details"]["cached_tokens"],
        4
    );
}

#[test]
fn text_sse_order_identity_unicode_and_usage() {
    let mut bytes = Vec::new();
    let mut sink = ResponsesSse::new(&mut bytes, Response::new(&request(json!({}))), None);
    sink.event(CompletionStreamEvent::Start(&start()))
        .expect("invariant: start");
    for delta in ["Bon", "jour ", "🌍"] {
        sink.event(CompletionStreamEvent::Delta(delta))
            .expect("invariant: delta");
    }
    sink.finish(Ok(completion("stop"))).expect("invariant: end");
    let events = events(bytes);
    assert_eq!(
        events
            .iter()
            .map(|v| v["type"].as_str().expect("invariant: type"))
            .collect::<Vec<_>>(),
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed"
        ]
    );
    assert_eq!(events[0]["response"]["id"], events[10]["response"]["id"]);
    assert_eq!(events[4]["item_id"], events[9]["item"]["id"]);
    assert_eq!(events[7]["text"], "Bonjour 🌍");
    assert_eq!(events[10]["response"]["output"][0], events[9]["item"]);
    assert_eq!(events[10]["response"]["usage"]["output_tokens"], 3);
}

#[test]
fn logprobs_from_include_or_top_logprobs_reach_events_and_parts() {
    assert_eq!(request(json!({})).chat.logprobs_top(), None);
    assert_eq!(request(json!({"include":[]})).chat.logprobs_top(), None);
    assert_eq!(
        request(json!({"include":["message.output_text.logprobs"]}))
            .chat
            .logprobs_top(),
        Some(0)
    );
    assert_eq!(
        request(json!({"top_logprobs":3})).chat.logprobs_top(),
        Some(3)
    );
    let entry = |token: &str| LogprobEntry {
        token: token.into(),
        logprob: -0.25,
        bytes: token.as_bytes().to_vec(),
        top_logprobs: Vec::new(),
    };
    let (bon, jour) = (entry("Bon"), entry("jour"));
    let mut bytes = Vec::new();
    let mut sink = ResponsesSse::new(&mut bytes, Response::new(&request(json!({}))), None);
    sink.event(CompletionStreamEvent::Start(&start()))
        .expect("invariant: start");
    sink.event(CompletionStreamEvent::Logprob(&bon))
        .expect("invariant: logprob");
    sink.event(CompletionStreamEvent::Delta("Bon"))
        .expect("invariant: delta");
    sink.event(CompletionStreamEvent::Logprob(&jour))
        .expect("invariant: logprob retenu");
    sink.finish(Ok(completion("stop"))).expect("invariant: end");
    let events = events(bytes);
    let delta = events
        .iter()
        .find(|v| v["type"] == "response.output_text.delta")
        .expect("invariant: delta");
    assert_eq!(delta["logprobs"][0]["token"], "Bon");
    let done = events
        .iter()
        .find(|v| v["type"] == "response.output_text.done")
        .expect("invariant: done");
    assert_eq!(done["logprobs"].as_array().map(Vec::len), Some(2));
    let last = events.last().expect("invariant: completed");
    assert_eq!(
        last["response"]["output"][0]["content"][0]["logprobs"][1]["token"],
        "jour"
    );
}

#[test]
fn function_sse_buffers_fragmented_xml_and_preserves_call_identity() {
    use crate::serve::tool_output::ToolFamily;
    for (family, text) in [
        (ToolFamily::Flint, "<tool_call>weather<arg_key>city</arg_key><arg_value>París 🌍</arg_value></tool_call>"),
        (ToolFamily::Qwen, "<tool_call><function=weather><parameter=city>París 🌍</parameter></function></tool_call>"),
        (ToolFamily::Gemma4, "<|tool_call>call:weather{city:<|\"|>París 🌍<|\"|>}<tool_call|>"),
    ] {
        let tool = json!({"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}});
        let parser = || ToolOutputParser::new(family, vec![tool.clone()], true);
        let non_stream = output(text, Some(parser()), "stop");
        assert_eq!(non_stream.as_array().expect("invariant: output").len(), 1);
        assert_eq!(non_stream[0]["type"], "function_call");
        assert_eq!(non_stream[0]["name"], "weather");
        assert_eq!(non_stream[0]["arguments"], r#"{"city":"París 🌍"}"#);
        let mut bytes = Vec::new();
        let mut sink = ResponsesSse::new(&mut bytes, Response::new(&request(json!({}))), Some(parser()));
        sink.event(CompletionStreamEvent::Start(&start())).expect("invariant: start");
        for ch in text.chars() {
            sink.event(CompletionStreamEvent::Delta(&ch.to_string())).expect("invariant: delta");
        }
        sink.finish(Ok(completion("stop"))).expect("invariant: end");
        let events = events(bytes);
        assert_eq!(events.iter().map(|v| v["type"].as_str().expect("invariant: type")).collect::<Vec<_>>(), [
            "response.created", "response.in_progress", "response.output_item.added",
            "response.function_call_arguments.delta", "response.function_call_arguments.done",
            "response.output_item.done", "response.completed"
        ]);
        assert_eq!(events[2]["item"]["arguments"], "");
        assert_eq!(events[3]["delta"], non_stream[0]["arguments"]);
        assert_eq!(events[3]["delta"], events[4]["arguments"]);
        assert_eq!(events[2]["item"]["call_id"], events[5]["item"]["call_id"]);
        assert_eq!(events[6]["response"]["output"][0], events[5]["item"]);
    }
}

#[test]
fn thermal_pause_is_retryable_before_and_after_stream_start() {
    for started in [false, true] {
        let mut bytes = Vec::new();
        let mut sink = ResponsesSse::new(&mut bytes, Response::new(&request(json!({}))), None);
        if started {
            sink.event(CompletionStreamEvent::Start(&start()))
                .expect("invariant: start");
        }
        let outcome = sink.finish(Err(saragossa::InferError::ThermalPaused.into()));
        drop(sink);
        if started {
            outcome.expect("invariant: error reported in SSE");
            let events = events(bytes);
            let last = events.last().expect("invariant: terminal event");
            assert_eq!(last["type"], "response.failed");
            assert_eq!(last["response"]["error"]["code"], "thermal_paused");
            assert_eq!(last["response"]["error"]["status"], 503);
            assert_eq!(last["response"]["error"]["retry_after"], 30);
        } else {
            assert!(super::super::http::reply_on_error(&mut bytes, outcome).is_err());
            let wire = String::from_utf8(bytes).expect("invariant: UTF-8");
            assert!(wire.starts_with("HTTP/1.1 503 Service Unavailable\r\n"));
            assert!(wire.contains("\r\nRetry-After: 30\r\n"));
            assert_eq!(wire.matches("HTTP/1.1").count(), 1);
        }
    }
}

#[test]
fn disconnect_after_headers_never_requests_another_http_response() -> crate::CliResult<()> {
    for result in [Ok(completion("stop")), Err(ServeError::memory("full"))] {
        let mut bytes = [0; 4096];
        let mut writer = &mut bytes[..];
        let mut sink = ResponsesSse::new(&mut writer, Response::new(&request(json!({}))), None);
        sink.event(CompletionStreamEvent::Start(&start()))?;
        *sink.stream = &mut [];
        sink.finish(result)?;
    }
    Ok(())
}

#[test]
fn terminal_failure_is_once_and_prestart_error_stays_http() {
    let mut bytes = Vec::new();
    let mut sink = ResponsesSse::new(&mut bytes, Response::new(&request(json!({}))), None);
    assert!(sink
        .finish(Err(ServeError::Http("fixture".into())))
        .is_err());
    assert!(!sink.started);
    sink.event(CompletionStreamEvent::Start(&start()))
        .expect("invariant: start");
    sink.event(CompletionStreamEvent::TerminalError(&StreamTerminalError {
        message: "fixture",
        error_type: "server_error",
    }))
    .expect("invariant: erreur");
    sink.finish(Err(ServeError::Http("fixture".into())))
        .expect("invariant: already finished");
    let events = events(bytes);
    assert_eq!(events.len(), 3);
    assert_eq!(events[2]["type"], "response.failed");
    assert_eq!(events[2]["response"]["status"], "failed");
}

#[test]
fn length_uses_official_incomplete_event() {
    let mut bytes = Vec::new();
    let mut sink = ResponsesSse::new(&mut bytes, Response::new(&request(json!({}))), None);
    sink.event(CompletionStreamEvent::Start(&start()))
        .expect("invariant: start");
    sink.finish(Ok(completion("length")))
        .expect("invariant: end");
    let events = events(bytes);
    let last = events.last().expect("invariant: terminal");
    assert_eq!(last["type"], "response.incomplete");
    assert_eq!(
        last["response"]["incomplete_details"]["reason"],
        "max_output_tokens"
    );
}

#[test]
fn reorders_parallel_results_by_call_id_for_positional_template() {
    let req = request(json!({"input":[
        {"type":"function_call","call_id":"a","name":"first","arguments":"{}"},
        {"type":"function_call","call_id":"b","name":"second","arguments":"{}"},
        {"type":"function_call_output","call_id":"b","output":"second result"},
        {"type":"function_call_output","call_id":"a","output":"first result"},
        {"role":"user","content":"Continue"}
    ]}));
    let messages = req.chat.template_messages();
    assert_eq!(messages[0].tool_calls.len(), 2);
    assert_eq!(messages[1].tool_call_id.as_deref(), Some("a"));
    assert_eq!(messages[2].tool_call_id.as_deref(), Some("b"));
    let rendered =
        saragossa::chat_template::render_gemma4_chat_with_tools(&messages, &[], true, false);
    assert!(rendered.contains("response:first{"));
    assert!(rendered.contains("response:second{"));
    assert!(!rendered.contains("response:unknown{"));
    assert_eq!(messages[1].content.as_deref(), Some("first result"));
    assert_eq!(messages[2].content.as_deref(), Some("second result"));
}

#[test]
fn tools_are_explicitly_non_strict_in_every_response() {
    let req = request(json!({"tools":[
        {"type":"function","name":"implicit"},
        {"type":"function","name":"explicit","strict":false},
        {"type":"function","name":"nullable","strict":null}
    ]}));
    let response = Response::new(&req);
    for tool in response.value["tools"]
        .as_array()
        .expect("invariant: outils")
    {
        assert_eq!(tool["strict"], false);
    }
    for tool in req.chat.active_tools().expect("invariant: outils") {
        assert_eq!(tool.value["function"]["strict"], false);
    }
    let mut bytes = Vec::new();
    let mut sink = ResponsesSse::new(&mut bytes, response, None);
    sink.event(CompletionStreamEvent::Start(&start()))
        .expect("invariant: start");
    sink.finish(Ok(completion("stop"))).expect("invariant: end");
    for event in events(bytes)
        .iter()
        .filter(|event| event.get("response").is_some())
    {
        for tool in event["response"]["tools"]
            .as_array()
            .expect("invariant: outils")
        {
            assert_eq!(tool["strict"], false);
        }
    }
}

#[test]
fn strict_tools_return_http_501_with_indexed_parameter() {
    let body = json!({"model":"fixture","input":"Bonjour","tools":[
        {"type":"function","name":"ordinary"},
        {"type":"function","name":"strict","strict":true}
    ]});
    let error = Request::parse(
        &serde_json::to_vec(&body).expect("invariant: JSON"),
        512,
        None,
    )
    .err()
    .expect("invariant: refus strict");
    // The replication path must also keep the structured parameter.
    for error in [error.replicate(), error] {
        let mut bytes = Vec::new();
        assert!(super::super::http::reply_on_error(&mut bytes, Err(error)).is_err());
        let wire = String::from_utf8(bytes).expect("invariant: UTF-8");
        assert!(wire.starts_with("HTTP/1.1 501 "));
        let (_, body) = wire.split_once("\r\n\r\n").expect("invariant: HTTP body");
        let body: Value = serde_json::from_str(body).expect("invariant: JSON");
        assert_eq!(body["error"]["param"], "tools[1].strict");
        assert!(body["error"]["message"]
            .as_str()
            .expect("invariant: message")
            .contains("constrained argument generation"));
    }
}

fn tool_fixtures() -> [(crate::serve::tool_output::ToolFamily, &'static str); 3] {
    use crate::serve::tool_output::ToolFamily;
    [
        (
            ToolFamily::Flint,
            "<tool_call>weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
        ),
        (
            ToolFamily::Qwen,
            "<tool_call><function=weather><parameter=city>Paris</parameter></function></tool_call>",
        ),
        (
            ToolFamily::Gemma4,
            "<|tool_call>call:weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
        ),
    ]
}

fn fixture_parser(family: crate::serve::tool_output::ToolFamily) -> ToolOutputParser {
    ToolOutputParser::new(
        family,
        vec![json!({"type":"function","function":{
            "name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}
        }})],
        true,
    )
}

fn streamed_output(
    content: &str,
    family: crate::serve::tool_output::ToolFamily,
    reason: &'static str,
) -> Vec<Value> {
    let mut bytes = Vec::new();
    let mut sink = ResponsesSse::new(
        &mut bytes,
        Response::new(&request(json!({}))),
        Some(fixture_parser(family)),
    );
    sink.event(CompletionStreamEvent::Start(&start()))
        .expect("invariant: start");
    for ch in content.chars() {
        sink.event(CompletionStreamEvent::Delta(&ch.to_string()))
            .expect("invariant: delta");
    }
    sink.finish(Ok(completion(reason))).expect("invariant: end");
    events(bytes)
}

fn without_ids(mut items: Value) -> Value {
    for item in items.as_array_mut().expect("invariant: output") {
        let object = item.as_object_mut().expect("invariant: item");
        object.remove("id");
        object.remove("call_id");
    }
    items
}

#[test]
fn json_and_sse_keep_interleaved_output_order_and_closed_statuses() {
    for (family, call) in tool_fixtures() {
        let second_call = call.replace("Paris", "Lyon");
        for text in [
            format!("Avant 🌍{call}Après{second_call}Fin"),
            format!("Avant{call}"),
            format!("{call}Après"),
            "Text only".into(),
            String::new(),
        ] {
            for reason in ["stop", "length"] {
                let events = streamed_output(&text, family, reason);
                let terminal = &events.last().expect("invariant: terminal")["response"];
                let mut response = Response::new(&request(json!({})));
                response.value["output"] = output(&text, Some(fixture_parser(family)), reason);
                response.complete(&completion(reason));
                assert_eq!(
                    without_ids(response.value["output"].clone()),
                    without_ids(terminal["output"].clone()),
                    "{family:?}, {text}, {reason}"
                );
                for event in events
                    .iter()
                    .filter(|e| e["type"] == "response.output_item.done")
                {
                    let index = event["output_index"].as_u64().expect("invariant: index") as usize;
                    assert_eq!(event["item"], terminal["output"][index]);
                }
                let items = terminal["output"].as_array().expect("invariant: items");
                for (index, item) in items.iter().enumerate() {
                    let incomplete =
                        reason == "length" && index + 1 == items.len() && item["type"] == "message";
                    assert_eq!(
                        item["status"],
                        if incomplete {
                            "incomplete"
                        } else {
                            "completed"
                        }
                    );
                }
                if text.starts_with("Avant 🌍")
                    && family != crate::serve::tool_output::ToolFamily::Flint
                {
                    assert_eq!(items.len(), 5);
                    assert_eq!(items[0]["content"][0]["text"], "Avant 🌍");
                    assert_eq!(items[1]["type"], "function_call");
                    assert_eq!(items[2]["content"][0]["text"], "Après");
                    assert_eq!(items[3]["type"], "function_call");
                    assert_eq!(items[4]["content"][0]["text"], "Fin");
                }
            }
        }
    }
    assert_eq!(output("Texte", None, "length")[0]["status"], "incomplete");
}

#[test]
fn complete_sse_history_replays_with_assistant_text_and_call_ids() {
    use saragossa::chat_template::{
        render_flint_chat, render_gemma4_chat_with_tools, render_qwen_chatml_with_tools,
        AssistantBlock,
    };
    for (family, call) in tool_fixtures()
        .into_iter()
        .filter(|(family, _)| *family != crate::serve::tool_output::ToolFamily::Flint)
    {
        let second_call = call.replace("Paris", "Lyon");
        let events = streamed_output(
            &format!("Avant{call}Milieu{second_call}Après"),
            family,
            "stop",
        );
        let output = events.last().expect("invariant: terminal")["response"]["output"]
            .as_array()
            .expect("invariant: output");
        let mut input = vec![json!({"role":"user","content":"Météo ?"})];
        input.extend(output.iter().cloned());
        // The client replays all SSE items, then returns the results in reverse order.
        input.push(json!({"type":"function_call_output","call_id":output[3]["call_id"],"output":"second résultat"}));
        input.push(json!({"type":"function_call_output","call_id":output[1]["call_id"],"output":"premier résultat"}));
        let req = request(json!({"input":input}));
        let messages = req.chat.template_messages();
        assert_eq!(messages.len(), 4);
        assert_eq!(
            messages[1].assistant_blocks,
            Some(vec![
                AssistantBlock::Text("Avant".into()),
                AssistantBlock::ToolCall(0),
                AssistantBlock::Text("Milieu".into()),
                AssistantBlock::ToolCall(1),
                AssistantBlock::Text("Après".into())
            ])
        );
        assert_eq!(
            messages[2].tool_call_id.as_deref(),
            output[1]["call_id"].as_str()
        );
        assert_eq!(
            messages[3].tool_call_id.as_deref(),
            output[3]["call_id"].as_str()
        );
        for rendered in [
            render_flint_chat(&messages, &[], true),
            render_qwen_chatml_with_tools(&messages, &[], true, false),
            render_gemma4_chat_with_tools(&messages, &[], true, false),
        ] {
            let positions: Vec<_> = [
                "Avant",
                "weather",
                "Milieu",
                "weather",
                "Après",
                "premier résultat",
                "second résultat",
            ]
            .iter()
            .scan(0, |offset, needle| {
                let found = rendered[*offset..]
                    .find(needle)
                    .expect("invariant: block rendered in order");
                *offset += found + needle.len();
                Some(*offset)
            })
            .collect();
            assert_eq!(positions.len(), 7);
            assert!(!rendered.contains("response:unknown{"));
        }
    }
}

#[test]
fn intermediate_assistant_keeps_history_validation() {
    let call = json!({"type":"function_call","call_id":"c","name":"weather","arguments":"{}"});
    let assistant = json!({"role":"assistant","content":"En attente"});
    let result = json!({"type":"function_call_output","call_id":"c","output":"soleil"});
    for input in [
        json!([call, assistant]),
        json!([call, assistant, {"role":"user","content":"suite"}, result]),
        json!([call, assistant, {"type":"function_call_output","call_id":"other","output":"x"}]),
        json!([call, assistant, result, result]),
        json!([call, assistant, call, result]),
    ] {
        let body =
            serde_json::to_vec(&json!({"model":"fixture","input":input})).expect("invariant: JSON");
        assert!(Request::parse(&body, 512, None).is_err());
    }
}

#[test]
fn previous_response_id_chains_stored_inputs_outputs_and_function_results() {
    let store = ResponseStore::default();
    let mut previous: Option<String> = None;
    let mut call_id = Value::Null;
    // Turn 1: text; turn 2: tool call; turn 3: tool result.
    for (input, content, parser) in [
        (json!("Bonjour"), "Salut", None),
        (
            json!("Météo ?"),
            tool_fixtures()[1].1,
            Some(fixture_parser(tool_fixtures()[1].0)),
        ),
        (
            json!([{"type":"function_call_output","call_id":null,"output":"beau"}]),
            "Il fait beau",
            None,
        ),
    ] {
        let mut body = json!({"model":"fixture","input":input,"instructions":"bref"});
        if let Some(id) = &previous {
            body["previous_response_id"] = json!(id);
        }
        if body["input"].is_array() {
            body["input"][0]["call_id"] = call_id.clone();
        }
        let bytes = serde_json::to_vec(&body).expect("invariant: JSON");
        let request = Request::parse(&bytes, 512, Some(&store)).expect("invariant: valid turn");
        let messages = request.chat.template_messages();
        assert_eq!(
            messages[0].content.as_deref(),
            Some("bref"),
            "instructions of the turn alone"
        );
        assert_eq!(messages.iter().filter(|m| m.role == "system").count(), 1);
        assert!(request
            .input_items
            .iter()
            .all(|item| item["id"].is_string()));
        let mut response = Response::new(&request);
        assert_eq!(response.value["store"], true);
        assert_eq!(response.value["previous_response_id"], json!(previous));
        response.value["output"] = output(content, parser, "stop");
        response.complete(&completion("stop"));
        if let Some(call) = response.value["output"]
            .as_array()
            .and_then(|items| items.iter().find(|item| item["type"] == "function_call"))
        {
            call_id = call["call_id"].clone();
        }
        previous = response.value["id"].as_str().map(str::to_owned);
        assert!(store.insert(response.value, request.input_items));
    }
    let last = store
        .get(previous.as_deref().unwrap_or_default())
        .expect("invariant: stored");
    let kinds: Vec<_> = last
        .history()
        .iter()
        .map(|item| item["type"].as_str().unwrap_or_default().to_owned())
        .collect();
    assert_eq!(
        kinds,
        [
            "message",
            "message",
            "message",
            "function_call",
            "function_call_output",
            "message"
        ]
    );
    let unknown = serde_json::to_vec(
        &json!({"model":"fixture","input":"x","previous_response_id":"resp_absent"}),
    )
    .expect("invariant: JSON");
    assert!(matches!(
        Request::parse(&unknown, 512, Some(&store)),
        Err(ServeError::InvalidParameter {
            param: "previous_response_id",
            ..
        })
    ));
}

#[test]
fn stored_routes_get_delete_and_page_input_items() {
    let store = ResponseStore::default();
    let request = request(json!({"input":[
        {"role":"user","content":"a"},{"role":"assistant","content":"b"},{"role":"user","content":"c"}
    ]}));
    let mut response = Response::new(&request);
    response.complete(&completion("stop"));
    let id = response.value["id"]
        .as_str()
        .expect("invariant: id")
        .to_owned();
    assert!(store.insert(response.value, request.input_items));
    let call = |method: &str, path: &str, query: &str| {
        let mut wire = Vec::new();
        route_stored(&mut wire, &store, method, path, query).map(|result| {
            assert!(result.is_ok());
            let wire = String::from_utf8(wire).expect("invariant: UTF-8");
            let (head, body) = wire.split_once("\r\n\r\n").expect("invariant: HTTP");
            let status = head.split(' ').nth(1).unwrap_or_default().to_owned();
            let body: Value = serde_json::from_str(body).expect("invariant: JSON");
            (status, body)
        })
    };
    let path = format!("/v1/responses/{id}");
    let items = format!("{path}/input_items");
    let (status, body) = call("GET", &path, "").expect("invariant: routed");
    assert_eq!((status.as_str(), &body["id"]), ("200", &json!(id)));
    let (_, page) = call("GET", &items, "limit=2").expect("invariant: routed");
    assert_eq!(page["object"], "list");
    assert_eq!(
        page["data"][0]["content"][0]["text"], "c",
        "desc by default"
    );
    assert_eq!(page["data"][1]["content"][0]["type"], "output_text");
    assert_eq!(page["has_more"], true);
    let after = page["last_id"].as_str().unwrap_or_default().to_owned();
    let (_, rest) = call("GET", &items, &format!("after={after}")).expect("invariant: routed");
    assert_eq!(rest["data"][0]["content"][0]["text"], "a");
    assert_eq!(rest["has_more"], false);
    let (_, asc) = call("GET", &items, "order=asc&limit=1").expect("invariant: routed");
    assert_eq!(asc["data"][0]["content"][0]["text"], "a");
    assert!(matches!(
        route_stored(&mut Vec::new(), &store, "GET", &items, "limit=0"),
        Some(Err(ServeError::InvalidParameter { param: "limit", .. }))
    ));
    assert!(call("POST", &path, "").is_none(), "POST left to the engine");
    assert!(call("DELETE", &items, "").is_none());
    let (status, deleted) = call("DELETE", &path, "").expect("invariant: routed");
    assert_eq!(
        (status.as_str(), &deleted["deleted"]),
        ("200", &json!(true))
    );
    for method in ["GET", "DELETE"] {
        let (status, missing) = call(method, &path, "").expect("invariant: routed");
        assert_eq!(status, "404");
        assert_eq!(missing["error"]["type"], "invalid_request_error");
    }
}

#[test]
fn refused_storage_reports_store_false_in_json_and_final_event() {
    for (cap, stored) in [(1 << 20, true), (16, false)] {
        let store = Arc::new(ResponseStore::new(cap));
        let req = request(json!({}));
        let mut response = Response::new(&req);
        assert_eq!(response.value["store"], true, "announced before the end");
        response.complete(&completion("stop"));
        response.keep(&store, req.input_items.clone());
        assert_eq!(response.value["store"], stored, "JSON, plafond {cap}");
        let id = response.value["id"].as_str().unwrap_or_default().to_owned();
        assert_eq!(store.get(&id).is_some(), stored);

        let mut bytes = Vec::new();
        let mut sink = ResponsesSse::new(&mut bytes, Response::new(&req), None);
        sink.keep = Some((Arc::clone(&store), req.input_items));
        sink.event(CompletionStreamEvent::Start(&start()))
            .expect("invariant: start");
        sink.finish(Ok(completion("stop"))).expect("invariant: end");
        let events = events(bytes);
        let last = events.last().expect("invariant: final event");
        assert_eq!(last["type"], "response.completed");
        assert_eq!(last["response"]["store"], stored, "SSE, plafond {cap}");
        let id = last["response"]["id"].as_str().unwrap_or_default();
        assert_eq!(store.get(id).is_some(), stored);
    }
}

#[test]
fn identities_are_unique_and_unpredictable() {
    let ids: Vec<String> = (0..64).map(|_| identity("resp")).collect();
    let suffixes: std::collections::HashSet<&str> =
        ids.iter().filter_map(|id| id.rsplit('_').next()).collect();
    assert_eq!(suffixes.len(), ids.len(), "distinct random suffix");
    for suffix in suffixes {
        assert_eq!(suffix.len(), 32);
        assert!(suffix.bytes().all(|b| b.is_ascii_hexdigit()));
    }
}
