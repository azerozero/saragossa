//! Local JSON transport for text decisions.
use crate::{cli_error, CliResult};
use saragossa::decision::DecisionModel;
use std::io::Write;

pub(crate) fn run(args: impl Iterator<Item = String>) -> CliResult<()> {
    let mut args = args.peekable();
    if args.peek().is_some_and(|a| a == "--help" || a == "-h") {
        println!("saragossa decide --model-dir DIR [--cpu]\nJSON requests {{state,questions[,tta][,joint]}} on stdin (multi-line or JSON Lines); one response per line.\nTHX-02 and d3-code-readout-v1 formats are detected via decision_config.json; text only, 2048 tokens per sequence, no thinker.\nTHX-02 follows runtime.plan: facets are read together, otherwise one reading per question; tta (default 1, 1 to 8) reads each choice in several option orders (geometric mean); joint=true forces a joint reading of all questions, without tta.");
        return Ok(());
    }
    let mut path = None;
    let mut metal = true;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" => {
                path = Some(
                    args.next()
                        .ok_or_else(|| cli_error("--model-dir needs a path"))?,
                )
            }
            "--cpu" => metal = false,
            _ => return Err(cli_error(format!("unknown decide argument: {arg}"))),
        }
    }
    let path = path.ok_or_else(|| cli_error("--model-dir required"))?;
    let model = DecisionModel::load(path, metal)?;
    let mut output = std::io::stdout().lock();
    let stream = serde_json::Deserializer::from_reader(std::io::stdin().lock())
        .into_iter::<serde_json::Value>();
    for request in stream {
        let result = model.decide(&request?).map_err(|e| e.to_string());
        let response = result.unwrap_or_else(|error| serde_json::json!({"error":error}));
        serde_json::to_writer(&mut output, &response)?;
        writeln!(output)?;
        output.flush()?;
    }
    Ok(())
}
