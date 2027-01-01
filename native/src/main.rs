use atelier_engines_native::backends::{BackendController, BackendId, InferenceEvent};
use atelier_engines_native::scheduler::{
    Engine, Event, Invocation, ModelAsset, Processor, StopToken,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::error::Error;
use std::io::{self, BufReader};
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RunFile {
    assets: Vec<ModelAsset>,
    model: String,
    processor: Processor,
    #[serde(default)]
    session: bool,
    invocations: Vec<Invocation>,
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &str) -> Result<T, Box<dyn Error>> {
    Ok(serde_json::from_reader(BufReader::new(
        std::fs::File::open(path)?,
    ))?)
}

fn print_json(value: &impl Serialize) -> Result<(), Box<dyn Error>> {
    println!("{}", serde_json::to_string(value)?);
    Ok(())
}

fn print_event(event: Event<'_>) {
    let value = match event {
        Event::Loaded(unit) => json!({"event": "loaded", "unit": unit}),
        Event::Unloaded(unit) => json!({"event": "unloaded", "unit": unit}),
        Event::Inference { step, event } => match event {
            InferenceEvent::Tokens { generated, limit } => {
                json!({"event": "tokens", "step": step, "generated": generated, "limit": limit})
            }
            InferenceEvent::Percent(progress) => {
                json!({"event": "percent", "step": step, "progress": progress})
            }
            InferenceEvent::Bytes(bytes) => json!({"event": "bytes", "step": step, "data": bytes}),
        },
    };
    // Vendor runtimes can write diagnostic messages to stdout.
    eprintln!("{value}");
}

fn run_command(args: &[String]) -> Result<(), Box<dyn Error>> {
    match args {
        [command, runtime] if command == "catalog" => {
            print_json(&BackendController::new(Path::new(runtime)).catalog_json())
        }
        [command, runtime, backend] if command == "hardware" => {
            let engine = Engine::new(BackendController::new(Path::new(runtime)));
            let backend: BackendId = backend.parse().map_err(io::Error::other)?;
            print_json(&engine.hardware(backend)?)
        }
        [command, runtime, asset] if command == "describe" => {
            let mut engine = Engine::new(BackendController::new(Path::new(runtime)));
            let asset: ModelAsset = read_json(asset)?;
            let model = asset.plan.model_id.clone();
            engine.register(asset)?;
            print_json(&engine.describe(&model)?)
        }
        [command, runtime, file] if command == "run" => {
            let mut engine = Engine::new(BackendController::new(Path::new(runtime)));
            let run: RunFile = read_json(file)?;
            for asset in run.assets {
                engine.register(asset)?;
            }
            let lease = run.session.then(|| engine.open_session(&run.model, run.processor)).transpose()?;
            for invocation in run.invocations {
                let stop = StopToken::default();
                let result = match &lease {
                    Some(lease) => lease.run(&invocation, &stop, print_event)?,
                    None => engine.run(&run.model, run.processor, &invocation, &stop, print_event)?,
                };
                print_json(&json!({"result": result}))?;
            }
            Ok(())
        }
        _ => Err(io::Error::other(
            "usage: atelier-engines-native <catalog RUNTIME | hardware RUNTIME BACKEND | describe RUNTIME ASSET.json | run RUNTIME RUN.json>",
        ).into()),
    }
}

fn main() -> std::process::ExitCode {
    match run_command(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            std::process::ExitCode::FAILURE
        }
    }
}
