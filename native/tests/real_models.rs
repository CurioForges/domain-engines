use atelier_engines_native::backends::{
    discover_model_plan, BackendController, BackendId, ControlError, InferenceEvent,
    ModelDiscoveryRequest,
};
use atelier_engines_native::scheduler::{
    Engine, Event, Invocation, ModelAsset, Processor, StopToken,
};
use serde_json::{json, Value};
use std::env;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn bundle() -> PathBuf {
    env::var_os("ATELIER_NATIVE_FIXTURES")
        .expect("set ATELIER_NATIVE_FIXTURES")
        .into()
}

fn controller() -> BackendController {
    let runtime = env::var_os("ATELIER_NATIVE_RUNTIME").expect("set ATELIER_NATIVE_RUNTIME");
    BackendController::new(PathBuf::from(runtime))
}

fn asset(id: &str, backend: BackendId, config: Value, request: Value) -> ModelAsset {
    serde_json::from_value(json!({
        "plan": {
            "model_id": id,
            "backend": backend,
            "units": [{"id": "weights", "native_config": config}],
            "steps": [{"id": "infer", "action": "infer", "unit": "weights", "native_input": request}]
        },
        "processors": ["native_inference"],
        "retain_units": ["weights"]
    })).unwrap()
}

fn llama(path: &Path) -> ModelAsset {
    asset(
        "gemma",
        BackendId::Llama,
        json!({
            "model_path": path.join("models/gemma-3-270m-it-Q8_0.gguf"),
            "ctx_size": 512, "threads": 6, "type_k": "f32", "type_v": "f32", "load_mode": "mmap"
        }),
        json!({
            "prompt": "<start_of_turn>user\nWhat is 2 + 2? Reply with only the number.<end_of_turn>\n<start_of_turn>model\n",
            "max_tokens": 16
        }),
    )
}

fn stream() -> Invocation {
    serde_json::from_value(json!({"delivery": "stream"})).unwrap()
}

#[test]
#[ignore = "requires all six rebuilt CPU bridges"]
fn native_contracts_describe_the_loaded_bridges() {
    let controller = controller();
    let expected = [
        (BackendId::Llama, "prompt", "string", true),
        (BackendId::Whisper, "audio_path", "string", true),
        (BackendId::Audio, "audio_path", "string", false),
        (BackendId::Diffusion, "prompt", "string", false),
        (BackendId::Vision, "image_path", "string", false),
        (BackendId::Onnx, "shape", "array", false),
    ];
    for (backend, field, kind, controlled) in expected {
        let descriptor = controller.descriptor(backend).unwrap();
        assert_eq!(descriptor.inference.stream, controlled);
        assert_eq!(descriptor.inference.progress, controlled);
        assert_eq!(descriptor.inference.cooperative_stop, controlled);
        assert_eq!(descriptor.automatic_placement, backend == BackendId::Llama);
        assert_eq!(descriptor.device_inventory, backend == BackendId::Llama);
        let parameters = descriptor.native_parameters;
        assert_eq!(parameters["load"]["model_path"]["required"], true);
        assert_eq!(
            parameters["infer"][field],
            json!({"type": kind, "required": true})
        );
        if backend == BackendId::Diffusion {
            assert_eq!(parameters["infer_dgl"]["dgl_script"]["required"], true);
        }
    }
}

#[test]
#[ignore = "requires rebuilt llama bridge and Gemma GGUF"]
fn llama_delivery_stop_and_invalidation() {
    let controller = controller();
    let mut engine = Engine::new(controller);
    engine.register(llama(&bundle())).unwrap();
    let model = "gemma";
    let processor = Processor::NativeInference;
    let mut tokens = Vec::new();
    let ordinary = engine
        .run(
            model,
            processor,
            &Invocation::default(),
            &StopToken::default(),
            |event| {
                if let Event::Inference { event, .. } = event {
                    match event {
                        InferenceEvent::Tokens { generated, .. } => tokens.push(generated),
                        InferenceEvent::Bytes(_) => panic!("single delivery emitted a chunk"),
                        _ => {}
                    }
                }
            },
        )
        .unwrap();
    assert_eq!(
        ordinary[0].data["generated_text"].as_str().unwrap().trim(),
        "4"
    );
    assert_eq!(
        tokens,
        (1..=ordinary[0].data["generated_tokens"].as_u64().unwrap()).collect::<Vec<_>>()
    );

    let mut bytes = Vec::new();
    let ordinary_stream = engine
        .run(
            model,
            processor,
            &stream(),
            &StopToken::default(),
            |event| {
                if let Event::Inference {
                    event: InferenceEvent::Bytes(chunk),
                    ..
                } = event
                {
                    bytes.extend_from_slice(chunk);
                }
            },
        )
        .unwrap();
    assert_eq!(
        bytes,
        ordinary_stream[0].data["generated_text"]
            .as_str()
            .unwrap()
            .as_bytes()
    );

    let lease = engine.open_session(model, processor).unwrap();
    let mut loads = 0;
    let mut bytes = Vec::new();
    let session_stream = lease
        .run(&stream(), &StopToken::default(), |event| match event {
            Event::Loaded(_) => loads += 1,
            Event::Inference {
                event: InferenceEvent::Bytes(chunk),
                ..
            } => bytes.extend_from_slice(chunk),
            _ => {}
        })
        .unwrap();
    assert_eq!(
        bytes,
        session_stream[0].data["generated_text"]
            .as_str()
            .unwrap()
            .as_bytes()
    );
    let session = lease
        .run(&Invocation::default(), &StopToken::default(), |event| {
            if matches!(event, Event::Loaded(_)) {
                loads += 1;
            }
        })
        .unwrap();
    assert_eq!(
        session[0].data["generated_text"],
        ordinary[0].data["generated_text"]
    );
    assert_eq!(loads, 1);
    assert_eq!(lease.loaded_units(), ["weights"]);

    let stop = StopToken::default();
    let mut chunks = 0;
    let outcome = lease.run(&stream(), &stop, |event| {
        if matches!(
            event,
            Event::Inference {
                event: InferenceEvent::Bytes(_),
                ..
            }
        ) {
            chunks += 1;
            stop.stop();
        }
    });
    assert!(matches!(outcome, Err(ControlError::Cancelled)));
    assert_eq!(chunks, 1);
    assert!(lease.loaded_units().is_empty());
    lease
        .run(&Invocation::default(), &StopToken::default(), |_| {})
        .unwrap();
    assert_eq!(lease.loaded_units(), ["weights"]);

    std::thread::scope(|scope| {
        let (started, at_chunk) = mpsc::sync_channel(0);
        let reference = &lease;
        let worker = scope.spawn(move || {
            reference.run(&stream(), &StopToken::default(), |event| {
                if matches!(
                    event,
                    Event::Inference {
                        event: InferenceEvent::Bytes(_),
                        ..
                    }
                ) {
                    started.send(()).unwrap();
                    let deadline = Instant::now() + Duration::from_secs(10);
                    while !reference.is_invalidated() {
                        assert!(Instant::now() < deadline);
                        std::thread::yield_now();
                    }
                }
            })
        });
        at_chunk.recv_timeout(Duration::from_secs(30)).unwrap();
        lease.invalidate();
        assert!(matches!(
            worker.join().unwrap(),
            Err(ControlError::Cancelled)
        ));
    });
    assert!(lease.loaded_units().is_empty());
    assert!(matches!(
        lease.run(&Invocation::default(), &StopToken::default(), |_| {}),
        Err(ControlError::Closed)
    ));
    let invalid: Invocation = serde_json::from_value(json!({
        "model_params": {"infer": {"prompt": "hi", "unimplemented_parameter": true}}
    }))
    .unwrap();
    let error = engine
        .run(model, processor, &invalid, &StopToken::default(), |_| {})
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("unsupported native parameter: unimplemented_parameter"));
}

#[test]
#[ignore = "requires rebuilt whisper bridge, base.en weights and JFK WAV"]
fn whisper_progress_and_ordered_segments() {
    let base = bundle();
    let mut engine = Engine::new(controller());
    engine.register(asset("whisper", BackendId::Whisper,
        json!({"model_path": base.join("models/ggml-base.en.bin"), "threads": 6, "language": "en"}),
        json!({"audio_path": base.join("fixtures/whisper/jfk.wav")}),
    )).unwrap();
    let mut progress = Vec::new();
    let mut stream_bytes = Vec::new();
    let result = engine
        .run(
            "whisper",
            Processor::NativeInference,
            &stream(),
            &StopToken::default(),
            |event| {
                if let Event::Inference { event, .. } = event {
                    match event {
                        InferenceEvent::Percent(percent) => progress.push(percent),
                        InferenceEvent::Bytes(bytes) => stream_bytes.extend_from_slice(bytes),
                        _ => {}
                    }
                }
            },
        )
        .unwrap();
    let final_text = result[0].data["text"].as_str().unwrap();
    assert!(final_text.contains("country"));
    assert!(!progress.is_empty(), "no upstream Whisper progress events");
    assert!(progress.windows(2).all(|window| window[0] <= window[1]));
    assert_eq!(stream_bytes, final_text.as_bytes());

    let stop = StopToken::default();
    let mut stopped_from_progress = false;
    let stopped = engine.run(
        "whisper",
        Processor::NativeInference,
        &stream(),
        &stop,
        |event| {
            if matches!(
                event,
                Event::Inference {
                    event: InferenceEvent::Percent(_),
                    ..
                }
            ) {
                stopped_from_progress = true;
                stop.stop();
            }
        },
    );
    assert!(stopped_from_progress);
    assert!(matches!(stopped, Err(ControlError::Cancelled)));
}

#[test]
#[ignore = "requires rebuilt ONNX bridge and the actual split MNIST model"]
fn onnx_staged_execution_and_error_cleanup() {
    let base = bundle();
    let controller = controller();
    let request = std::fs::File::open(base.join("fixtures/onnx/mnist_request.json")).unwrap();
    let input: Value = serde_json::from_reader(request).unwrap();
    let model_dir = base.join("fixtures/onnx/mnist_split");
    let discovery: ModelDiscoveryRequest = serde_json::from_value(json!({
        "model_id": "mnist-stages", "backend": "onnx",
        "model_path": model_dir
    }))
    .unwrap();
    let plan = discover_model_plan(&controller, &discovery).unwrap();
    assert_eq!(plan.steps.len(), 2);
    let input_step = plan
        .steps
        .iter()
        .find(|step| step.depends_on.is_empty())
        .unwrap()
        .id
        .clone();
    let mut engine = Engine::new(controller);
    let full = asset(
        "mnist-full",
        BackendId::Onnx,
        json!({"model_path": base.join("models/mnist-8.onnx")}),
        input.clone(),
    );
    engine.register(full).unwrap();
    engine
        .register(ModelAsset {
            plan,
            processors: vec![Processor::NativeInference],
            retain_units: Default::default(),
            auto_device_units: Default::default(),
            model_params_schema: Default::default(),
        })
        .unwrap();
    let mut invocation = Invocation::default();
    invocation.model_params.insert(input_step, input);
    let lease = engine
        .open_session("mnist-stages", Processor::NativeInference)
        .unwrap();
    let mut stages = Vec::new();
    let output = lease
        .run(&invocation, &StopToken::default(), |event| match event {
            Event::Loaded(unit) => stages.push((true, unit.to_string())),
            Event::Unloaded(unit) => stages.push((false, unit.to_string())),
            _ => {}
        })
        .unwrap();
    assert_eq!(stages.len(), 4);
    assert_eq!(stages[0], (true, output[0].unit_id.clone()));
    assert_eq!(stages[1], (false, output[0].unit_id.clone()));
    assert_eq!(stages[2], (true, output[1].unit_id.clone()));
    assert_eq!(stages[3], (false, output[1].unit_id.clone()));
    assert!(lease.loaded_units().is_empty());
    let full = engine
        .run(
            "mnist-full",
            Processor::NativeInference,
            &Invocation::default(),
            &StopToken::default(),
            |_| {},
        )
        .unwrap();
    assert_eq!(
        output[1].data["outputs"][0]["values"],
        full[0].data["outputs"][0]["values"]
    );
    let stop = StopToken::default();
    let cancelled = lease.run(&invocation, &stop, |event| {
        if matches!(event, Event::Loaded(_)) {
            stop.stop();
        }
    });
    assert!(matches!(cancelled, Err(ControlError::Cancelled)));
    assert!(lease.loaded_units().is_empty());
    assert!(matches!(
        lease.run(&stream(), &StopToken::default(), |_| {}),
        Err(ControlError::UnsupportedControl { .. })
    ));
}

#[test]
#[ignore = "requires rebuilt CUDA llama bridge and two visible CUDA GPUs"]
fn cuda_live_placement_and_residency() {
    let controller = controller();
    let mut engine = Engine::new(controller);
    let mut automatic = llama(&bundle());
    automatic.plan.model_id = "gemma-auto".into();
    automatic.auto_device_units.insert("weights".into());
    engine.register(automatic).unwrap();
    let run = engine
        .run(
            "gemma-auto",
            Processor::NativeInference,
            &Invocation::default(),
            &StopToken::default(),
            |_| {},
        )
        .unwrap();
    assert_eq!(run[0].data["generated_text"].as_str().unwrap().trim(), "4");

    let mut sharded = llama(&bundle());
    sharded.plan.units[0].placement = serde_json::from_value(json!({
        "devices": [{"kind": "cuda", "index": 0}, {"kind": "cuda", "index": 1}],
        "shard": {"mode": "layer", "tensor_split": [0.5, 0.5], "main_device": 0}
    }))
    .unwrap();
    engine.register(sharded).unwrap();
    let free = || {
        let inventory = engine.hardware(BackendId::Llama).unwrap();
        let devices = inventory.native_devices.unwrap();
        ["CUDA0", "CUDA1"].map(|name| {
            devices
                .iter()
                .find(|dev| dev.name.eq_ignore_ascii_case(name))
                .unwrap()
                .free_bytes
        })
    };
    let before = free();
    let lease = engine
        .open_session("gemma", Processor::NativeInference)
        .unwrap();
    let output = lease
        .run(&Invocation::default(), &StopToken::default(), |_| {})
        .unwrap();
    assert_eq!(
        output[0].data["generated_text"].as_str().unwrap().trim(),
        "4"
    );
    let loaded = free();
    lease.invalidate();
    let released = free();
    eprintln!("CUDA free bytes before={before:?} loaded={loaded:?} released={released:?}");
    for card in 0..2 {
        assert!(loaded[card] < before[card]);
        assert!(released[card] > loaded[card]);
    }

    let stop = StopToken::default();
    let stopped = engine.run(
        "gemma",
        Processor::NativeInference,
        &stream(),
        &stop,
        |event| {
            if matches!(
                event,
                Event::Inference {
                    event: InferenceEvent::Bytes(_),
                    ..
                }
            ) {
                stop.stop();
            }
        },
    );
    assert!(matches!(stopped, Err(ControlError::Cancelled)));
}
