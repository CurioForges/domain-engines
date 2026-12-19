"""Public SDK 0.0.9 contracts for the Engines domain."""
TEXT = {"type": "string"}
BOOL = {"type": "boolean"}
INT = {"type": "integer"}
NUMBER = {"type": "number"}
OBJECT = {"type": "object"}
JSON = {}
PATH = {"type": ["string", "object"]}  # Raw path or existing C4 reference.
NIL_TEXT = {"type": ["string", "null"]}


def array(items=JSON):
    return {"type": "array", "items": items}


def obj(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required)}


def contract(purpose, policy, data, result, request_example, result_example):
    return {"purpose": purpose, "version": 1, "messages": [{
        "message_type": policy, "params_schema": OBJECT,
        "data_schema": data, "result_schema": result,
        "example": {"params": {}, "data": request_example, "result": result_example},
    }]}


def control(purpose, policy, result, result_example, *, data=OBJECT, request=None):
    return contract(purpose, policy, data, result, {} if request is None else request, result_example)


def tool(purpose, kwargs, request, result, response):
    # Pipelines uses the same call envelope for tools and managed models.
    return control(purpose, "Durable", result, response,
                   data=obj({"kwargs": kwargs, "call_id": NIL_TEXT},
                            ("kwargs",) if request else ()),
                   request={"kwargs": request} if request else {})


def fields(properties):
    return obj(properties, properties)


def path_tool(purpose, properties, request, *, optional=None):
    keys = dict(properties, **(optional or {}))
    return tool(purpose, obj(keys, properties), request, fields({"path": PATH}), {"path": request.get("output", request.get("output_path"))})


FIXED = {
    "ping": control("Report Engines readiness and execution-slot status.", "Ephemeral",
                    fields({"ready": BOOL, "domain": TEXT, "engine_count": INT, "inference_concurrency": INT}),
                    {"ready": True, "domain": "engines", "engine_count": 0, "inference_concurrency": 1}),
    "catalog": control("List declared engine handlers and concurrency, without loading models.", "Ephemeral",
                       fields({"engines": array(OBJECT), "inference_concurrency": INT}),
                       {"engines": [], "inference_concurrency": 1}),
    "consumer_ready": control("Replay the current capability snapshot to Pipelines.", "Durable", OBJECT,
                              {"skipped": "pipelines_not_running"},
                              data=fields({"consumer_epoch": TEXT}), request={"consumer_epoch": "1"}),
    "pipeline_registry_update": control("Accept a complete Pipelines registry snapshot.", "Durable",
                                       fields({"accepted": BOOL, "environment_plan": OBJECT}),
                                       {"accepted": True, "environment_plan": {}},
                                       data=obj({"owner_epoch": TEXT, "revision": INT,
                                                 "pipelines": array(fields({"id": TEXT}))}, ("revision", "pipelines")),
                                       request={"owner_epoch": "1", "revision": 1, "pipelines": []}),
    "inspect": control("Read execution-slot status or invocation records.", "Ephemeral",
                       obj({"slot": OBJECT, "executions": array(OBJECT), "invocations": array(OBJECT)}),
                       {"invocations": []}, data=obj({"job_id": TEXT, "log_state": BOOL}),
                       request={"job_id": "job-1"}),
    "cancel": control("Request cancellation of a queued or running invocation.", "Durable",
                      fields({"cancel_requested": BOOL}), {"cancel_requested": False},
                      data=fields({"call_id": TEXT}), request={"call_id": "call-1"}),
    "prewarm": control("Queue preparation of missing or selected engine environments.", "Durable",
                       fields({"started": INT}), {"started": 0},
                       data=obj({"targets": {"type": ["null", "array"]}, "envs": {"type": ["null", "array"]}})),
    "configure_ingest": control("Validate and update the ingest settings owned by Engines.", "Durable",
                                fields({"configured_fields": array(TEXT), "updated": BOOL}),
                                {"configured_fields": [], "updated": True},
                                data=fields({"settings": OBJECT}), request={"settings": {}}),
    "probe_source": control("Read metadata for one video source without downloading it.", "Ephemeral",
                            obj({"ok": BOOL, "kind": TEXT, "source": TEXT, "error": OBJECT}, ("ok", "kind", "source")),
                            {"ok": False, "kind": "local", "source": "clip.mp4",
                             "error": {"code": "CANCELLED", "message": "Cancelled"}},
                            data=fields({"source": TEXT}), request={"source": "clip.mp4"}),
    "probe_llm": control("Probe an unsaved LLM endpoint; submitted credentials are transient.", "Ephemeral",
                         obj({"ok": BOOL, "protocol": NIL_TEXT, "endpoint": TEXT, "model": TEXT,
                              "capability": TEXT, "mode": TEXT, "inference_tested": BOOL,
                              "elapsed_ms": INT, "model_listed": BOOL, "model_count": INT,
                              "embedding_dimensions": INT, "error": OBJECT},
                             ("ok", "model", "capability", "mode", "protocol", "inference_tested", "elapsed_ms")),
                         {"ok": True, "protocol": "openai", "endpoint": "http://localhost:11434/v1",
                          "model": "example", "capability": "chat", "mode": "models", "elapsed_ms": 10,
                          "inference_tested": False, "model_listed": True, "model_count": 1},
                         data=obj({"host": TEXT, "model": TEXT, "token": TEXT,
                                   "capability": {"enum": ["chat", "embedding"]},
                                   "mode": {"enum": ["inference", "models"]}}, ("host", "model")),
                         request={"host": "http://localhost:11434/v1", "model": "example", "mode": "models"}),
    "FfmpegTool": control("Read the width and height of a video without running a model.", "Durable",
                          fields({"width": INT, "height": INT}), {"width": 1920, "height": 1080},
                          data=fields({"path": TEXT}), request={"path": "clip.mp4"}),
    "term_capabilities": control("Report whether cloud terminology translation is configured.", "Durable",
                                 fields({"enabled": BOOL}), {"enabled": False}),
    "language_name": tool("Convert a language code into a display name.", fields({"code": TEXT}),
                          {"code": "en"}, TEXT, "English"),
    "split_support": tool("Report whether the split predictor supports a language.", fields({"lang": TEXT}),
                          {"lang": "en"}, fields({"supported": BOOL}), {"supported": True}),
    "detect_pauses": tool("Detect syllable and phrase pauses and acoustic cores in an audio file.",
                          fields({"path": PATH}), {"path": "voice.wav"},
                          fields({key: array() for key in ("syllable", "phrase", "cores")}),
                          {"syllable": [], "phrase": [], "cores": []}),
    "voice_ref_metrics": tool("Score a reference voice waveform at the supplied sample rate.",
                              fields({"audio": JSON, "sampling_rate": INT}), {"audio": [0.0], "sampling_rate": 16000},
                              OBJECT, {"components": {}}),
    "score_audio_span": tool("Measure the quality of one span of an audio file.",
                             fields({"audio_path": PATH, "start_sec": NUMBER, "dur_sec": NUMBER}),
                             {"audio_path": "voice.wav", "start_sec": 0, "dur_sec": 1}, NUMBER, 0.5),
    "measure_loudness": tool("Measure integrated audio loudness in LUFS.", fields({"path": PATH}),
                              {"path": "voice.wav"}, NUMBER, -23),
    "probe_media": tool("Read duration and dimensions of a media file.", fields({"path": PATH}),
                        {"path": "clip.mp4"}, fields({"duration": NUMBER, "video_stream": OBJECT}), {"duration": 1.0, "video_stream": {"width": 1920, "height": 1080}}),
    "ingest_video": tool("Download one video and return its metadata and artifacts.",
                          obj({"url": TEXT, "output_dir": NIL_TEXT, "outputs": JSON, "output_formats": JSON}, ("url",)),
                          {"url": "https://example.com/video", "output_dir": "out"},
                          fields({"metadata": OBJECT, "video": PATH}), {"metadata": {}, "video": "out/clip.mp4"}),
    "translate_terms": tool("Translate terminology candidates using the configured cloud service.",
                            fields({"items": array(obj({"term": TEXT, "context": TEXT}, ("term",))),
                                    "target_language": TEXT}),
                            {"items": [], "target_language": "English"},
                            {"type": "object", "additionalProperties": obj({
                                "translation": TEXT, "is_term": BOOL, "confidence": NUMBER, "gloss": TEXT,
                            })}, {}),
    "retime_video_batch": tool("Retime video segments in input order.",
                              fields({"segments": array(OBJECT)}), {"segments": []},
                              array(fields({"path": PATH})), []),
    "compress_videos": tool("Compress video inputs and report a result for each item.",
                            fields({"items": array(fields({"source": PATH, "output": PATH}))}), {"items": []},
                            array(obj({"ok": BOOL, "path": PATH, "error": TEXT}, ("ok", "path"))), []),
}


_FORMAT = {"output_format": NIL_TEXT}
for _name, _purpose, _required, _example, _optional in (
    ("extract_audio", "Extract PCM audio from video.", {"input_path": PATH, "output_path": PATH},
     {"input_path": "clip.mp4", "output_path": "out.wav"}, {}),
    ("normalize_video", "Normalize video to SDR8.", {"input_path": PATH, "output_path": PATH},
     {"input_path": "clip.mp4", "output_path": "out.mp4"}, {}),
    ("extract_audio_segment", "Extract a time span from an audio file.",
     {"source": PATH, "output": PATH, "span": array(NUMBER)},
     {"source": "voice.wav", "output": "out.wav", "span": [0, 1]}, {"denoise": BOOL}),
    ("concat_audio", "Concatenate ordered audio chunks.", {"chunks": array(PATH), "output_path": PATH},
     {"chunks": ["part.wav"], "output_path": "out.wav"}, {}),
    ("fit_audio_duration", "Fit an audio file to a target duration.",
     {"source": PATH, "output": PATH, "target_dur": NUMBER},
     {"source": "voice.wav", "output": "out.wav", "target_dur": 1}, {}),
    ("mix_stems", "Mix aligned audio stems into one file.", {"stems": array(PATH), "output": PATH},
     {"stems": ["voice.wav", "music.wav"], "output": "out.wav"}, {}),
    ("extract_video_slice", "Extract one video span.", {"source": PATH, "output": PATH, "span": array(NUMBER)},
     {"source": "clip.mp4", "output": "out.mp4", "span": [0, 1]}, {"reencode": BOOL}),
    ("concat_videos", "Join video clips from a concat list.",
     {"concat_list_path": PATH, "output_path": PATH}, {"concat_list_path": "clips.txt", "output_path": "out.mp4"},
     {"progress_key": TEXT, "progress_total": NUMBER}),
    ("mux_media", "Mux video and audio into one output file.",
     {"video_path": PATH, "audio_path": PATH, "output_path": PATH},
     {"video_path": "clip.mp4", "audio_path": "voice.wav", "output_path": "out.mp4"},
     {"progress_key": TEXT, "progress_total": NUMBER}),
    ("image_tool", "Convert an image or extract a video frame.",
     {"operation": TEXT, "source": PATH, "output": PATH},
     {"operation": "convert", "source": "input.png", "output": "out.jpg"},
     {"seek": NUMBER, "width": {"type": ["integer", "null"]}, "height": {"type": ["integer", "null"]}}),
):
    FIXED[_name] = path_tool(_purpose, _required, _example, optional={**_FORMAT, **_optional})


def engine_contract(declaration):
    """Describe the stable host envelope; worker-specific data stays opaque to the host."""
    operations = ["load", "infer", "unload"]
    if not declaration.multi_stage:
        operations.append("batch")
    props = {
        "op": {"enum": operations}, "call_id": NIL_TEXT, "init": OBJECT,
        "args": array(), "kwargs": OBJECT, "system": NIL_TEXT,
        "job_id": NIL_TEXT, "attempt": {"type": ["integer", "null"]}, "step": NIL_TEXT,
        "progress": {"anyOf": [{"type": "null"}, fields({"target": TEXT, "start": NUMBER, "end": NUMBER})]},
        "collect_errors": BOOL,
    }
    if not declaration.multi_stage:
        props["items"] = {"anyOf": [{"type": "null"}, array(obj({"args": array(), "kwargs": OBJECT}))]}
    # infer returns worker-defined JSON (not necessarily an object). A host-level
    # unload example is safe and meaningful for every engine, without model setup.
    purpose = declaration.description.strip() or f"Execute or manage the {declaration.handler} engine."
    return control(purpose, "Durable", JSON,
                   {"op": "unload", "engine": declaration.handler, "released": True,
                    "session_id": None, "infers": 0},
                   data=obj(props), request={"op": "unload"})
