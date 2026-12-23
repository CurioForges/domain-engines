"""Public SDK contracts for the Engines domain."""
TEXT = {"type": "string"}
BOOL = {"type": "boolean"}
INT = {"type": "integer"}
NUMBER = {"type": "number"}
OBJECT = {"type": "object"}
JSON = {}
NIL_TEXT = {"type": ["string", "null"]}


def array(items=JSON):
    return {"type": "array", "items": items}


def obj(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required)}


FILE = obj({"owner": {"type": "string", "minLength": 1},
            "virtual_path": {"type": "string", "minLength": 1}}, ("owner", "virtual_path"))
TARGET = obj({**FILE["properties"], "owner": {"const": "engines"}}, FILE["required"])
PADDLE_FILE = {**FILE, "description": "Image or PDF, with its format in the virtual filename."}
MIXTURE_FILE = {**FILE, "description": "Mixed voice WAV."}
WAV_TARGET = {**TARGET, "description": "WAV destination for the output_dir file alias."}
NULL = {"type": "null"}
HTTP_URL = {"type": "string", "pattern": "^[Hh][Tt][Tt][Pp][Ss]?://"}
SOURCE = {"anyOf": [FILE, HTTP_URL]}
SLIDE_IMAGE = {"anyOf": [FILE, HTTP_URL, {"const": ""}]}
BULK = obj({**FILE["properties"], "$engine_data": {"enum": ["image", "numpy", "torch"]},
            "version": {"const": 1}, "dtype": TEXT, "shape": array(INT)},
           (*FILE["required"], "$engine_data", "version"))
MEDIA = {"anyOf": [FILE, BULK]}
LLM_IMAGE = {"anyOf": [FILE, HTTP_URL,
                      {"type": "string", "pattern": "^(data:|[A-Za-z0-9+/]+={0,2}$)"}]}


def nullable(schema):
    return {"anyOf": [schema, NULL]}


def mapping(schema):
    return {"type": "object", "additionalProperties": schema}


def ref(name, owner="caller"):
    return {"owner": owner, "virtual_path": name}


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
    return tool(purpose, obj(keys, properties), request, fields({"path": FILE}), {"path": request.get("output", request.get("output_path"))})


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
                            obj({"ok": BOOL, "kind": TEXT, "source": SOURCE, "error": OBJECT}, ("ok", "kind", "source")),
                            {"ok": False, "kind": "local", "source": ref("clip.mp4"),
                             "error": {"code": "CANCELLED", "message": "Cancelled"}},
                            data=fields({"source": SOURCE}), request={"source": ref("clip.mp4")}),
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
                          data=fields({"path": FILE}), request={"path": ref("clip.mp4")}),
    "term_capabilities": control("Report whether cloud terminology translation is configured.", "Durable",
                                 fields({"enabled": BOOL}), {"enabled": False}),
    "language_name": tool("Convert a language code into a display name.", fields({"code": TEXT}),
                          {"code": "en"}, TEXT, "English"),
    "split_support": tool("Report whether the split predictor supports a language.", fields({"lang": TEXT}),
                          {"lang": "en"}, fields({"supported": BOOL}), {"supported": True}),
    "detect_pauses": tool("Detect syllable and phrase pauses and acoustic cores in an audio file.",
                          fields({"path": FILE}), {"path": ref("voice.wav")},
                          fields({key: array() for key in ("syllable", "phrase", "cores")}),
                          {"syllable": [], "phrase": [], "cores": []}),
    "voice_ref_metrics": tool("Score a reference voice waveform at the supplied sample rate.",
                              fields({"audio": {"anyOf": [BULK, array()]}, "sampling_rate": INT}), {"audio": [0.0], "sampling_rate": 16000},
                              OBJECT, {"components": {}}),
    "score_audio_span": tool("Measure the quality of one span of an audio file.",
                             fields({"audio_path": FILE, "start_sec": NUMBER, "dur_sec": NUMBER}),
                             {"audio_path": ref("voice.wav"), "start_sec": 0, "dur_sec": 1}, NUMBER, 0.5),
    "measure_loudness": tool("Measure integrated audio loudness in LUFS.", fields({"path": FILE}),
                              {"path": ref("voice.wav")}, NUMBER, -23),
    "probe_media": tool("Read duration and dimensions of a media file.", fields({"path": FILE}),
                        {"path": ref("clip.mp4")}, fields({"duration": NUMBER, "video_stream": OBJECT}), {"duration": 1.0, "video_stream": {"width": 1920, "height": 1080}}),
    "ingest_video": tool("Download one video and return its metadata and artifacts.",
                          obj({"url": TEXT, "outputs": obj({"video": TARGET, "cover": TARGET}),
                               "output_formats": mapping(TEXT), "output_dir": NULL}, ("url",)),
                          {"url": "https://example.com/video", "outputs": {"video": ref("clip.mp4", "engines")}},
                          fields({"metadata": OBJECT, "video": FILE, "cover": nullable(FILE)}),
                          {"metadata": {}, "video": ref("clip.mp4", "engines"), "cover": None}),
    "translate_terms": tool("Translate terminology candidates using the configured cloud service.",
                            fields({"items": array(obj({"term": TEXT, "context": TEXT}, ("term",))),
                                    "target_language": TEXT}),
                            {"items": [], "target_language": "English"},
                            {"type": "object", "additionalProperties": obj({
                                "translation": TEXT, "is_term": BOOL, "confidence": NUMBER, "gloss": TEXT,
                            })}, {}),
    "retime_video_batch": tool("Retime video segments in input order.",
                              fields({"segments": array(obj({"source": FILE, "output": TARGET, "span": array(NUMBER),
                                                             "speed": NUMBER, "fps": NUMBER, "frames": INT,
                                                             "index": INT, "output_format": NIL_TEXT},
                                                            ("source", "output", "span", "speed")))}),
                              {"segments": [{"source": ref("clip.mp4"), "output": ref("fast.mp4", "engines"),
                                             "span": [0, 1], "speed": 2, "fps": 30, "frames": 15}]},
                              array(fields({"path": FILE})), [{"path": ref("fast.mp4", "engines")}]),
    "compress_videos": tool("Compress video inputs and report a result for each item.",
                            fields({"items": array(obj({"source": FILE, "output": TARGET, "progress_key": TEXT,
                                                         "output_format": NIL_TEXT}, ("source", "output")))}),
                            {"items": [{"source": ref("clip.mp4"), "output": ref("compressed.mp4", "engines")}]},
                            array(obj({"ok": BOOL, "path": FILE, "error": TEXT}, ("ok", "path"))),
                            [{"ok": True, "path": ref("compressed.mp4", "engines")}]),
}


_FORMAT = {"output_format": NIL_TEXT}
for _name, _purpose, _required, _example, _optional in (
    ("extract_audio", "Extract PCM audio from video.", {"input_path": FILE, "output_path": TARGET},
     {"input_path": ref("clip.mp4"), "output_path": ref("out.wav", "engines")}, {}),
    ("normalize_video", "Normalize video to SDR8 or return the unchanged SDR input.", {"input_path": FILE, "output_path": TARGET},
     {"input_path": ref("clip.mp4"), "output_path": ref("out.mp4", "engines")}, {}),
    ("extract_audio_segment", "Extract a time span from an audio file.",
     {"source": FILE, "output": TARGET, "span": array(NUMBER)},
     {"source": ref("voice.wav"), "output": ref("out.wav", "engines"), "span": [0, 1]}, {"denoise": BOOL}),
    ("concat_audio", "Concatenate ordered audio chunks.", {"chunks": array(FILE), "output_path": TARGET},
     {"chunks": [ref("part.wav")], "output_path": ref("out.wav", "engines")}, {}),
    ("fit_audio_duration", "Fit an audio file to a target duration.",
     {"source": FILE, "output": TARGET, "target_dur": NUMBER},
     {"source": ref("voice.wav"), "output": ref("out.wav", "engines"), "target_dur": 1}, {}),
    ("mix_stems", "Mix aligned audio stems into one file.", {"stems": array(FILE), "output": TARGET},
     {"stems": [ref("voice.wav"), ref("music.wav")], "output": ref("out.wav", "engines")}, {}),
    ("extract_video_slice", "Extract one video span.", {"source": FILE, "output": TARGET, "span": array(NUMBER)},
     {"source": ref("clip.mp4"), "output": ref("out.mp4", "engines"), "span": [0, 1]}, {"reencode": BOOL}),
    ("concat_videos", "Join ordered video clips without reencoding.",
     {"clips": array(FILE), "output_path": TARGET}, {"clips": [ref("clip.mp4")], "output_path": ref("out.mp4", "engines")},
     {"progress_key": TEXT, "progress_total": NUMBER}),
    ("image_tool", "Convert an image or extract a video frame.",
     {"operation": TEXT, "source": FILE, "output": TARGET},
     {"operation": "convert", "source": ref("input.png"), "output": ref("out.jpg", "engines")},
     {"seek": NUMBER, "width": {"type": ["integer", "null"]}, "height": {"type": ["integer", "null"]}}),
):
    FIXED[_name] = path_tool(_purpose, _required, _example, optional={**_FORMAT, **_optional})


FIXED["mux_media"] = tool(
    "Mux video and audio into one output file.",
    obj({"video_path": FILE, "audio_path": FILE, "output_path": TARGET,
         "progress_key": TEXT, "progress_total": NUMBER, **_FORMAT},
        ("video_path", "audio_path", "output_path")),
    {"video_path": ref("clip.mp4"), "audio_path": ref("voice.wav"), "output_path": ref("out.mp4", "engines")},
    fields({"path": FILE, "output": FILE}),
    {"path": ref("out.mp4", "engines"), "output": ref("out.mp4", "engines")},
)


# Each index follows the worker's positional signature. Only fields with file
# semantics are listed. Keyword names remain identical to the worker API.
_AUDIO = {0: ("input_data", FILE)}
_IMAGE = {0: ("image", MEDIA)}
_IMAGES = nullable(array(MEDIA))
_CHAT_MESSAGES = nullable(array(obj({"images": nullable(array(LLM_IMAGE))})))
_GUI = {
    1: ("screenshot", nullable(FILE)),
    2: ("history", nullable(array(obj({"screenshot": nullable(FILE)})))),
}
ENGINE_FIELDS = {
    "LangIdEngine": _AUDIO,
    "Nemotron3DiarizationEngine": _AUDIO,
    "OverlapDetectEngine": _AUDIO,
    "SpeakerEngine": _AUDIO,
    "WhisperEngine": _AUDIO,
    "SingingDetectEngine": {0: ("input_data", MEDIA)},
    "SpeechSegmentEngine": {0: ("input_data", MEDIA)},
    "PaddleOCREngine": {0: ("image", PADDLE_FILE)},
    "RapidOCREngine": _IMAGE,
    "QwenImageTextEncodeEngine": {1: ("image", MEDIA)},
    "QwenImage21TextEncodeEngine": {1: ("images", _IMAGES)},
    "QwenImage21DenoiseEngine": {
        0: ("prompt_embeds", BULK), 1: ("prompt_embeds_mask", nullable(BULK)),
        2: ("image_pad_mask", nullable(BULK)), 3: ("images", _IMAGES),
        4: ("negative_prompt_embeds", nullable(BULK)), 5: ("negative_prompt_embeds_mask", nullable(BULK)),
        6: ("negative_image_pad_mask", nullable(BULK)),
    },
    "QwenImage21DecodeEngine": {0: ("latents", BULK), 2: ("output", nullable(TARGET))},
    "FireRedDiffuseEngine": {
        **_IMAGE, 1: ("prompt_embeds", BULK), 2: ("prompt_embeds_mask", BULK),
        3: ("negative_prompt_embeds", nullable(BULK)), 4: ("negative_prompt_embeds_mask", nullable(BULK)),
        5: ("output", nullable(TARGET)),
    },
    "TextEraseEngine": {0: ("input_data", MEDIA), 1: ("output", nullable(TARGET))},
    "ImageGenEngine": {1: ("images", _IMAGES), 4: ("output_dir", NULL),
                       5: ("outputs", nullable(mapping(TARGET)))},
    "VideoGenEngine": {0: ("prompt", TEXT), 1: ("output", TARGET),
                       2: ("first_frame", nullable(FILE)), 3: ("last_frame", nullable(FILE)),
                       4: ("references", nullable(array(FILE)))},
    "RifeEngine": {0: ("input_path", FILE), 1: ("output_path", TARGET)},
    "IndexTTSEngine": {1: ("reference_audio", FILE), 2: ("output_dir", nullable(WAV_TARGET)),
                       3: ("emotion_audio", nullable(FILE)), 8: ("output_path", nullable(TARGET))},
    "DemucsEngine": {**_AUDIO, 1: ("output_dir", NULL), 3: ("outputs", nullable(mapping(TARGET)))},
    "SpeechSeparationEngine": {0: ("mixture", MIXTURE_FILE), 1: ("output_dir", NULL),
                                2: ("output_paths", nullable(array(TARGET)))},
    "SlideEngine": {0: ("input_data", obj({"image": nullable(SLIDE_IMAGE)})),
                    1: ("output", TARGET),
                    5: ("outputs", nullable(obj({"video": TARGET, "card": TARGET})))},
    "LLMBaseEngine": {0: ("messages", _CHAT_MESSAGES)},
    "LLMGeneralEngine": {2: ("history", _CHAT_MESSAGES), 5: ("images", nullable(array(LLM_IMAGE)))},
    "FaraEngine": _GUI,
    "UIVenusEngine": _GUI,
}
WAVE_DATA = {"anyOf": [BULK, array()]}
ENGINE_KW_ONLY = {"SileroVadEngine": {"audio_path": FILE, "wav": WAVE_DATA}}
ENGINE_FIELDS["SpeakerEmbeddingEngine"] = {0: ("audio", WAVE_DATA)}
ENGINE_INIT = {"RifeEngine": obj({"warmup_video": nullable(FILE)})}

# These carry references through to other handlers without opening the files.
FORWARDED_IMAGE = {"anyOf": [FILE, HTTP_URL, {"const": ""}]}
ENGINE_FIELDS["DirectorEngine"] = {0: ("input_data", obj({
    "items": array(obj({"image": nullable(FORWARDED_IMAGE)})),
}))}
ENGINE_FIELDS["CuratorEngine"] = ENGINE_FIELDS["DirectorEngine"]

ENGINE_RESULTS = {
    "DemucsEngine": mapping(FILE),
    "SpeechSeparationEngine": obj({"tracks": array(FILE), "sample_rate": INT}),
    "IndexTTSEngine": obj({"path": FILE, "duration": NUMBER}),
    "RifeEngine": obj({"output": FILE}),
    "SlideEngine": obj({"card": FILE, "output": FILE, "duration": NUMBER, "next_phase": NUMBER}),
    "ImageGenEngine": obj({"images": mapping(BULK), "outputs": mapping(FILE)}),
    "VideoGenEngine": obj({"video": FILE, "audio": FILE, "last_frame": FILE}),
    "FireRedDiffuseEngine": obj({"image": BULK, "output": FILE}),
    "QwenImage21DecodeEngine": obj({"image": BULK, "output": FILE}),
    "TextEraseEngine": obj({"image": BULK, "output": FILE}),
    "EmbeddingEngine": BULK,
    "SileroVadEngine": array(),
    "QwenImageTextEncodeEngine": obj({key: BULK for key in (
        "prompt_embeds", "prompt_embeds_mask", "negative_prompt_embeds", "negative_prompt_embeds_mask")}),
    "QwenImage21TextEncodeEngine": obj({
        "prompt_embeds": BULK, "negative_prompt_embeds": BULK,
        **{key: nullable(BULK) for key in ("prompt_embeds_mask", "image_pad_mask",
                                          "negative_prompt_embeds_mask", "negative_image_pad_mask")},
    }),
    "QwenImage21DenoiseEngine": obj({"latents": BULK, "size": array(INT)}),
    "SpeakerEmbeddingEngine": {"anyOf": [BULK, array(BULK)]},
    "CuratorEngine": obj({"items": array(obj({"image": nullable(FORWARDED_IMAGE)}))}),
    "DirectorEngine": obj({"segments": array(obj({"spec": obj({"image": nullable(FORWARDED_IMAGE)})}))}),
}


C4_ENGINES = ENGINE_FIELDS.keys() | ENGINE_KW_ONLY.keys() | ENGINE_RESULTS.keys()


def inference_fields(name):
    positions = ENGINE_FIELDS.get(name, {})
    args = array()
    if positions:
        args["prefixItems"] = [positions[i][1] if i in positions else JSON
                               for i in range(max(positions) + 1)]
    return {"args": args, "kwargs": obj({**dict(positions.values()), **ENGINE_KW_ONLY.get(name, {})})}


def engine_contract(declaration):
    operations = ["load", "infer", "unload"]
    if not declaration.multi_stage:
        operations.append("batch")
    name = declaration.handler
    call = inference_fields(name)
    props = {
        "op": {"enum": operations}, "call_id": NIL_TEXT, "init": ENGINE_INIT.get(name, OBJECT),
        **call, "system": NIL_TEXT,
        "job_id": NIL_TEXT, "attempt": {"type": ["integer", "null"]}, "step": NIL_TEXT,
        "progress": {"anyOf": [{"type": "null"}, fields({"target": TEXT, "start": NUMBER, "end": NUMBER})]},
        "collect_errors": BOOL,
    }
    result = ENGINE_RESULTS.get(name, JSON)
    alternatives = [obj({"op": {"const": "load"}}, ("op",)),
                    obj({"op": {"const": "unload"}}, ("op",)), result]
    if not declaration.multi_stage:
        props["items"] = nullable(array(obj(call)))
        alternatives.append(array({"anyOf": [result, fields({"ok": BOOL, "data": result}),
                                            fields({"ok": BOOL, "error": TEXT})]}))
    purpose = declaration.description.strip().partition("\n")[0] or f"Execute or manage the {name} engine."
    return control(purpose, "Durable", {"anyOf": alternatives},
                   {"op": "unload", "engine": name, "released": True,
                    "session_id": None, "infers": 0},
                   data=obj(props), request={"op": "unload"})
