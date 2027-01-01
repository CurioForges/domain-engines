#include "atelier_backend_abi.h"
#include "common.h"

#include "audiocpp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using atelier_engine::json;

struct atelier_backend_handle {
    audiocpp_registry * registry = nullptr;
    audiocpp_model * model = nullptr;
    audiocpp_session * session = nullptr;
    std::string model_path;
    std::string family;
    std::string task;
    std::string mode;

    ~atelier_backend_handle() {
        if (session != nullptr) audiocpp_session_free(session);
        if (model != nullptr) audiocpp_model_free(model);
        if (registry != nullptr) audiocpp_registry_free(registry);
    }
};

namespace {

std::string audio_error(const std::string & action, audiocpp_status status) {
    const char * detail = audiocpp_last_error();
    return action + " failed (" + audiocpp_status_string(status) + "): " +
           (detail == nullptr ? std::string("no detail") : std::string(detail));
}

void require_audio_ok(audiocpp_status status, const std::string & action) {
    if (status != AUDIOCPP_OK) {
        throw std::runtime_error(audio_error(action, status));
    }
}

std::string scalar_to_string(const json & value) {
    if (value.is_string()) {
        return value.get<std::string>();
    }
    if (value.is_boolean()) {
        return value.get<bool>() ? "true" : "false";
    }
    if (value.is_number_integer()) {
        return std::to_string(value.get<int64_t>());
    }
    if (value.is_number_float()) {
        return std::to_string(value.get<double>());
    }
    throw std::runtime_error("audio option value must be a scalar");
}

void apply_options(audiocpp_options * options, const json & values) {
    if (!values.is_object()) {
        if (values.is_null()) {
            return;
        }
        throw std::runtime_error("audio options must be an object");
    }
    for (auto it = values.begin(); it != values.end(); ++it) {
        const std::string value = scalar_to_string(it.value());
        require_audio_ok(
            audiocpp_options_set(options, it.key().c_str(), value.c_str()),
            "audiocpp_options_set(" + it.key() + ")");
    }
}

struct registry_guard {
    audiocpp_registry * value = nullptr;
    ~registry_guard() { audiocpp_registry_free(value); }
};
struct model_guard {
    audiocpp_model * value = nullptr;
    ~model_guard() { audiocpp_model_free(value); }
};
struct session_guard {
    audiocpp_session * value = nullptr;
    ~session_guard() { audiocpp_session_free(value); }
};
struct request_guard {
    audiocpp_request * value = nullptr;
    ~request_guard() { audiocpp_request_free(value); }
};
struct result_guard {
    audiocpp_result * value = nullptr;
    ~result_guard() { audiocpp_result_free(value); }
};
struct options_guard {
    audiocpp_options * value = nullptr;
    ~options_guard() { audiocpp_options_free(value); }
};

}  // namespace

namespace {

const atelier_engine::Parameters load_parameters = {
    {"model_path", "string", true},
    {"family_hint", "string"},
    {"task", "string"},
    {"mode", "string"},
    {"config_id", "string"},
    {"weight_id", "string"},
    {"model_spec_override", "string"},
    {"load_options", "object"},
    {"backend", "string"},
    {"device", "integer"},
    {"threads", "integer"},
    {"session_options", "object"}
};

const atelier_engine::Parameters infer_parameters = {
    {"audio_path", "string", true},
    {"text", "string"},
    {"language", "string"},
    {"options", "object"}
};

}  // namespace

extern "C" {

int atelier_backend_contract(char ** result_json) {
    return atelier_engine::write_contract(result_json, {{"load", load_parameters}, {"infer", infer_parameters}});
}


uint32_t atelier_backend_abi_version(void) {
    return ATELIER_BACKEND_ABI_VERSION;
}

const char * atelier_backend_name(void) {
    return "audio.cpp";
}

const char * atelier_backend_version(void) {
    const char * version = audiocpp_build_version();
    return version == nullptr ? "" : version;
}

const char * atelier_backend_last_error(void) {
    return atelier_engine::last_error.c_str();
}

void atelier_backend_free(char * value) {
    std::free(value);
}

void atelier_backend_destroy(atelier_backend_handle * handle) {
    delete handle;
}

atelier_backend_handle * atelier_backend_create(const char * config_json) {
    atelier_engine::last_error.clear();
    try {
        if ((audiocpp_abi_version() >> 16) != AUDIOCPP_ABI_VERSION_MAJOR) {
            throw std::runtime_error("audio.cpp ABI major version mismatch");
        }
        if (config_json == nullptr) {
            throw std::runtime_error("config_json is null");
        }
        const json config = json::parse(config_json);
        atelier_engine::check_fields(config, load_parameters);
        auto handle = std::make_unique<atelier_backend_handle>();
        handle->model_path = atelier_engine::require_string(config, "model_path");
        handle->family = atelier_engine::optional_string(config, "family_hint", "silero_vad");
        handle->task = atelier_engine::optional_string(config, "task", "vad");
        handle->mode = atelier_engine::optional_string(config, "mode", "offline");

        require_audio_ok(
            audiocpp_registry_create(nullptr, &handle->registry), "audiocpp_registry_create");

        const std::string config_id = atelier_engine::optional_string(config, "config_id", "");
        const std::string weight_id = atelier_engine::optional_string(config, "weight_id", "");
        const std::string spec_override =
            atelier_engine::optional_string(config, "model_spec_override", "");
        audiocpp_model_config model_config{
            handle->family.empty() ? nullptr : handle->family.c_str(),
            config_id.empty() ? nullptr : config_id.c_str(),
            weight_id.empty() ? nullptr : weight_id.c_str(),
            spec_override.empty() ? nullptr : spec_override.c_str(),
        };

        options_guard load_options{audiocpp_options_create()};
        if (load_options.value == nullptr) {
            throw std::runtime_error("audiocpp_options_create failed");
        }
        apply_options(load_options.value, config.value("load_options", json::object()));
        require_audio_ok(
            audiocpp_model_load(
                handle->registry,
                handle->model_path.c_str(),
                &model_config,
                load_options.value,
                &handle->model),
            "audiocpp_model_load");
        if (handle->model == nullptr) {
            throw std::runtime_error("audiocpp_model_load returned null model");
        }

        const std::string backend = atelier_engine::optional_string(config, "backend", "cpu");
        const int device = static_cast<int>(
            atelier_engine::optional_int(config, "device", 0));
        const int threads = static_cast<int>(
            std::clamp<int64_t>(atelier_engine::optional_int(config, "threads", 1), 1, 256));
        audiocpp_backend_config backend_config{
            backend.empty() ? nullptr : backend.c_str(), device, threads};

        options_guard session_options{audiocpp_options_create()};
        if (session_options.value == nullptr) {
            throw std::runtime_error("audiocpp_options_create failed");
        }
        apply_options(session_options.value, config.value("session_options", json::object()));
        require_audio_ok(
            audiocpp_session_create(
                handle->model,
                handle->task.c_str(),
                handle->mode.c_str(),
                &backend_config,
                session_options.value,
                &handle->session),
            "audiocpp_session_create");
        if (handle->session == nullptr) {
            throw std::runtime_error("audiocpp_session_create returned null session");
        }
        return handle.release();
    } catch (const std::exception & error) {
        atelier_engine::set_error(std::string("audio.cpp create failed: ") + error.what());
        return nullptr;
    } catch (...) {
        atelier_engine::set_error("audio.cpp create failed: unknown error");
        return nullptr;
    }
}

int atelier_backend_infer(
    atelier_backend_handle * handle,
    const char * request_json,
    char ** result_json) {
    atelier_engine::last_error.clear();
    try {
        if (handle == nullptr || handle->session == nullptr) {
            throw std::runtime_error("audio.cpp handle is not loaded");
        }
        if (request_json == nullptr) {
            throw std::runtime_error("request_json is null");
        }
        const auto started = atelier_engine::Clock::now();
        const json request = json::parse(request_json);
        atelier_engine::check_fields(request, infer_parameters);
        const std::string audio_path =
            atelier_engine::require_string(request, "audio_path");

        atelier_engine::WavAudio wav;
        std::string wav_error;
        if (!atelier_engine::read_wav_mono(audio_path, 0, wav, wav_error)) {
            throw std::runtime_error(wav_error);
        }
        if (wav.samples.empty()) {
            throw std::runtime_error("audio has no samples");
        }

        request_guard request_handle{audiocpp_request_create()};
        if (request_handle.value == nullptr) {
            throw std::runtime_error("audiocpp_request_create failed");
        }
        require_audio_ok(
            audiocpp_request_set_audio(
                request_handle.value,
                wav.samples.data(),
                wav.samples.size(),
                wav.sample_rate,
                1),
            "audiocpp_request_set_audio");
        if (request.contains("text") && request["text"].is_string()) {
            const std::string text = request["text"].get<std::string>();
            const std::string language =
                atelier_engine::optional_string(request, "language", "");
            require_audio_ok(
                audiocpp_request_set_text(
                    request_handle.value,
                    text.c_str(),
                    language.empty() ? nullptr : language.c_str()),
                "audiocpp_request_set_text");
        }
        if (request.contains("options")) {
            for (auto it = request["options"].begin(); it != request["options"].end(); ++it) {
                const std::string value = scalar_to_string(it.value());
                require_audio_ok(
                    audiocpp_request_set_option(
                        request_handle.value, it.key().c_str(), value.c_str()),
                    "audiocpp_request_set_option(" + it.key() + ")");
            }
        }

        result_guard result;
        require_audio_ok(
            audiocpp_session_run(
                handle->session, request_handle.value, &result.value),
            "audiocpp_session_run");

        json result_value = {
            {"ok", true},
            {"backend", atelier_backend_name()},
            {"family", audiocpp_model_family(handle->model)},
            {"task", handle->task},
            {"mode", handle->mode},
            {"audio_path", audio_path},
            {"audio_seconds", wav.original_sample_rate == 0 ? 0.0 : static_cast<double>(wav.source_frames) / wav.original_sample_rate},
            {"source_sample_rate", wav.original_sample_rate},
            {"audio_frames", wav.source_frames}
        };

        const char * resolved_backend = nullptr;
        const char * device_name = nullptr;
        const char * device_description = nullptr;
        int device_index = 0;
        if (audiocpp_session_backend(
                handle->session,
                &resolved_backend,
                &device_index,
                &device_name,
                &device_description) == AUDIOCPP_OK) {
            result_value["resolved_backend"] = resolved_backend == nullptr ? "" : resolved_backend;
            result_value["device"] = device_index;
            result_value["device_name"] = device_name == nullptr ? "" : device_name;
            result_value["device_description"] =
                device_description == nullptr ? "" : device_description;
        }

        const char * text = nullptr;
        const char * language = nullptr;
        if (audiocpp_result_text(result.value, &text, &language) == AUDIOCPP_OK) {
            result_value["text"] = text == nullptr ? "" : text;
            if (language != nullptr) {
                result_value["language"] = language;
            }
        }
        json segments = json::array();
        const size_t segment_count = audiocpp_result_segment_count(result.value);
        for (size_t i = 0; i < segment_count; ++i) {
            int64_t start_sample = 0;
            int64_t end_sample = 0;
            float confidence = 0.0f;
            const char * segment_text = nullptr;
            require_audio_ok(
                audiocpp_result_segment(
                    result.value, i, &start_sample, &end_sample, &confidence, &segment_text),
                "audiocpp_result_segment");
            segments.push_back({
                {"start_sample", start_sample},
                {"end_sample", end_sample},
                {"start_sec", static_cast<double>(start_sample) / wav.sample_rate},
                {"end_sec", static_cast<double>(end_sample) / wav.sample_rate},
                {"confidence", confidence},
                {"text", segment_text == nullptr ? "" : segment_text}
            });
        }
        result_value["segment_count"] = segment_count;
        result_value["segments"] = std::move(segments);

        const char * schema = nullptr;
        const char * schema_data = nullptr;
        if (audiocpp_result_custom_schema(result.value, &schema, &schema_data) == AUDIOCPP_OK) {
            result_value["custom_schema"] = schema == nullptr ? "" : schema;
            if (schema_data != nullptr) {
                try {
                    result_value["custom_data"] = json::parse(schema_data);
                } catch (...) {
                    result_value["custom_data"] = schema_data;
                }
            }
        }

        result_value["elapsed_ms"] = atelier_engine::elapsed_ms(started);
        *result_json = atelier_engine::malloc_json(result_value);
        if (*result_json == nullptr) {
            return atelier_engine::fail_json(
                "out of memory while serializing audio.cpp result", result_json);
        }
        return 0;
    } catch (const std::exception & error) {
        return atelier_engine::fail_json(
            std::string("audio.cpp inference failed: ") + error.what(), result_json);
    } catch (...) {
        return atelier_engine::fail_json("audio.cpp inference failed: unknown error", result_json);
    }
}

}  // extern "C"
