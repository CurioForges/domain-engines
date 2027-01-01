#include "atelier_backend_abi.h"
#include "common.h"

#include "ggml-backend.h"
#include "whisper.h"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using atelier_engine::json;

struct atelier_backend_handle {
    whisper_context * context = nullptr;
    std::string model_path;
    std::string language;
    int32_t threads = 4;
};

namespace {

const atelier_engine::Parameters load_parameters = {
    {"model_path", "string", true},
    {"language", "string"},
    {"threads", "integer"},
    {"use_gpu", "boolean"},
    {"flash_attn", "boolean"},
    {"gpu_device", "integer"}
};

const atelier_engine::Parameters infer_parameters = {
    {"audio_path", "string", true},
    {"language", "string"},
    {"threads", "integer"},
    {"translate", "boolean"}
};

}  // namespace

extern "C" {

int atelier_backend_contract(char ** result_json) {
    return atelier_engine::write_contract(result_json, {{"load", load_parameters}, {"infer", infer_parameters}}, {.progress = true, .cooperative_stop = true, .stream = true});
}


uint32_t atelier_backend_abi_version(void) {
    return ATELIER_BACKEND_ABI_VERSION;
}

const char * atelier_backend_name(void) {
    return "whisper.cpp";
}

const char * atelier_backend_version(void) {
    return "1.9.6-dev";
}

const char * atelier_backend_last_error(void) {
    return atelier_engine::last_error.c_str();
}

void atelier_backend_free(char * value) {
    std::free(value);
}

void atelier_backend_destroy(atelier_backend_handle * handle) {
    if (handle == nullptr) {
        return;
    }
    if (handle->context != nullptr) {
        whisper_free(handle->context);
    }
    delete handle;
}

atelier_backend_handle * atelier_backend_create(const char * config_json) {
    atelier_engine::last_error.clear();
    try {
        if (config_json == nullptr) {
            throw std::runtime_error("config_json is null");
        }
        const json config = json::parse(config_json);
        atelier_engine::check_fields(config, load_parameters);
        auto handle = std::make_unique<atelier_backend_handle>();
        handle->model_path = atelier_engine::require_string(config, "model_path");
        handle->language = atelier_engine::optional_string(config, "language", "en");
        handle->threads = static_cast<int32_t>(
            std::clamp<int64_t>(atelier_engine::optional_int(config, "threads", 4), 1, 256));

        whisper_context_params params = whisper_context_default_params();
        params.use_gpu = atelier_engine::optional_bool(config, "use_gpu", false);
        params.flash_attn = atelier_engine::optional_bool(config, "flash_attn", false);
        params.gpu_device = static_cast<int>(
            atelier_engine::optional_int(config, "gpu_device", params.gpu_device));
        if (params.use_gpu) {
            int gpu_count = 0;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                const auto type = ggml_backend_dev_type(ggml_backend_dev_get(i));
                if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    ++gpu_count;
                }
            }
            if (params.gpu_device < 0 || params.gpu_device >= gpu_count) {
                throw std::runtime_error("requested whisper GPU device is not available");
            }
        }
        handle->context =
            whisper_init_from_file_with_params(handle->model_path.c_str(), params);
        if (handle->context == nullptr) {
            throw std::runtime_error(
                "whisper_init_from_file_with_params failed: " + handle->model_path);
        }
        return handle.release();
    } catch (const std::exception & error) {
        atelier_engine::set_error(std::string("whisper.cpp create failed: ") + error.what());
        return nullptr;
    } catch (...) {
        atelier_engine::set_error("whisper.cpp create failed: unknown error");
        return nullptr;
    }
}

int atelier_backend_infer(
    atelier_backend_handle * handle,
    const char * request_json,
    char ** result_json) {
    return atelier_backend_infer_controlled(handle, request_json, result_json, nullptr);
}

int atelier_backend_infer_controlled(
    atelier_backend_handle * handle, const char * request_json, char ** result_json,
    const atelier_infer_control * control) {
    atelier_engine::last_error.clear();
    try {
        if (handle == nullptr || handle->context == nullptr) {
            throw std::runtime_error("whisper.cpp handle is not loaded");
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
        std::string audio_error;
        if (!atelier_engine::read_wav_mono(audio_path, 16000, wav, audio_error)) {
            throw std::runtime_error(audio_error);
        }
        if (wav.samples.empty()) {
            throw std::runtime_error("audio has no samples");
        }
        if (wav.samples.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("audio is too large");
        }

        std::string language = atelier_engine::optional_string(request, "language", handle->language);
        const auto threads = static_cast<int>(std::clamp<int64_t>(
            atelier_engine::optional_int(request, "threads", handle->threads), 1, 256));
        const bool translate = atelier_engine::optional_bool(request, "translate", false);

        whisper_full_params params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
        params.n_threads = threads;
        params.language = language.empty() ? nullptr : language.c_str();
        params.detect_language = language.empty();
        params.translate = translate;
        params.no_context = true;
        params.no_timestamps = false;
        params.single_segment = false;
        params.print_special = false;
        params.print_progress = false;
        params.print_realtime = false;
        params.print_timestamps = false;
        params.token_timestamps = false;
        params.temperature = 0.0f;
        params.temperature_inc = 0.0f;
        params.suppress_blank = true;
        params.abort_callback = atelier_engine::abort_inference;
        params.abort_callback_user_data = const_cast<atelier_infer_control *>(control);
        if (control != nullptr) {
            params.progress_callback_user_data = const_cast<atelier_infer_control *>(control);
            params.progress_callback = [](whisper_context *, whisper_state *, int progress, void * user) {
                atelier_engine::emit_progress(static_cast<const atelier_infer_control *>(user), 2, progress, 100);
            };
            params.new_segment_callback_user_data = const_cast<atelier_infer_control *>(control);
            params.new_segment_callback = [](whisper_context *, whisper_state * state, int added, void * user) {
                const auto * controls = static_cast<const atelier_infer_control *>(user);
                const int count = whisper_full_n_segments_from_state(state);
                for (int i = count - added; i < count; ++i) {
                    const char * text = whisper_full_get_segment_text_from_state(state, i);
                    if (text != nullptr && !atelier_engine::stop_requested(controls)) {
                        atelier_engine::emit_chunk(controls, text);
                    }
                }
            };
        }

        const int32_t rc = whisper_full(
            handle->context,
            params,
            wav.samples.data(),
            static_cast<int>(wav.samples.size()));
        if (atelier_engine::stop_requested(control)) {
            throw std::runtime_error("inference stopped");
        }
        if (rc != 0) {
            throw std::runtime_error("whisper_full failed with code " + std::to_string(rc));
        }

        json segments = json::array();
        std::string full_text;
        const int n_segments = whisper_full_n_segments(handle->context);
        for (int i = 0; i < n_segments; ++i) {
            const char * text = whisper_full_get_segment_text(handle->context, i);
            const int64_t t0 = whisper_full_get_segment_t0(handle->context, i);
            const int64_t t1 = whisper_full_get_segment_t1(handle->context, i);
            const std::string segment_text = text == nullptr ? std::string() : std::string(text);
            full_text += segment_text;
            segments.push_back({
                {"start_sec", static_cast<double>(t0) / 100.0},
                {"end_sec", static_cast<double>(t1) / 100.0},
                {"text", segment_text}
            });
        }
        const int language_id = whisper_full_lang_id(handle->context);
        const char * language_name = language_id >= 0 ? whisper_lang_str(language_id) : nullptr;

        json result = {
            {"ok", true},
            {"backend", atelier_backend_name()},
            {"audio_path", audio_path},
            {"audio_seconds", wav.original_sample_rate == 0 ? 0.0 : static_cast<double>(wav.source_frames) / wav.original_sample_rate},
            {"source_sample_rate", wav.original_sample_rate},
            {"text", full_text},
            {"segments", segments},
            {"language", language_name == nullptr ? std::string() : std::string(language_name)},
            {"threads", threads},
            {"elapsed_ms", atelier_engine::elapsed_ms(started)},
            {"model_path", handle->model_path}
        };
        *result_json = atelier_engine::malloc_json(result);
        if (*result_json == nullptr) {
            return atelier_engine::fail_json("out of memory while serializing whisper.cpp result", result_json);
        }
        return 0;
    } catch (const std::exception & error) {
        return atelier_engine::fail_json(
            std::string("whisper.cpp inference failed: ") + error.what(), result_json);
    } catch (...) {
        return atelier_engine::fail_json("whisper.cpp inference failed: unknown error", result_json);
    }
}

}  // extern "C"
