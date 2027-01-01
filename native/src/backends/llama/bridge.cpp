#include "atelier_backend_abi.h"
#include "common.h"

#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

using atelier_engine::json;

struct atelier_backend_handle {
    llama_model * model = nullptr;
    int32_t threads = 4;
    uint32_t ctx_size = 1024;
    uint32_t n_batch = 512;
    uint32_t n_ubatch = 256;
    bool add_special = true;
    ggml_type type_k = GGML_TYPE_F16;
    ggml_type type_v = GGML_TYPE_F16;
    bool offload_kqv = true;
    std::string model_desc;

    ~atelier_backend_handle() { if (model != nullptr) llama_model_free(model); }
};

namespace {

std::string lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

ggml_type cache_type(const json & config, const char * field, ggml_type fallback) {
    const auto name = atelier_engine::optional_string(config, field, ggml_type_name(fallback));
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        if (name == ggml_type_name(type)) return type;
    }
    throw std::runtime_error(std::string("unsupported ") + field + ": " + name);
}

void quiet_llama_log(enum ggml_log_level level, const char * text, void *) {
    if (std::getenv("ATELIER_LLAMA_VERBOSE") != nullptr && text != nullptr) {
        std::fputs(text, stderr);
        return;
    }
    if ((level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) && text != nullptr) {
        std::fputs(text, stderr);
    }
}

void init_backend() {
    static std::once_flag init_once;
    std::call_once(init_once, [] {
        llama_log_set(quiet_llama_log, nullptr);
        llama_backend_init();
    });
}

void batch_set_tokens(
    llama_batch_ext * batch,
    const llama_token * tokens,
    int32_t n_tokens,
    llama_pos pos_0) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) {
            throw std::runtime_error("llama_batch_ext_add_token failed");
        }
        llama_pos pos = pos_0 + i;
        if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
            throw std::runtime_error("llama_batch_ext_set_pos failed");
        }
    }
    if (!llama_batch_ext_set_output_logits(batch, n_tokens - 1, true)) {
        throw std::runtime_error("llama_batch_ext_set_output_logits failed");
    }
}

std::string token_to_piece(const llama_vocab * vocab, llama_token token) {
    char buffer[256];
    int32_t n = llama_token_to_piece(vocab, token, buffer, sizeof(buffer), 0, true);
    if (n < 0) {
        std::vector<char> larger(static_cast<size_t>(-n) + 1);
        n = llama_token_to_piece(
            vocab, token, larger.data(), static_cast<int32_t>(larger.size()), 0, true);
        if (n < 0) {
            throw std::runtime_error("llama_token_to_piece failed");
        }
        return std::string(larger.data(), static_cast<size_t>(n));
    }
    return std::string(buffer, static_cast<size_t>(n));
}

}  // namespace

namespace {

const atelier_engine::Parameters load_parameters = {
    {"model_path", "string", true},
    {"threads", "integer"},
    {"ctx_size", "integer"},
    {"n_batch", "integer"},
    {"n_ubatch", "integer"},
    {"add_special", "boolean"},
    {"devices", "array"},
    {"n_gpu_layers", "integer"},
    {"split_mode", "string|integer"},
    {"tensor_split", "array"},
    {"main_gpu", "integer"},
    {"load_mode", "string"},
    {"type_k", "string"},
    {"type_v", "string"},
    {"offload_kqv", "boolean"}
};

const atelier_engine::Parameters infer_parameters = {
    {"prompt", "string", true},
    {"max_tokens", "integer"},
    {"add_special", "boolean"}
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
    return "llama.cpp";
}

const char * atelier_backend_version(void) {
    return "1.2.0-dev";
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

int atelier_backend_devices(char ** result_json) {
    try {
        init_backend();
        json devices = json::array();
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto device = ggml_backend_dev_get(i);
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(device, &free, &total);
            devices.push_back({{"name", ggml_backend_dev_name(device)},
                               {"free_bytes", free}, {"total_bytes", total}});
        }
        *result_json = atelier_engine::malloc_json(devices);
        return *result_json == nullptr ? atelier_engine::fail_json("cannot serialize devices", result_json) : 0;
    } catch (const std::exception & error) {
        return atelier_engine::fail_json(error.what(), result_json);
    } catch (...) {
        return atelier_engine::fail_json("llama device discovery failed", result_json);
    }
}

atelier_backend_handle * atelier_backend_create(const char * config_json) {
    atelier_engine::last_error.clear();
    try {
        if (config_json == nullptr) {
            throw std::runtime_error("config_json is null");
        }
        const json config = json::parse(config_json);
        atelier_engine::check_fields(config, load_parameters);
        const std::string model_path = atelier_engine::require_string(config, "model_path");

        auto handle = std::make_unique<atelier_backend_handle>();
        handle->threads = static_cast<int32_t>(
            std::clamp<int64_t>(atelier_engine::optional_int(config, "threads", 4), 1, 256));
        handle->ctx_size = static_cast<uint32_t>(
            std::clamp<int64_t>(atelier_engine::optional_int(config, "ctx_size", 1024), 64, 262144));
        handle->n_batch = static_cast<uint32_t>(
            std::clamp<int64_t>(atelier_engine::optional_int(config, "n_batch", 512), 1, 8192));
        handle->n_ubatch = static_cast<uint32_t>(
            std::clamp<int64_t>(atelier_engine::optional_int(config, "n_ubatch", 256), 1, 8192));
        handle->add_special = atelier_engine::optional_bool(config, "add_special", true);

        init_backend();
        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = static_cast<int32_t>(
            atelier_engine::optional_int(config, "n_gpu_layers", 0));
        if (model_params.n_gpu_layers != 0 && !llama_supports_gpu_offload()) {
            throw std::runtime_error("llama GPU offload requires a visible GPU backend");
        }
        const auto load_mode = atelier_engine::optional_string(
            config, "load_mode", llama_load_mode_name(model_params.load_mode));
        if (load_mode != "auto" && load_mode != "none" && load_mode != "mmap" &&
            load_mode != "mlock" && load_mode != "mmap+mlock" && load_mode != "dio") {
            throw std::runtime_error("unsupported llama load_mode: " + load_mode);
        }
        model_params.load_mode = llama_load_mode_from_str(load_mode.c_str());
        const auto defaults = llama_context_default_params();
        handle->type_k = cache_type(config, "type_k", defaults.type_k);
        handle->type_v = cache_type(config, "type_v", defaults.type_v);
        handle->offload_kqv = atelier_engine::optional_bool(config, "offload_kqv", defaults.offload_kqv);

        std::vector<ggml_backend_dev_t> selected_devices;
        if (config.contains("devices") && !config["devices"].is_null()) {
            if (!config["devices"].is_array()) {
                throw std::runtime_error("llama devices must be an array of device names");
            }
            std::vector<std::string> available;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                const char * name = ggml_backend_dev_name(ggml_backend_dev_get(i));
                available.push_back(name == nullptr ? "" : name);
            }
            for (const auto & requested : config["devices"]) {
                if (!requested.is_string()) {
                    throw std::runtime_error("llama device name must be a string");
                }
                const std::string wanted = lowercase(requested.get<std::string>());
                bool found = false;
                for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                    ggml_backend_dev_t device = ggml_backend_dev_get(i);
                    const char * name = ggml_backend_dev_name(device);
                    const std::string actual = lowercase(name == nullptr ? "" : name);
                    if (actual == wanted) {
                        selected_devices.push_back(device);
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    std::string list;
                    for (const auto & name : available) {
                        if (!list.empty()) list += ", ";
                        list += name;
                    }
                    throw std::runtime_error(
                        "llama device not available: " + requested.get<std::string>() +
                        " (available: " + list + ")");
                }
            }
            selected_devices.push_back(nullptr);
            model_params.devices = selected_devices.data();
        }

        if (config.contains("split_mode") && !config["split_mode"].is_null()) {
            int split_mode = LLAMA_SPLIT_MODE_NONE;
            if (config["split_mode"].is_string()) {
                const std::string mode = lowercase(config["split_mode"].get<std::string>());
                if (mode == "none") {
                    split_mode = LLAMA_SPLIT_MODE_NONE;
                } else if (mode == "layer") {
                    split_mode = LLAMA_SPLIT_MODE_LAYER;
                } else if (mode == "row" || mode == "tensor") {
                    split_mode = LLAMA_SPLIT_MODE_ROW;
                } else {
                    throw std::runtime_error("unknown llama split_mode: " + mode);
                }
            } else if (config["split_mode"].is_number_integer()) {
                split_mode = config["split_mode"].get<int>();
            } else {
                throw std::runtime_error("llama split_mode must be a string or integer");
            }
            model_params.split_mode = static_cast<llama_split_mode>(split_mode);
        }

        model_params.main_gpu = static_cast<int32_t>(
            atelier_engine::optional_int(config, "main_gpu", model_params.main_gpu));

        std::vector<float> tensor_split_storage;
        if (config.contains("tensor_split") && !config["tensor_split"].is_null()) {
            if (!config["tensor_split"].is_array()) {
                throw std::runtime_error("llama tensor_split must be an array");
            }
            tensor_split_storage.assign(
                static_cast<size_t>(llama_max_devices()), 0.0f);
            size_t index = 0;
            for (const auto & value : config["tensor_split"]) {
                if (!value.is_number() || index >= tensor_split_storage.size()) {
                    throw std::runtime_error("invalid llama tensor_split entry");
                }
                tensor_split_storage[index++] = value.get<float>();
            }
            model_params.tensor_split = tensor_split_storage.data();
        }

        handle->model = llama_model_load_from_file(model_path.c_str(), model_params);
        if (handle->model == nullptr) {
            throw std::runtime_error("llama_model_load_from_file failed: " + model_path);
        }

        char description[256] = {};
        llama_model_desc(handle->model, description, sizeof(description));
        handle->model_desc = description;
        return handle.release();
    } catch (const std::exception & error) {
        atelier_engine::set_error(std::string("llama.cpp create failed: ") + error.what());
        return nullptr;
    } catch (...) {
        atelier_engine::set_error("llama.cpp create failed: unknown error");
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
        if (handle == nullptr || handle->model == nullptr) {
            throw std::runtime_error("llama.cpp handle is not loaded");
        }
        if (request_json == nullptr) {
            throw std::runtime_error("request_json is null");
        }
        const auto started = atelier_engine::Clock::now();
        const json request = json::parse(request_json);
        atelier_engine::check_fields(request, infer_parameters);
        const std::string prompt = atelier_engine::require_string(request, "prompt");
        const int64_t max_tokens = std::clamp<int64_t>(
            atelier_engine::optional_int(request, "max_tokens", 32), 1, 4096);
        const bool add_special =
            atelier_engine::optional_bool(request, "add_special", handle->add_special);

        const llama_vocab * vocab = llama_model_get_vocab(handle->model);
        const int32_t text_len = static_cast<int32_t>(prompt.size());
        const int32_t required = -llama_tokenize(
            vocab, prompt.data(), text_len, nullptr, 0, add_special, true);
        if (required <= 0) {
            throw std::runtime_error("llama_tokenize failed to compute prompt length");
        }
        std::vector<llama_token> prompt_tokens(static_cast<size_t>(required));
        const int32_t tokenized = llama_tokenize(
            vocab, prompt.data(), text_len, prompt_tokens.data(), required, add_special, true);
        if (tokenized < 0) {
            throw std::runtime_error("llama_tokenize failed");
        }
        prompt_tokens.resize(static_cast<size_t>(tokenized));
        if (prompt_tokens.empty()) {
            throw std::runtime_error("prompt produced no tokens");
        }
        if (prompt_tokens.size() > handle->ctx_size) {
            throw std::runtime_error("prompt exceeds configured context size");
        }
        if (static_cast<uint32_t>(prompt_tokens.size() + max_tokens + 4) > handle->ctx_size) {
            throw std::runtime_error("prompt plus max_tokens exceeds configured context size");
        }

        llama_context_params context_params = llama_context_default_params();
        context_params.n_ctx = handle->ctx_size;
        context_params.n_batch = std::max<uint32_t>(
            handle->n_batch, static_cast<uint32_t>(prompt_tokens.size()));
        context_params.n_ubatch = std::min(handle->n_ubatch, context_params.n_batch);
        context_params.n_threads = handle->threads;
        context_params.n_threads_batch = handle->threads;
        context_params.no_perf = true;
        context_params.type_k = handle->type_k;
        context_params.type_v = handle->type_v;
        context_params.offload_kqv = handle->offload_kqv;
        context_params.abort_callback = atelier_engine::abort_inference;
        context_params.abort_callback_data = const_cast<atelier_infer_control *>(control);

        llama_context * context = llama_init_from_model(handle->model, context_params);
        if (context == nullptr) {
            throw std::runtime_error("llama_init_from_model failed");
        }
        struct context_guard {
            llama_context * value;
            ~context_guard() { llama_free(value); }
        } context_guard{context};

        if (llama_model_has_encoder(handle->model)) {
            throw std::runtime_error("encoder-decoder llama.cpp models are not supported by this bridge");
        }

        llama_batch_ext * batch = llama_batch_ext_init(context);
        if (batch == nullptr) {
            throw std::runtime_error("llama_batch_ext_init failed");
        }
        struct batch_guard {
            llama_batch_ext * value;
            ~batch_guard() { llama_batch_ext_free(value); }
        } batch_guard{batch};

        llama_sampler_chain_params sampler_params = llama_sampler_chain_default_params();
        sampler_params.no_perf = true;
        llama_sampler * sampler = llama_sampler_chain_init(sampler_params);
        if (sampler == nullptr) {
            throw std::runtime_error("llama_sampler_chain_init failed");
        }
        struct sampler_guard {
            llama_sampler * value;
            ~sampler_guard() { llama_sampler_free(value); }
        } sampler_guard{sampler};
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());

        batch_set_tokens(
            batch, prompt_tokens.data(), static_cast<int32_t>(prompt_tokens.size()), 0);
        int32_t n_tokens = static_cast<int32_t>(prompt_tokens.size());
        llama_pos n_pos = 0;
        int64_t n_decode = 0;
        std::string generated_text;
        std::string stop_reason = "max_tokens";

        while (n_decode < max_tokens) {
            if (atelier_engine::stop_requested(control)) {
                throw std::runtime_error("inference stopped");
            }
            const int32_t processed =
                llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (processed != 0) {
                throw std::runtime_error(
                    "llama_process failed with code " + std::to_string(processed));
            }
            const llama_token next = llama_sampler_sample(sampler, context, -1);
            if (llama_vocab_is_eog(vocab, next)) {
                stop_reason = "eog";
                break;
            }
            const auto piece = token_to_piece(vocab, next);
            generated_text += piece;
            ++n_decode;
            atelier_engine::emit_chunk(control, piece);
            atelier_engine::emit_progress(control, 1, n_decode, max_tokens);
            n_pos += n_tokens;
            if (n_decode >= max_tokens) {
                stop_reason = "max_tokens";
                break;
            }
            batch_set_tokens(batch, &next, 1, n_pos);
            n_tokens = 1;
        }
        if (atelier_engine::stop_requested(control)) {
            throw std::runtime_error("inference stopped");
        }

        json result = {
            {"ok", true},
            {"backend", atelier_backend_name()},
            {"prompt", prompt},
            {"generated_text", generated_text},
            {"prompt_tokens", prompt_tokens.size()},
            {"generated_tokens", n_decode},
            {"stop_reason", stop_reason},
            {"threads", handle->threads},
            {"elapsed_ms", atelier_engine::elapsed_ms(started)},
            {"model", {
                {"description", handle->model_desc},
                {"size_bytes", llama_model_size(handle->model)},
                {"parameters", llama_model_n_params(handle->model)},
                {"context_size", handle->ctx_size}
            }}
        };
        *result_json = atelier_engine::malloc_json(result, json::error_handler_t::replace);
        if (*result_json == nullptr) {
            return atelier_engine::fail_json("out of memory while serializing llama.cpp result", result_json);
        }
        return 0;
    } catch (const std::exception & error) {
        return atelier_engine::fail_json(
            std::string("llama.cpp inference failed: ") + error.what(), result_json);
    } catch (...) {
        return atelier_engine::fail_json("llama.cpp inference failed: unknown error", result_json);
    }
}

}  // extern "C"
