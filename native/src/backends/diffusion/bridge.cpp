#include "atelier_backend_abi.h"
#include "common.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include "stable-diffusion.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using atelier_engine::json;

struct atelier_backend_handle {
    sd_ctx_t * context = nullptr;
    sd_dgl_ctx_t * dgl_context = nullptr;
    std::string model_path;
    std::string model_version;
    json defaults = json::object();

    ~atelier_backend_handle() {
        if (context != nullptr) {
            sd_ctx_free(context);
        }
        if (dgl_context != nullptr) {
            sd_dgl_ctx_free(dgl_context);
        }
    }
};

namespace {

std::string status_message(sd_status_t status, const std::string & action) {
    const char * detail = sd_get_last_error();
    return action + " failed (status=" + std::to_string(static_cast<int>(status)) + "): " +
           (detail == nullptr ? std::string("no detail") : std::string(detail));
}

void require_ok(sd_status_t status, const std::string & action) {
    if (status != SD_STATUS_OK) {
        throw std::runtime_error(status_message(status, action));
    }
}

void apply_extra_options(sd_opt_t * options, const json & extra) {
    if (extra.is_null()) {
        return;
    }
    if (!extra.is_object()) {
        throw std::runtime_error("options must be a JSON object");
    }
    for (auto it = extra.begin(); it != extra.end(); ++it) {
        const std::string key = it.key();
        const json & value = it.value();
        sd_status_t status = SD_STATUS_INVALID_ARGUMENT;
        if (value.is_boolean()) {
            status = sd_opt_set_bool(options, key.c_str(), value.get<bool>());
        } else if (value.is_number_integer()) {
            status = sd_opt_set_int(options, key.c_str(), value.get<int64_t>());
        } else if (value.is_number_float()) {
            status = sd_opt_set_float(options, key.c_str(), value.get<double>());
        } else if (value.is_string()) {
            status = sd_opt_set_string(options, key.c_str(), value.get<std::string>().c_str());
        } else {
            throw std::runtime_error("unsupported option value for: " + key);
        }
        require_ok(status, "sd option " + key);
    }
}

struct opt_guard {
    sd_opt_t * value = nullptr;
    ~opt_guard() { sd_opt_free(value); }
};

struct result_guard {
    sd_result_t * value = nullptr;
    ~result_guard() { sd_result_free(value); }
};

struct dgl_result_guard {
    sd_dgl_result_t * value = nullptr;
    ~dgl_result_guard() { sd_dgl_result_free(value); }
};

std::string dgl_setting_to_string(const json & value) {
    if (value.is_boolean()) {
        return value.get<bool>() ? "on" : "off";
    }
    if (value.is_number() || value.is_string()) {
        return value.is_string() ? value.get<std::string>() : value.dump();
    }
    throw std::runtime_error("DGL context setting must be a scalar");
}

json dgl_value_to_json(const sd_dgl_value_t * value) {
    if (value == nullptr) {
        return nullptr;
    }
    const sd_dgl_value_kind_t kind = sd_dgl_value_kind(value);
    switch (kind) {
        case SD_DGL_VALUE_BOOL: {
            bool result = false;
            if (sd_dgl_value_get_bool(value, &result) == SD_STATUS_OK) {
                return result;
            }
            break;
        }
        case SD_DGL_VALUE_INT: {
            int64_t result = 0;
            if (sd_dgl_value_get_int(value, &result) == SD_STATUS_OK) {
                return result;
            }
            break;
        }
        case SD_DGL_VALUE_NUMBER: {
            double result = 0.0;
            if (sd_dgl_value_get_number(value, &result) == SD_STATUS_OK) {
                return result;
            }
            break;
        }
        case SD_DGL_VALUE_STRING: {
            const char * text = nullptr;
            size_t size = 0;
            if (sd_dgl_value_get_string(value, &text, &size) == SD_STATUS_OK) {
                return std::string(text == nullptr ? "" : text, size);
            }
            break;
        }
        case SD_DGL_VALUE_TENSOR: {
            const sd_tensor_t * tensor = sd_dgl_value_tensor(value);
            if (tensor == nullptr) {
                return json({{"kind", "tensor"}, {"valid", false}});
            }
            json shape = json::array();
            for (size_t i = 0; i < sd_tensor_rank(tensor); ++i) {
                shape.push_back(sd_tensor_dim(tensor, i));
            }
            json result = {
                {"kind", "tensor"},
                {"dtype", static_cast<int>(sd_tensor_type(tensor))},
                {"shape", shape},
                {"bytes", sd_tensor_byte_size(tensor)}
            };
            const size_t elements = [&]() {
                size_t count = 1;
                for (size_t i = 0; i < sd_tensor_rank(tensor); ++i) {
                    count *= static_cast<size_t>(sd_tensor_dim(tensor, i));
                }
                return count;
            }();
            if (elements <= 16 && sd_tensor_data(tensor) != nullptr) {
                json values = json::array();
                for (size_t i = 0; i < elements; ++i) {
                    switch (sd_tensor_type(tensor)) {
                        case SD_TENSOR_U8:
                            values.push_back(static_cast<const uint8_t *>(sd_tensor_data(tensor))[i]);
                            break;
                        case SD_TENSOR_I32:
                            values.push_back(static_cast<const int32_t *>(sd_tensor_data(tensor))[i]);
                            break;
                        case SD_TENSOR_I64:
                            values.push_back(static_cast<const int64_t *>(sd_tensor_data(tensor))[i]);
                            break;
                        case SD_TENSOR_F32:
                            values.push_back(static_cast<const float *>(sd_tensor_data(tensor))[i]);
                            break;
                        case SD_TENSOR_F64:
                            values.push_back(static_cast<const double *>(sd_tensor_data(tensor))[i]);
                            break;
                        default:
                            break;
                    }
                    if (values.size() <= i) {
                        break;
                    }
                }
                result["values"] = values;
            }
            return result;
        }
        case SD_DGL_VALUE_LIST: {
            json items = json::array();
            const size_t count = sd_dgl_value_count(value);
            for (size_t i = 0; i < count; ++i) {
                items.push_back(dgl_value_to_json(sd_dgl_value_at(value, i)));
            }
            return items;
        }
        case SD_DGL_VALUE_DICT: {
            json fields = json::object();
            const size_t count = sd_dgl_value_count(value);
            for (size_t i = 0; i < count; ++i) {
                const sd_dgl_value_t * field = sd_dgl_value_at(value, i);
                const char * name = sd_dgl_value_name(field);
                if (name != nullptr) {
                    fields[name] = dgl_value_to_json(field);
                }
            }
            return fields;
        }
        case SD_DGL_VALUE_BYTES: {
            const void * data = nullptr;
            size_t size = 0;
            if (sd_dgl_value_get_bytes(value, &data, &size) == SD_STATUS_OK) {
                return json({{"kind", "bytes"}, {"bytes", size}});
            }
            break;
        }
        default:
            break;
    }
    return json({{"kind", static_cast<int>(kind)}});
}

void apply_dgl_settings(sd_dgl_ctx_t * context, const json & settings) {
    if (settings.is_null()) {
        return;
    }
    if (!settings.is_object()) {
        throw std::runtime_error("dgl_settings must be a JSON object");
    }
    for (auto it = settings.begin(); it != settings.end(); ++it) {
        const std::string value = dgl_setting_to_string(it.value());
        if (!sd_dgl_ctx_set(context, it.key().c_str(), value.c_str())) {
            throw std::runtime_error("sd_dgl_ctx_set failed for " + it.key() + ": " +
                                     std::string(sd_get_last_error() == nullptr ? "" : sd_get_last_error()));
        }
    }
}

void run_dgl_preload(sd_dgl_ctx_t * context, const json & config) {
    if (!config.contains("dgl_preload_script") || config["dgl_preload_script"].is_null()) {
        return;
    }
    if (!config["dgl_preload_script"].is_string()) {
        throw std::runtime_error("dgl_preload_script must be a string");
    }
    const std::string source = config["dgl_preload_script"].get<std::string>();
    dgl_result_guard result;
    const sd_status_t status = sd_dgl_run(context, source.c_str(), nullptr, 0, &result.value);
    if (status != SD_STATUS_OK) {
        throw std::runtime_error(status_message(status, "sd_dgl_run preload"));
    }
}

}  // namespace

namespace {

const atelier_engine::Parameters load_parameters = {
    {"model_path", "string", true},
    {"defaults", "object"},
    {"unit_mode", "string"},
    {"dgl_settings", "object"},
    {"dgl_preload_script", "string"},
    {"model_version", "string"},
    {"n_threads", "integer"},
    {"context_options", "object"}
};

const atelier_engine::Parameters infer_dgl_parameters = {
    {"dgl_script", "string", true},
    {"dgl_inputs", "array"}
};

const atelier_engine::Parameters infer_parameters = {
    {"prompt", "string", true},
    {"negative_prompt", "string"},
    {"output_path", "string", true},
    {"width", "integer"},
    {"height", "integer"},
    {"seed", "integer"},
    {"steps", "integer"},
    {"cfg_scale", "number"},
    {"options", "object"}
};

}  // namespace

extern "C" {

int atelier_backend_contract(char ** result_json) {
    return atelier_engine::write_contract(result_json, {{"load", load_parameters}, {"infer_dgl", infer_dgl_parameters}, {"infer", infer_parameters}});
}


uint32_t atelier_backend_abi_version(void) {
    return ATELIER_BACKEND_ABI_VERSION;
}

const char * atelier_backend_name(void) {
    return "stable-diffusion.cpp";
}

const char * atelier_backend_version(void) {
    return "master-43c763e";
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
        if (config_json == nullptr) {
            throw std::runtime_error("config_json is null");
        }
        const json config = json::parse(config_json);
        atelier_engine::check_fields(config, load_parameters);
        auto handle = std::make_unique<atelier_backend_handle>();
        handle->model_path = atelier_engine::require_string(config, "model_path");
        handle->defaults = config.value("defaults", json::object());

        const auto mode = atelier_engine::optional_string(config, "unit_mode");
        if (!mode.empty() && mode != "dgl") {
            throw std::runtime_error("unsupported diffusion unit_mode: " + mode);
        }
        if (mode == "dgl") {
            handle->dgl_context = sd_dgl_ctx_create();
            if (handle->dgl_context == nullptr) {
                const char * detail = sd_get_last_error();
                throw std::runtime_error(std::string("sd_dgl_ctx_create failed: ") +
                                         (detail == nullptr ? "no detail" : detail));
            }
            apply_dgl_settings(handle->dgl_context, config.value("dgl_settings", json::object()));
            run_dgl_preload(handle->dgl_context, config);
            handle->model_version = config.value("model_version", "stable-diffusion.cpp DGL unit context");
            return handle.release();
        }

        opt_guard ctx_options{sd_ctx_opt_create()};
        if (ctx_options.value == nullptr) {
            throw std::runtime_error("sd_ctx_opt_create failed");
        }
        require_ok(
            sd_opt_set_string(ctx_options.value, "model_path", handle->model_path.c_str()),
            "sd option model_path");
        require_ok(
            sd_opt_set_int(
                ctx_options.value,
                "n_threads",
                std::clamp<int64_t>(
                    atelier_engine::optional_int(config, "n_threads", 6), 1, 256)),
            "sd option n_threads");
        apply_extra_options(ctx_options.value, config.value("context_options", json::object()));
        require_ok(
            sd_ctx_create(ctx_options.value, &handle->context), "sd_ctx_create");
        const char * version = sd_get_model_version_name(handle->context);
        handle->model_version = version == nullptr ? std::string() : std::string(version);
        return handle.release();
    } catch (const std::exception & error) {
        atelier_engine::set_error(std::string("stable-diffusion.cpp create failed: ") + error.what());
        return nullptr;
    } catch (...) {
        atelier_engine::set_error("stable-diffusion.cpp create failed: unknown error");
        return nullptr;
    }
}

int atelier_backend_infer(
    atelier_backend_handle * handle,
    const char * request_json,
    char ** result_json) {
    atelier_engine::last_error.clear();
    try {
        if (handle == nullptr ||
            (handle->context == nullptr && handle->dgl_context == nullptr)) {
            throw std::runtime_error("stable-diffusion.cpp handle is not loaded");
        }
        if (request_json == nullptr) {
            throw std::runtime_error("request_json is null");
        }
        const auto started = atelier_engine::Clock::now();

        if (handle->dgl_context != nullptr) {
            const json request = json::parse(request_json);
            if (!request.is_object()) {
                throw std::runtime_error("DGL request must be a JSON object");
            }
            atelier_engine::check_fields(request, infer_dgl_parameters);
            const std::string source = atelier_engine::require_string(request, "dgl_script");
            std::vector<sd_dgl_input_t> inputs;
            std::vector<std::string> input_names;
            std::vector<std::string> input_strings;
            if (request.contains("dgl_inputs") && !request["dgl_inputs"].is_null()) {
                if (!request["dgl_inputs"].is_array()) {
                    throw std::runtime_error("dgl_inputs must be an array");
                }
                const size_t count = request["dgl_inputs"].size();
                inputs.resize(count);
                input_names.reserve(count);
                input_strings.reserve(count);
                for (size_t i = 0; i < count; ++i) {
                    const json & item = request["dgl_inputs"][i];
                    input_names.push_back(atelier_engine::require_string(item, "name"));
                    const std::string kind = atelier_engine::require_string(item, "kind");
                    if (kind != "string") {
                        throw std::runtime_error(
                            "DGL bridge currently supports only string dgl_inputs");
                    }
                    input_strings.push_back(atelier_engine::require_string(item, "value"));
                    inputs[i] = {};
                    inputs[i].name = input_names.back().c_str();
                    inputs[i].kind = SD_DGL_INPUT_STRING;
                    inputs[i].value.string = input_strings.back().c_str();
                }
            }
            dgl_result_guard result;
            const sd_status_t status = sd_dgl_run(
                handle->dgl_context,
                source.c_str(),
                inputs.empty() ? nullptr : inputs.data(),
                inputs.size(),
                &result.value);
            if (status != SD_STATUS_OK) {
                throw std::runtime_error(status_message(status, "sd_dgl_run"));
            }
            const char * result_type = sd_dgl_result_type(result.value);
            json output = {
                {"ok", true},
                {"backend", atelier_backend_name()},
                {"model_path", handle->model_path},
                {"model_version", handle->model_version},
                {"unit_mode", "dgl"},
                {"dgl_result_type", result_type == nullptr ? "" : result_type},
                {"dgl_result", dgl_value_to_json(sd_dgl_result_root(result.value))},
                {"elapsed_ms", atelier_engine::elapsed_ms(started)}
            };
            *result_json = atelier_engine::malloc_json(output);
            if (*result_json == nullptr) {
                return atelier_engine::fail_json(
                    "out of memory while serializing stable-diffusion.cpp DGL result", result_json);
            }
            return 0;
        }

        json request = json::parse(request_json);
        json merged = handle->defaults;
        if (!merged.is_object()) {
            merged = json::object();
        }
        if (!request.is_object()) {
            throw std::runtime_error("request must be a JSON object");
        }
        for (auto it = request.begin(); it != request.end(); ++it) {
            merged[it.key()] = it.value();
        }

        atelier_engine::check_fields(merged, infer_parameters);
        const std::string prompt = atelier_engine::require_string(merged, "prompt");
        const std::string negative_prompt =
            atelier_engine::optional_string(merged, "negative_prompt", "");
        const std::string output_path =
            atelier_engine::require_string(merged, "output_path");
        const int64_t width = std::clamp<int64_t>(
            atelier_engine::optional_int(merged, "width", 512), 64, 4096);
        const int64_t height = std::clamp<int64_t>(
            atelier_engine::optional_int(merged, "height", 512), 64, 4096);
        const int64_t seed = atelier_engine::optional_int(merged, "seed", 42);
        const int64_t steps = std::clamp<int64_t>(
            atelier_engine::optional_int(merged, "steps", 1), 1, 256);
        double cfg_scale = 1.0;
        if (merged.contains("cfg_scale")) {
            if (!merged["cfg_scale"].is_number()) {
                throw std::runtime_error("cfg_scale must be a number");
            }
            cfg_scale = merged["cfg_scale"].get<double>();
        }

        opt_guard image_options{sd_img_gen_opt_create()};
        if (image_options.value == nullptr) {
            throw std::runtime_error("sd_img_gen_opt_create failed");
        }
        require_ok(sd_opt_set_string(image_options.value, "prompt", prompt.c_str()), "sd option prompt");
        require_ok(
            sd_opt_set_string(image_options.value, "negative_prompt", negative_prompt.c_str()),
            "sd option negative_prompt");
        require_ok(sd_opt_set_int(image_options.value, "width", width), "sd option width");
        require_ok(sd_opt_set_int(image_options.value, "height", height), "sd option height");
        require_ok(sd_opt_set_int(image_options.value, "seed", seed), "sd option seed");
        require_ok(sd_opt_set_int(image_options.value, "sample.steps", steps), "sd option sample.steps");
        require_ok(
            sd_opt_set_float(image_options.value, "sample.guidance.txt_cfg", cfg_scale),
            "sd option sample.guidance.txt_cfg");
        apply_extra_options(image_options.value, merged.value("options", json::object()));

        result_guard result;
        require_ok(
            sd_generate_image(handle->context, image_options.value, &result.value),
            "sd_generate_image");
        const size_t image_count = sd_result_get_image_count(result.value);
        if (image_count == 0) {
            throw std::runtime_error("sd_generate_image returned no image");
        }
        const sd_tensor_t * image = sd_result_get_image(result.value, 0);
        if (image == nullptr || sd_tensor_type(image) != SD_TENSOR_U8 || sd_tensor_rank(image) != 3) {
            throw std::runtime_error("sd image tensor has unexpected type or rank");
        }
        const int64_t channels = sd_tensor_dim(image, 0);
        const int64_t tensor_width = sd_tensor_dim(image, 1);
        const int64_t tensor_height = sd_tensor_dim(image, 2);
        if (channels != 3 || tensor_width <= 0 || tensor_height <= 0) {
            throw std::runtime_error("sd image tensor has unexpected shape");
        }
        const size_t byte_size = sd_tensor_byte_size(image);
        const size_t expected =
            static_cast<size_t>(channels * tensor_width * tensor_height);
        if (byte_size != expected) {
            throw std::runtime_error("sd image tensor byte size does not match its shape");
        }
        const auto * pixels = static_cast<const uint8_t *>(sd_tensor_data(image));
        const int w = static_cast<int>(tensor_width);
        const int h = static_cast<int>(tensor_height);
        std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t source = 3u * (static_cast<size_t>(x) + static_cast<size_t>(w) * y);
                const size_t target = 3u * (static_cast<size_t>(y) * w + x);
                rgb[target + 0] = pixels[source + 0];
                rgb[target + 1] = pixels[source + 1];
                rgb[target + 2] = pixels[source + 2];
            }
        }
        if (stbi_write_png(output_path.c_str(), w, h, 3, rgb.data(), w * 3) == 0) {
            throw std::runtime_error("stbi_write_png failed: " + output_path);
        }

        json result_json_value = {
            {"ok", true},
            {"backend", atelier_backend_name()},
            {"model_path", handle->model_path},
            {"model_version", handle->model_version},
            {"prompt", prompt},
            {"width", tensor_width},
            {"height", tensor_height},
            {"seed", seed},
            {"steps", steps},
            {"cfg_scale", cfg_scale},
            {"image_count", image_count},
            {"output_path", output_path},
            {"elapsed_ms", atelier_engine::elapsed_ms(started)}
        };
        *result_json = atelier_engine::malloc_json(result_json_value);
        if (*result_json == nullptr) {
            return atelier_engine::fail_json(
                "out of memory while serializing stable-diffusion.cpp result", result_json);
        }
        return 0;
    } catch (const std::exception & error) {
        return atelier_engine::fail_json(
            std::string("stable-diffusion.cpp inference failed: ") + error.what(), result_json);
    } catch (...) {
        return atelier_engine::fail_json(
            "stable-diffusion.cpp inference failed: unknown error", result_json);
    }
}

}  // extern "C"
