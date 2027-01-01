#include "atelier_backend_abi.h"
#include "common.h"

#include "onnxruntime_cxx_api.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using atelier_engine::json;

struct atelier_backend_handle {
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
    std::string model_path;
    int32_t threads = 4;
};

namespace {

std::string dtype_name(ONNXTensorElementDataType type) {
    switch (type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return "float32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return "float64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return "int64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return "int32";
        default: return "unsupported";
    }
}

json summarize_floats(const float * data, size_t count, bool include_values) {
    json result = json::object();
    result["count"] = count;
    if (count > 0) {
        double sum = 0.0;
        float minimum = data[0];
        float maximum = data[0];
        for (size_t i = 0; i < count; ++i) {
            sum += data[i];
            minimum = std::min(minimum, data[i]);
            maximum = std::max(maximum, data[i]);
        }
        result["min"] = minimum;
        result["max"] = maximum;
        result["mean"] = sum / static_cast<double>(count);
    }
    if (include_values) {
        json values = json::array();
        const size_t limit = std::min<size_t>(count, 1024);
        for (size_t i = 0; i < limit; ++i) {
            values.push_back(data[i]);
        }
        result["values"] = std::move(values);
        result["values_truncated"] = count > limit;
    }
    return result;
}

json describe_output(const Ort::Value & value) {
    const auto info = value.GetTensorTypeAndShapeInfo();
    const auto type = info.GetElementType();
    const auto shape = info.GetShape();
    const size_t count = info.GetElementCount();
    json output = {
        {"shape", shape},
        {"dtype", dtype_name(type)},
        {"count", count}
    };
    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        output.update(summarize_floats(value.GetTensorData<float>(), count, true));
    } else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 && count <= 1024) {
        json values = json::array();
        const int64_t * data = value.GetTensorData<int64_t>();
        for (size_t i = 0; i < count; ++i) {
            values.push_back(data[i]);
        }
        output["values"] = std::move(values);
    } else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 && count <= 1024) {
        json values = json::array();
        const int32_t * data = value.GetTensorData<int32_t>();
        for (size_t i = 0; i < count; ++i) {
            values.push_back(data[i]);
        }
        output["values"] = std::move(values);
    }
    return output;
}

}  // namespace

namespace {

const atelier_engine::Parameters load_parameters = {
    {"model_path", "string", true},
    {"threads", "integer"}
};

const atelier_engine::Parameters infer_parameters = {
    {"input_name", "string"},
    {"shape", "array", true},
    {"data", "array", true}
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
    return "onnxruntime";
}

const char * atelier_backend_version(void) {
    return "1.32.0";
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
        handle->threads = static_cast<int32_t>(
            std::clamp<int64_t>(atelier_engine::optional_int(config, "threads", 4), 1, 256));

        handle->env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "atelier-engines-rs");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(handle->threads);
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        const std::filesystem::path model_path =
            std::filesystem::u8path(handle->model_path);
        handle->session = std::make_unique<Ort::Session>(
            *handle->env, model_path.c_str(), options);
        return handle.release();
    } catch (const std::exception & error) {
        atelier_engine::set_error(std::string("onnxruntime create failed: ") + error.what());
        return nullptr;
    } catch (...) {
        atelier_engine::set_error("onnxruntime create failed: unknown error");
        return nullptr;
    }
}

// Optional ABI v1 extension: inspect input/output metadata without keeping a
// session. Only the ONNX adapter exports this symbol; BackendLibrary treats
// it as optional and model-plan discovery reports UnsupportedModelContract
// on adapters that do not provide it.
int atelier_backend_describe_model(const char * model_path, char ** result_json) {
    atelier_engine::last_error.clear();
    try {
        if (model_path == nullptr) {
            throw std::runtime_error("model_path is null");
        }
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "atelier-engines-rs-probe");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        const std::filesystem::path path = std::filesystem::u8path(model_path);
        Ort::Session session(env, path.c_str(), options);
        Ort::AllocatorWithDefaultOptions allocator;

        auto collect = [&](bool inputs) {
            json items = json::array();
            const size_t count = inputs ? session.GetInputCount() : session.GetOutputCount();
            for (size_t i = 0; i < count; ++i) {
                auto name_alloc = inputs
                    ? session.GetInputNameAllocated(i, allocator)
                    : session.GetOutputNameAllocated(i, allocator);
                auto type_info = inputs
                    ? session.GetInputTypeInfo(i)
                    : session.GetOutputTypeInfo(i);
                const auto tensor = type_info.GetTensorTypeAndShapeInfo();
                items.push_back(json({
                    {"name", std::string(name_alloc.get())},
                    {"dtype", dtype_name(tensor.GetElementType())},
                    {"shape", tensor.GetShape()}
                }));
            }
            return items;
        };

        json value = {
            {"ok", true},
            {"model_path", std::string(model_path)},
            {"inputs", collect(true)},
            {"outputs", collect(false)}
        };
        *result_json = atelier_engine::malloc_json(value);
        if (*result_json == nullptr) {
            return atelier_engine::fail_json(
                "out of memory while serializing ONNX model metadata", result_json);
        }
        return 0;
    } catch (const std::exception & error) {
        return atelier_engine::fail_json(
            std::string("onnxruntime describe_model failed: ") + error.what(), result_json);
    } catch (...) {
        return atelier_engine::fail_json(
            "onnxruntime describe_model failed: unknown error", result_json);
    }
}

int atelier_backend_infer(
    atelier_backend_handle * handle,
    const char * request_json,
    char ** result_json) {
    atelier_engine::last_error.clear();
    try {
        if (handle == nullptr || handle->session == nullptr) {
            throw std::runtime_error("onnxruntime handle is not loaded");
        }
        if (request_json == nullptr) {
            throw std::runtime_error("request_json is null");
        }
        const auto started = atelier_engine::Clock::now();
        const json request = json::parse(request_json);
        atelier_engine::check_fields(request, infer_parameters);
        Ort::AllocatorWithDefaultOptions allocator;

        std::string input_name = atelier_engine::optional_string(request, "input_name", "");
        if (input_name.empty()) {
            auto allocated = handle->session->GetInputNameAllocated(0, allocator);
            input_name = allocated.get();
        }
        if (!request.contains("shape") || !request["shape"].is_array() ||
            !request.contains("data") || !request["data"].is_array()) {
            throw std::runtime_error("request needs array fields shape and data");
        }
        std::vector<int64_t> shape;
        size_t expected_count = 1;
        for (const auto & dimension : request["shape"]) {
            if (!dimension.is_number_integer() || dimension.get<int64_t>() <= 0) {
                throw std::runtime_error("shape entries must be positive integers");
            }
            shape.push_back(dimension.get<int64_t>());
            const auto extent = static_cast<uint64_t>(shape.back());
            if (extent > std::numeric_limits<size_t>::max() / expected_count) {
                throw std::runtime_error("shape product is out of range");
            }
            expected_count *= static_cast<size_t>(extent);
        }
        std::vector<float> input_data;
        input_data.reserve(request["data"].size());
        for (const auto & value : request["data"]) {
            if (!value.is_number()) {
                throw std::runtime_error("data entries must be numbers");
            }
            input_data.push_back(value.get<float>());
        }
        if (input_data.size() != expected_count) {
            throw std::runtime_error(
                "data length does not match shape product (expected " +
                std::to_string(expected_count) + ", got " +
                std::to_string(input_data.size()) + ")");
        }

        Ort::MemoryInfo memory_info =
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<Ort::Value> inputs;
        inputs.push_back(Ort::Value::CreateTensor<float>(
            memory_info,
            input_data.data(),
            input_data.size(),
            shape.data(),
            shape.size()));

        std::vector<std::string> output_names;
        std::vector<Ort::AllocatedStringPtr> output_name_allocations;
        const size_t output_count = handle->session->GetOutputCount();
        for (size_t i = 0; i < output_count; ++i) {
            auto name = handle->session->GetOutputNameAllocated(i, allocator);
            output_names.emplace_back(name.get());
            output_name_allocations.push_back(std::move(name));
        }
        std::vector<const char *> output_name_pointers;
        for (const auto & name : output_names) {
            output_name_pointers.push_back(name.c_str());
        }
        const char * input_names[] = {input_name.c_str()};
        std::vector<Ort::Value> outputs = handle->session->Run(
            Ort::RunOptions{nullptr},
            input_names,
            inputs.data(),
            inputs.size(),
            output_name_pointers.data(),
            output_name_pointers.size());

        json output_array = json::array();
        for (size_t i = 0; i < outputs.size(); ++i) {
            json description = describe_output(outputs[i]);
            description["name"] = output_names[i];
            output_array.push_back(std::move(description));
        }

        json result_value = {
            {"ok", true},
            {"backend", atelier_backend_name()},
            {"model_path", handle->model_path},
            {"input_name", input_name},
            {"input_shape", shape},
            {"input_count", input_data.size()},
            {"outputs", std::move(output_array)},
            {"threads", handle->threads},
            {"elapsed_ms", atelier_engine::elapsed_ms(started)}
        };
        *result_json = atelier_engine::malloc_json(result_value);
        if (*result_json == nullptr) {
            return atelier_engine::fail_json(
                "out of memory while serializing onnxruntime result", result_json);
        }
        return 0;
    } catch (const std::exception & error) {
        return atelier_engine::fail_json(
            std::string("onnxruntime inference failed: ") + error.what(), result_json);
    } catch (...) {
        return atelier_engine::fail_json("onnxruntime inference failed: unknown error", result_json);
    }
}

}  // extern "C"
