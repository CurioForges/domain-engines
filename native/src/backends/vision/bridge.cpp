#include "atelier_backend_abi.h"
#include "common.h"

#include "visp/image.h"
#include "visp/ml.h"
#include "visp/vision.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using atelier_engine::json;

struct atelier_backend_handle {
    std::unique_ptr<visp::backend_device> backend;
    std::optional<visp::sam_model> model;
    std::string model_path;
    std::string backend_name;
};

namespace {

visp::backend_device make_backend(const std::string & name, int threads) {
    visp::backend_device device = visp::backend_init();
    if (name == "cpu") {
        device = visp::backend_init(visp::backend_type::cpu);
    } else if (name == "vulkan") {
        device = visp::backend_init(visp::backend_type::vulkan);
    } else if (name == "gpu") {
        device = visp::backend_init(visp::backend_type::gpu);
    } else if (name != "auto" && name != "best") {
        throw std::runtime_error("unknown vision.cpp backend: " + name);
    }
    if (!device) {
        throw std::runtime_error("vision.cpp backend is unavailable: " + name);
    }
    visp::backend_set_n_threads(device, threads);
    return device;
}

int read_coordinate(const json & array, size_t index) {
    if (!array.is_array() || array.size() <= index || !array[index].is_number_integer()) {
        throw std::runtime_error("coordinate array contains a non-integer value");
    }
    return array[index].get<int>();
}

}  // namespace

namespace {

const atelier_engine::Parameters load_parameters = {
    {"model_path", "string", true},
    {"backend", "string"},
    {"threads", "integer"}
};

const atelier_engine::Parameters infer_parameters = {
    {"image_path", "string", true},
    {"output_path", "string", true},
    {"box", "array"},
    {"point", "array"}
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
    return "vision.cpp";
}

const char * atelier_backend_version(void) {
    return "0.3.0";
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
        handle->backend_name =
            atelier_engine::optional_string(config, "backend", "cpu");
        const int threads = static_cast<int>(std::clamp<int64_t>(
            atelier_engine::optional_int(config, "threads", 4), 1, 256));
        handle->backend =
            std::make_unique<visp::backend_device>(make_backend(handle->backend_name, threads));
        handle->model.emplace(visp::sam_load_model(handle->model_path.c_str(), *handle->backend));
        return handle.release();
    } catch (const std::exception & error) {
        atelier_engine::set_error(std::string("vision.cpp create failed: ") + error.what());
        return nullptr;
    } catch (...) {
        atelier_engine::set_error("vision.cpp create failed: unknown error");
        return nullptr;
    }
}

int atelier_backend_infer(
    atelier_backend_handle * handle,
    const char * request_json,
    char ** result_json) {
    atelier_engine::last_error.clear();
    try {
        if (handle == nullptr || !handle->model.has_value()) {
            throw std::runtime_error("vision.cpp handle is not loaded");
        }
        if (request_json == nullptr) {
            throw std::runtime_error("request_json is null");
        }
        const auto started = atelier_engine::Clock::now();
        const json request = json::parse(request_json);
        atelier_engine::check_fields(request, infer_parameters);
        const std::string image_path =
            atelier_engine::require_string(request, "image_path");
        const std::string output_path =
            atelier_engine::require_string(request, "output_path");

        visp::image_data input = visp::image_load(image_path.c_str());
        visp::sam_model & model = *handle->model;
        visp::sam_encode(model, visp::image_view(input));

        visp::image_data mask = visp::image_alloc({0, 0}, visp::image_format::alpha_u8);
        std::string prompt_type;
        json prompt_echo = json::object();
        if (request.contains("box")) {
            const json & box = request["box"];
            if (!box.is_array() || box.size() != 4) {
                throw std::runtime_error("box must be [x0, y0, x1, y1]");
            }
            const visp::box_2d value{
                {read_coordinate(box, 0), read_coordinate(box, 1)},
                {read_coordinate(box, 2), read_coordinate(box, 3)}};
            mask = visp::sam_compute(model, value);
            prompt_type = "box";
            prompt_echo = box;
        } else if (request.contains("point")) {
            const json & point = request["point"];
            if (!point.is_array() || point.size() != 2) {
                throw std::runtime_error("point must be [x, y]");
            }
            const visp::i32x2 value{read_coordinate(point, 0), read_coordinate(point, 1)};
            mask = visp::sam_compute(model, value);
            prompt_type = "point";
            prompt_echo = point;
        } else {
            throw std::runtime_error("request needs either a box or point prompt");
        }

        const visp::image_view mask_view(mask);
        const int channels = visp::n_channels(mask_view);
        const int width = mask.extent[0];
        const int height = mask.extent[1];
        visp::image_save(mask_view, output_path.c_str());

        const auto bytes = mask_view.as_bytes();
        const size_t stride = mask_view.stride;
        size_t positive_pixels = 0;
        if (channels == 1) {
            for (int y = 0; y < height; ++y) {
                const uint8_t * row = bytes.data() + static_cast<size_t>(y) * stride;
                for (int x = 0; x < width; ++x) {
                    if (row[x] > 0) {
                        ++positive_pixels;
                    }
                }
            }
        }
        const size_t total_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
        const double mask_ratio =
            total_pixels == 0 ? 0.0 : static_cast<double>(positive_pixels) / total_pixels;

        json result_value = {
            {"ok", true},
            {"backend", atelier_backend_name()},
            {"model_path", handle->model_path},
            {"image_path", image_path},
            {"output_path", output_path},
            {"prompt_type", prompt_type},
            {"prompt", prompt_echo},
            {"input_width", input.extent[0]},
            {"input_height", input.extent[1]},
            {"width", width},
            {"height", height},
            {"mask_channels", channels},
            {"positive_pixels", positive_pixels},
            {"total_pixels", total_pixels},
            {"mask_ratio", mask_ratio},
            {"backend_type", std::string(visp::to_string(handle->backend->type()))},
            {"elapsed_ms", atelier_engine::elapsed_ms(started)}
        };
        *result_json = atelier_engine::malloc_json(result_value);
        if (*result_json == nullptr) {
            return atelier_engine::fail_json(
                "out of memory while serializing vision.cpp result", result_json);
        }
        return 0;
    } catch (const std::exception & error) {
        return atelier_engine::fail_json(
            std::string("vision.cpp inference failed: ") + error.what(), result_json);
    } catch (...) {
        return atelier_engine::fail_json("vision.cpp inference failed: unknown error", result_json);
    }
}

}  // extern "C"
