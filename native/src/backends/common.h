#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <stdexcept>
#include <iterator>
#include <initializer_list>
#include <limits>
#include <string_view>
#include <vector>

namespace atelier_engine {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

inline thread_local std::string last_error;

inline void set_error(const std::string & message) {
    last_error = message;
}

inline char * malloc_json(const json & value,
                          json::error_handler_t utf8 = json::error_handler_t::strict) {
    const std::string text = value.dump(-1, ' ', false, utf8);
    auto * out = static_cast<char *>(std::malloc(text.size() + 1));
    if (out == nullptr) {
        return nullptr;
    }
    std::memcpy(out, text.data(), text.size());
    out[text.size()] = '\0';
    return out;
}

inline int fail_json(const std::string & message, char ** out_json) {
    set_error(message);
    if (out_json != nullptr) {
        json body = {{"ok", false}, {"error", message}};
        *out_json = malloc_json(body);
        if (*out_json == nullptr) {
            return 2;
        }
    }
    return 1;
}

struct Parameter {
    std::string_view name;
    const char * type;
    bool required = false;
};

using Parameters = std::initializer_list<Parameter>;

inline void check_fields(const json & object, Parameters fields) {
    if (!object.is_object()) {
        throw std::runtime_error("native parameters must be a JSON object");
    }
    for (auto item = object.begin(); item != object.end(); ++item) {
        if (std::none_of(fields.begin(), fields.end(), [&](const Parameter & field) {
                return field.name == item.key();
            })) {
            throw std::runtime_error("unsupported native parameter: " + item.key());
        }
    }
}

struct ParameterScope {
    const char * name;
    Parameters fields;
};

struct InferenceCapabilities {
    bool progress = false;
    bool cooperative_stop = false;
    bool stream = false;
};

inline int write_contract(char ** output, std::initializer_list<ParameterScope> scopes,
                          InferenceCapabilities capabilities = {}) {
    try {
        json parameters = json::object();
        for (const auto & scope : scopes) {
            json fields = json::object();
            for (const auto & field : scope.fields) {
                fields[std::string(field.name)] = {{"type", field.type}, {"required", field.required}};
            }
            parameters[scope.name] = std::move(fields);
        }
        *output = malloc_json({
            {"inference", {
                {"progress", capabilities.progress},
                {"cooperative_stop", capabilities.cooperative_stop},
                {"stream", capabilities.stream}
            }},
            {"parameters", std::move(parameters)}
        });
        return *output == nullptr ? fail_json("cannot serialize native contract", output) : 0;
    } catch (const std::exception & error) {
        return fail_json(error.what(), output);
    } catch (...) {
        return fail_json("native contract failed", output);
    }
}

inline bool stop_requested(const atelier_infer_control * control) {
    return control != nullptr && control->stop(control->user) != 0;
}

inline bool abort_inference(void * user) {
    return stop_requested(static_cast<const atelier_infer_control *>(user));
}

inline void emit_progress(const atelier_infer_control * control, uint32_t kind,
                          uint64_t completed, uint64_t total) {
    if (control != nullptr) {
        control->emit(control->user, kind, completed, total, nullptr, 0);
    }
}

inline void emit_chunk(const atelier_infer_control * control, const std::string & data) {
    if (control != nullptr) {
        control->emit(control->user, 3, 0, 0,
                      reinterpret_cast<const uint8_t *>(data.data()), data.size());
    }
}

inline std::string require_string(const json & object, const char * key) {
    if (!object.contains(key) || !object[key].is_string()) {
        throw std::runtime_error(std::string("missing string field: ") + key);
    }
    const auto value = object[key].get<std::string>();
    if (value.empty()) {
        throw std::runtime_error(std::string("empty string field: ") + key);
    }
    return value;
}

inline int64_t optional_int(const json & object, const char * key, int64_t fallback) {
    if (!object.contains(key) || object[key].is_null()) {
        return fallback;
    }
    if (!object[key].is_number_integer()) {
        throw std::runtime_error(std::string("expected integer field: ") + key);
    }
    return object[key].get<int64_t>();
}

inline bool optional_bool(const json & object, const char * key, bool fallback) {
    if (!object.contains(key) || object[key].is_null()) {
        return fallback;
    }
    if (!object[key].is_boolean()) {
        throw std::runtime_error(std::string("expected boolean field: ") + key);
    }
    return object[key].get<bool>();
}

inline std::string optional_string(const json & object, const char * key, const std::string & fallback = {}) {
    if (!object.contains(key) || object[key].is_null()) {
        return fallback;
    }
    if (!object[key].is_string()) {
        throw std::runtime_error(std::string("expected string field: ") + key);
    }
    return object[key].get<std::string>();
}

inline double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

inline uint16_t le16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t le32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

struct WavAudio {
    std::vector<float> samples;  // mono
    int sample_rate = 0;
    int original_sample_rate = 0;
    int source_channels = 0;
    int source_bits = 0;
    size_t source_frames = 0;
};

inline bool read_wav_mono(
    const std::string & path,
    int target_rate,
    WavAudio & out,
    std::string & error) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        error = "unable to open WAV file: " + path;
        return false;
    }
    std::vector<uint8_t> bytes(
        (std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
        std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
        error = "not a RIFF/WAVE file: " + path;
        return false;
    }

    uint16_t format = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits = 0;
    const uint8_t * data = nullptr;
    size_t data_size = 0;

    size_t pos = 12;
    while (pos + 8 <= bytes.size()) {
        const uint8_t * header = bytes.data() + pos;
        const uint32_t chunk_size = le32(header + 4);
        const size_t payload = pos + 8;
        if (std::memcmp(header, "fmt ", 4) == 0 && chunk_size >= 16 && payload + 16 <= bytes.size()) {
            const uint8_t * fmt = bytes.data() + payload;
            format = le16(fmt);
            channels = le16(fmt + 2);
            sample_rate = le32(fmt + 4);
            bits = le16(fmt + 14);
            if (format == 0xFFFE && chunk_size >= 40 && payload + 40 <= bytes.size()) {
                format = le16(fmt + 24);
            }
        } else if (std::memcmp(header, "data", 4) == 0) {
            data = bytes.data() + payload;
            data_size = std::min<size_t>(chunk_size, bytes.size() - payload);
        }
        const size_t advance = 8 + static_cast<size_t>(chunk_size) + (chunk_size & 1u);
        if (advance < 8 || pos + advance > bytes.size()) {
            break;
        }
        pos += advance;
    }

    if (data == nullptr || channels == 0 || sample_rate == 0 || bits == 0) {
        error = "WAV file is missing fmt/data chunks: " + path;
        return false;
    }
    if (!((format == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) ||
          (format == 3 && bits == 32))) {
        error = "unsupported WAV encoding (format=" + std::to_string(format) +
                ", bits=" + std::to_string(bits) + ")";
        return false;
    }

    const size_t bytes_per_sample = bits / 8;
    const size_t frame_size = bytes_per_sample * channels;
    const size_t frames = data_size / frame_size;
    std::vector<float> mono(frames, 0.0f);
    for (size_t frame = 0; frame < frames; ++frame) {
        double sum = 0.0;
        for (size_t channel = 0; channel < channels; ++channel) {
            const uint8_t * sample = data + frame * frame_size + channel * bytes_per_sample;
            if (format == 3) {
                float value = 0.0f;
                std::memcpy(&value, sample, sizeof(float));
                sum += value;
            } else if (bits == 8) {
                sum += (static_cast<int>(sample[0]) - 128) / 128.0;
            } else if (bits == 16) {
                int16_t value = 0;
                std::memcpy(&value, sample, sizeof(value));
                sum += value / 32768.0;
            } else if (bits == 24) {
                int32_t value = static_cast<int32_t>(sample[0]) |
                                (static_cast<int32_t>(sample[1]) << 8) |
                                (static_cast<int32_t>(sample[2]) << 16);
                if (value & 0x800000) {
                    value |= ~0xFFFFFF;
                }
                sum += value / 8388608.0;
            } else {
                int32_t value = 0;
                std::memcpy(&value, sample, sizeof(value));
                sum += value / 2147483648.0;
            }
        }
        mono[frame] = static_cast<float>(sum / channels);
    }

    out.sample_rate = static_cast<int>(sample_rate);
    out.original_sample_rate = static_cast<int>(sample_rate);
    out.source_channels = static_cast<int>(channels);
    out.source_bits = static_cast<int>(bits);
    out.source_frames = frames;

    if (target_rate > 0 && static_cast<uint32_t>(target_rate) != sample_rate) {
        const double ratio = static_cast<double>(target_rate) / sample_rate;
        const size_t target_frames = std::max<size_t>(1, static_cast<size_t>(std::llround(frames * ratio)));
        std::vector<float> resampled(target_frames, mono.empty() ? 0.0f : mono.front());
        if (!mono.empty()) {
            for (size_t i = 0; i < target_frames; ++i) {
                const double source_pos = static_cast<double>(i) / ratio;
                const size_t left = std::min(frames - 1, static_cast<size_t>(source_pos));
                const size_t right = std::min(frames - 1, left + 1);
                const float frac = static_cast<float>(source_pos - static_cast<double>(left));
                resampled[i] = mono[left] * (1.0f - frac) + mono[right] * frac;
            }
        }
        out.samples = std::move(resampled);
        out.sample_rate = target_rate;
    } else {
        out.samples = std::move(mono);
    }
    return true;
}

inline size_t count_positive_mask_pixels(const std::vector<uint8_t> & mask) {
    size_t positive = 0;
    for (const uint8_t value : mask) {
        if (value > 0) {
            ++positive;
        }
    }
    return positive;
}

}  // namespace atelier_engine
