#pragma once

#include <limits>
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "decoder_key_map.hpp"
#include "weight_processor_utils.hpp"

// Resolve the common Hugging Face dense-decoder schema at model preparation.
// This mapper has no role in execution or operator dispatch.
namespace decoder_weight_mapper {

using Kind = edge_infer::checkpoint::DecoderKeyKind;
using Entry = edge_infer::checkpoint::MappedDecoderKey;

inline std::string lowercase(py::handle value, const char* name) {
    if (!py::isinstance<py::str>(value))
        throw std::invalid_argument(std::string("AWQ ") + name + " must be a string");
    auto text = py::cast<std::string>(value);
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

inline int positive_integer(py::handle value, const char* name) {
    if (!py::isinstance<py::int_>(value) || py::isinstance<py::bool_>(value))
        throw std::invalid_argument(std::string("AWQ ") + name + " must be a positive integer");
    const auto number = py::cast<long long>(value);
    if (number <= 0 || number > std::numeric_limits<int>::max())
        throw std::invalid_argument(std::string("AWQ ") + name + " exceeds the supported integer range");
    return static_cast<int>(number);
}

// Raw AWQ dictionaries use the fixed native 4-bit asymmetric GEMV layout.
// Declared metadata must describe that layout; it cannot select another packer.
inline int awq_group_size(const py::dict& config) {
    py::dict quantization;
    if (config.contains("quantization_config")) {
        const auto metadata = config["quantization_config"];
        if (!py::isinstance<py::dict>(metadata))
            throw std::invalid_argument("quantization_config must be a dictionary");
        quantization = py::reinterpret_borrow<py::dict>(metadata);
    }
    int group = 0;
    for (const auto& settings : {config, quantization}) {
        if (settings.contains("quant_method") && lowercase(settings["quant_method"], "quant_method") != "awq")
            throw std::invalid_argument("Only AWQ quant_method is supported");
        if (settings.contains("version") && lowercase(settings["version"], "version") != "gemv")
            throw std::invalid_argument("Only AWQ GEMV packing is supported");
        for (const char* key : {"bits", "w_bit"}) {
            if (settings.contains(key) && positive_integer(settings[key], key) != 4)
                throw std::invalid_argument("Only 4-bit AWQ packing is supported");
        }
        if (settings.contains("zero_point")) {
            const auto value = settings["zero_point"];
            if (!py::isinstance<py::bool_>(value) || !py::cast<bool>(value))
                throw std::invalid_argument("AWQ zero_point must be true for asymmetric packing");
        }
        for (const char* key : {"group_size", "q_group_size"}) {
            if (!settings.contains(key)) continue;
            const int value = positive_integer(settings[key], key);
            if (group && group != value)
                throw std::invalid_argument("Contradictory AWQ group sizes");
            group = value;
        }
    }
    return group ? group : 128;
}

inline py::dict admit(const py::dict& config, const py::dict& source) {
    bool tied = false;
    if (config.contains("tie_word_embeddings")) {
        const auto value = config["tie_word_embeddings"];
        if (!py::isinstance<py::bool_>(value))
            throw std::invalid_argument("tie_word_embeddings must be a boolean");
        tied = py::cast<bool>(value);
    }
    if (!source.contains("model.embed_tokens.weight"))
        throw std::invalid_argument("Decoder checkpoint requires model.embed_tokens.weight");
    bool has_head = false;
    for (const char* key : {"lm_head.weight", "model.lm_head.weight", "lm_head.qweight",
                           "model.lm_head.qweight", "lm_head.scales", "model.lm_head.scales",
                           "lm_head.qzeros", "model.lm_head.qzeros"})
        has_head = has_head || source.contains(key);
    if (!has_head && !tied)
        throw std::invalid_argument("Untied decoder checkpoint requires an explicit lm_head weight");
    py::dict weights;
    for (const auto& item : source) weights[item.first] = item.second;
    if (!has_head) weights["lm_head.weight"] = source["model.embed_tokens.weight"];
    return weights;
}

inline Entry projection(const std::string& source, const std::string& name,
                        const std::string& bias_name, const std::string& suffix) {
    return edge_infer::checkpoint::map_decoder_projection(source, name, bias_name, suffix);
}

inline Entry parse(const std::string& source, bool qk_norm, size_t n_layers = 0) {
    return edge_infer::checkpoint::parse_decoder_key(source, qk_norm, n_layers);
}

template <typename T> using Parameters = std::unordered_map<std::string, Tensor<T>>;

template <typename T>
inline void insert(Parameters<T>& target, const Entry& entry, Tensor<T> tensor) {
    const size_t rank = entry.kind == Kind::Norm || entry.kind == Kind::Bias ? 1 : 2;
    if (tensor.sizes().size() != rank)
        throw std::invalid_argument("Decoder checkpoint weight rank mismatch: " + entry.name);
    if (entry.transpose) tensor = tensor.transpose(0, 1);
    if (!target.emplace(entry.name, std::move(tensor)).second)
        throw std::invalid_argument("Duplicate normalized decoder weight: " + entry.name);
}

template <typename T>
inline Tensor<T> convert(py::handle source) {
    const auto object = py::reinterpret_borrow<py::object>(source);
    if constexpr (std::is_same_v<T, float>) {
        return weight_processor_utils::convert_float_tensor(object);
    } else {
        static_assert(std::is_same_v<T, __nv_bfloat16>);
        return weight_processor_utils::convert_bf16_tensor(object);
    }
}

template <typename T>
inline Parameters<T> dense(const py::dict& weights, bool qk_norm, size_t n_layers = 0) {
    Parameters<T> result;
    result.reserve(weights.size());
    py::handle embed_handle;
    if (weights.contains("model.embed_tokens.weight")) {
        embed_handle = weights["model.embed_tokens.weight"];
    }
    bool defer_tied_head = false;
    Entry tied_head_entry{};
    for (const auto& item : weights) {
        if (!py::isinstance<py::str>(item.first))
            throw std::invalid_argument("Decoder checkpoint weight names must be strings");
        const auto entry = parse(py::cast<std::string>(item.first), qk_norm, n_layers);
        if (entry.kind == Kind::Packed || entry.kind == Kind::Scale || entry.kind == Kind::Zero)
            throw std::invalid_argument("Packed decoder weights require an AWQ model: " + entry.name);
        if (entry.name == "lm_head" && entry.kind == Kind::Dense && embed_handle &&
            item.second.is(embed_handle)) {
            defer_tied_head = true;
            tied_head_entry = entry;
            continue;
        }
        insert(result, entry, convert<T>(item.second));
    }
    if (defer_tied_head) {
        insert(result, tied_head_entry, result.at("token_embeddings.weight"));
    }
    return result;
}

using AwqParameters = std::tuple<Parameters<__nv_bfloat16>, Parameters<int32_t>,
                                 Parameters<__nv_bfloat16>, Parameters<int32_t>>;

inline weight_processor_utils::ContiguousArray<int32_t> packed_array(py::handle value) {
    const auto source = py::reinterpret_borrow<py::object>(value);
    if (py::hasattr(source, "detach")) {
        const auto torch = py::module::import("torch");
        if (!source.attr("dtype").is(torch.attr("int32")))
            throw std::invalid_argument("AWQ packed weights and zeros must have int32 dtype");
    } else {
        const auto array = py::array::ensure(source);
        if (!array || array.dtype().kind() != 'i' || array.itemsize() != sizeof(int32_t))
            throw std::invalid_argument("AWQ packed weights and zeros must have int32 dtype");
    }
    return weight_processor_utils::as_contiguous_array<int32_t>(source);
}

inline AwqParameters awq(const py::dict& weights, bool qk_norm, size_t n_layers = 0) {
    AwqParameters result;
    auto& [dense_weights, packed, scales, zeros] = result;
    py::handle embed_handle;
    if (weights.contains("model.embed_tokens.weight")) {
        embed_handle = weights["model.embed_tokens.weight"];
    }
    bool defer_tied_head = false;
    Entry tied_head_entry{};
    for (const auto& item : weights) {
        if (!py::isinstance<py::str>(item.first))
            throw std::invalid_argument("Decoder checkpoint weight names must be strings");
        const auto entry = parse(py::cast<std::string>(item.first), qk_norm, n_layers);
        if (entry.kind == Kind::Packed || entry.kind == Kind::Zero) {
            const auto array = packed_array(item.second);
            std::vector<size_t> shape;
            for (int axis = 0; axis < array.ndim(); ++axis) shape.push_back(array.shape(axis));
            std::vector<int32_t> values(array.size());
            if (!values.empty()) std::memcpy(values.data(), array.data(), values.size() * sizeof(int32_t));
            insert(entry.kind == Kind::Packed ? packed : zeros, entry,
                   Tensor<int32_t>(std::move(values), shape));
        } else if (entry.kind == Kind::Scale) {
            insert(scales, entry, convert<__nv_bfloat16>(item.second));
        } else if (entry.name == "lm_head" && entry.kind == Kind::Dense && embed_handle &&
                   item.second.is(embed_handle)) {
            defer_tied_head = true;
            tied_head_entry = entry;
        } else {
            insert(dense_weights, entry, convert<__nv_bfloat16>(item.second));
        }
    }
    if (defer_tied_head) {
        insert(dense_weights, tied_head_entry, dense_weights.at("token_embeddings.weight"));
    }
    for (const auto& item : packed) {
        if (!scales.count(item.first) || !zeros.count(item.first))
            throw std::invalid_argument("Incomplete AWQ decoder weight: " + item.first);
        if (dense_weights.count(item.first))
            throw std::invalid_argument("Dense and AWQ weights overlap: " + item.first);
    }
    for (const auto& item : scales) {
        if (!packed.count(item.first)) throw std::invalid_argument("AWQ scale has no packed weight: " + item.first);
    }
    for (const auto& item : zeros) {
        if (!packed.count(item.first)) throw std::invalid_argument("AWQ zero has no packed weight: " + item.first);
    }
    return result;
}

}  // namespace decoder_weight_mapper
