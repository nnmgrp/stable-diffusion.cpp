#ifndef __SD_MODEL_DIFFUSION_QWEN_IMAGE_2_1_H__
#define __SD_MODEL_DIFFUSION_QWEN_IMAGE_2_1_H__

#include <fstream>
#include <functional>

#include "core/pe_cache.h"
#include "json.hpp"
#include "model/diffusion/qwen_image.hpp"

namespace Qwen {

    struct QwenImage21Config {
        int64_t in_channels       = 64;
        int64_t out_channels      = 64;
        int64_t hidden_size       = 4096;
        int64_t context_dim       = 4096;
        int64_t head_dim          = 128;
        int64_t intermediate_size = 12288;
        int num_layers            = 32;
        bool fused_mlp            = false;
        std::vector<int> axes_dim = {16, 56, 56};

        static QwenImage21Config detect_from_weights(const String2TensorStorage& weights, const std::string& prefix) {
            QwenImage21Config config;
            auto find = [&](const std::string& suffix) -> const TensorStorage* {
                auto it = weights.find(prefix + "." + suffix);
                return it == weights.end() ? nullptr : &it->second;
            };
            if (auto w = find("img_in.weight")) {
                config.in_channels = w->logical_ne0();
                config.hidden_size = w->ne[1];
            }
            if (auto w = find("proj_out.weight")) {
                config.out_channels = w->ne[1];
            }
            if (auto w = find("txt_in.in_layer.weight")) {
                config.context_dim = w->logical_ne0();
            }
            if (auto w = find("transformer_blocks.0.attn.norm_q.weight")) {
                config.head_dim = w->ne[0];
            }
            if (auto w = find("transformer_blocks.0.img_mlp.gate_up.weight")) {
                config.intermediate_size = w->ne[1] / 2;
                config.fused_mlp         = true;
            } else if (auto w = find("transformer_blocks.0.img_mlp.proj.weight")) {
                config.intermediate_size = w->ne[1];
            }
            int layers                     = 0;
            const std::string block_prefix = prefix + ".transformer_blocks.";
            for (const auto& [name, _] : weights) {
                if (starts_with(name, block_prefix)) {
                    layers = std::max(layers, atoi(name.substr(block_prefix.size()).c_str()) + 1);
                }
            }
            if (layers > 0) {
                config.num_layers = layers;
                LOG_VERBOSE("qwen_image_2_1: layers = %d, hidden_size = %" PRId64 ", context_dim = %" PRId64,
                            layers, config.hidden_size, config.context_dim);
            }
            return config;
        }
    };

    struct QwenImage21Segment {
        int64_t start;
        int64_t end;
        int64_t context_start;
        int image_index;
    };

    struct QwenImage21Layout {
        std::vector<QwenImage21Segment> segments;
        std::vector<std::vector<float>> positions;
        int64_t prefix_length = 0;
        Rope::PositionLayout rope_layout;

        static QwenImage21Layout build(int64_t text_length,
                                       const sd::Tensor<int32_t>& image_slots,
                                       const std::vector<std::pair<int64_t, int64_t>>& image_shapes) {
            if (image_shapes.empty() || (!image_slots.empty() && image_slots.numel() != text_length)) {
                throw std::runtime_error("Qwen Image 2.1: invalid image token layout");
            }
            QwenImage21Layout layout;
            int64_t position  = 0;
            int next_image    = 0;
            auto append_image = [&](int index, int64_t context_start) {
                auto [height, width] = image_shapes[index];
                int64_t start        = static_cast<int64_t>(layout.positions.size());
                layout.segments.push_back({start, start + height * width, context_start, index});
                layout.rope_layout.append_image(static_cast<int>(height), static_cast<int>(width));
                for (int64_t h = 0; h < height; ++h) {
                    for (int64_t w = 0; w < width; ++w) {
                        layout.positions.push_back({static_cast<float>(position),
                                                    static_cast<float>(h - (height - height / 2)),
                                                    static_cast<float>(w - (width - width / 2))});
                    }
                }
                position += std::max(height, width);
            };
            for (int64_t i = 0; i < text_length;) {
                int tag       = image_slots.empty() ? 0 : image_slots[i];
                int64_t begin = i++;
                while (i < text_length && (image_slots.empty() ? 0 : image_slots[i]) == tag) {
                    ++i;
                }
                if (tag != 0) {
                    if (tag != next_image + 1 || next_image + 1 >= static_cast<int>(image_shapes.size()) ||
                        (i - begin) * 4 != image_shapes[next_image].first * image_shapes[next_image].second) {
                        throw std::runtime_error("Qwen Image 2.1: vision slots and reference latents must have matching sizes");
                    }
                    append_image(next_image++, begin);
                } else {
                    int64_t start = static_cast<int64_t>(layout.positions.size());
                    layout.segments.push_back({start, start + i - begin, begin, -1});
                    layout.rope_layout.append_tokens(i - begin);
                    for (int64_t j = begin; j < i; ++j, ++position) {
                        float p = static_cast<float>(position);
                        layout.positions.push_back({p, p, p});
                    }
                }
            }
            if (next_image + 1 != static_cast<int>(image_shapes.size())) {
                throw std::runtime_error("Qwen Image 2.1: missing reference image slots");
            }
            layout.prefix_length = static_cast<int64_t>(layout.positions.size());
            append_image(next_image, text_length);
            return layout;
        }
    };

    // DetailScale-SR: one even-layer scalar template prepared offline
    // (detailscale_sXX_f16.safetensors). Per active layer it stores
    // k [head_dim, template_len, heads, 1] and v [head_dim, heads, template_len, 1]
    // so they can be prepended to the projected K/V without any transposition.
    struct QwenImage21DetailScale {
        static const int64_t template_len = 512;
        static const int64_t head_dim     = 128;
        static const int64_t heads        = 32;

        std::map<std::string, sd::Tensor<float>> data;

        bool empty() const {
            return data.empty();
        }

        // Loads detailscale_sXX_f16.safetensors (tensors: block_<i>.k / block_<i>.v).
        // Values are converted to F32 here so the graph only has to cast to the
        // attention K/V dtype.
        bool load(const std::string& path,
                  int64_t expected_head_dim,
                  int64_t expected_heads,
                  int expected_num_layers) {
            data.clear();
            try {
                nlohmann::json header;
                std::vector<uint8_t> payload;
                if (!read_safetensors_raw(path, header, payload)) {
                    LOG_ERROR("DetailScale: failed to read '%s'", path.c_str());
                    return false;
                }
                if (!header.is_object()) {
                    LOG_ERROR("DetailScale: '%s' has a non-object header", path.c_str());
                    return false;
                }
                nlohmann::json meta =
                    header.contains("__metadata__") ? header["__metadata__"] : nlohmann::json::object();
                if (meta.is_object() && meta.contains("detail_scale") && meta["detail_scale"].is_string()) {
                    LOG_INFO("DetailScale: preset scale = %s", meta["detail_scale"].get<std::string>().c_str());
                }
                for (const auto& [name, entry] : header.items()) {
                    if (name == "__metadata__") {
                        continue;
                    }
                    const bool is_k = name.size() > 2 && name.substr(name.size() - 2) == ".k";
                    const bool is_v = name.size() > 2 && name.substr(name.size() - 2) == ".v";
                    if (!is_k && !is_v) {
                        continue;
                    }
                    if (!entry.is_object() || !entry.contains("dtype") || !entry["dtype"].is_string() ||
                        !entry.contains("shape") || !entry["shape"].is_array() ||
                        !entry.contains("data_offsets") || !entry["data_offsets"].is_array()) {
                        LOG_ERROR("DetailScale: '%s' has an invalid tensor entry", name.c_str());
                        data.clear();
                        return false;
                    }
                    const std::string dtype = entry["dtype"].get<std::string>();
                    const std::vector<int64_t> shape = entry["shape"].get<std::vector<int64_t>>();
                    if (dtype != "F16" || shape.size() != 4) {
                        LOG_ERROR("DetailScale: '%s' expects F16 rank-4 tensor", name.c_str());
                        data.clear();
                        return false;
                    }
                    std::vector<int64_t> ggml_shape = {shape[3], shape[2], shape[1], shape[0]};
                    const std::vector<int64_t> expected =
                        is_k ? std::vector<int64_t>{expected_head_dim, template_len, expected_heads, 1}
                             : std::vector<int64_t>{expected_head_dim, expected_heads, template_len, 1};
                    if (ggml_shape != expected) {
                        LOG_ERROR("DetailScale: '%s' has GGML shape %s, expected %s", name.c_str(),
                                  sd::tensor_shape_to_string(ggml_shape).c_str(),
                                  sd::tensor_shape_to_string(expected).c_str());
                        data.clear();
                        return false;
                    }
                    const std::vector<uint64_t> offs = entry["data_offsets"].get<std::vector<uint64_t>>();
                    const int64_t count = shape[0] * shape[1] * shape[2] * shape[3];
                    if (offs.size() != 2 || offs[0] > offs[1] || offs[1] > payload.size() ||
                        offs[1] - offs[0] != static_cast<uint64_t>(count) * sizeof(uint16_t)) {
                        LOG_ERROR("DetailScale: '%s' has invalid data offsets", name.c_str());
                        data.clear();
                        return false;
                    }
                    sd::Tensor<float> tensor(std::move(ggml_shape));
                    const auto* src = reinterpret_cast<const uint16_t*>(payload.data() + offs[0]);
                    auto* dst       = tensor.data();
                    for (int64_t i = 0; i < count; ++i) {
                        dst[i] = ggml_fp16_to_fp32(src[i]);
                    }
                    data.emplace(name, std::move(tensor));
                }
                if (data.empty()) {
                    LOG_ERROR("DetailScale: '%s' has no block_*.k/.v tensors", path.c_str());
                    return false;
                }
                for (int i = 0; i < expected_num_layers; i += 2) {
                    const sd::Tensor<float>* k = nullptr;
                    const sd::Tensor<float>* v = nullptr;
                    if (!get(i, &k, &v)) {
                        LOG_ERROR("DetailScale: '%s' is missing required tensors for block_%d", path.c_str(), i);
                        data.clear();
                        return false;
                    }
                }
                LOG_INFO("DetailScale: loaded %zu tensors from '%s'", data.size(), path.c_str());
                return true;
            } catch (const std::exception& e) {
                LOG_ERROR("DetailScale: failed to load '%s': %s", path.c_str(), e.what());
                data.clear();
                return false;
            }
        }

        const sd::Tensor<float>* find(const char* block, const char* name) const {
            auto it = data.find(std::string(block) + "." + name);
            return it == data.end() ? nullptr : &it->second;
        }

        // Only even layers receive template rows; odd layers see nothing.
        // Returns pointers into the stable map storage, never into temporaries.
        // Lookup ordered by layer so the build lambda can turn them into graph
        // inputs without holding any pointer across graph execution.
        bool get(int layer, const sd::Tensor<float>** k, const sd::Tensor<float>** v) const {
            *k = nullptr;
            *v = nullptr;
            if (layer % 2 != 0) {
                return false;
            }
            const auto block = "block_" + std::to_string(layer);
            *k               = find(block.c_str(), "k");
            *v               = find(block.c_str(), "v");
            return *k != nullptr && *v != nullptr;
        }

        static bool read_safetensors_raw(const std::string& path,
                                         nlohmann::json& header,
                                         std::vector<uint8_t>& payload) {
            std::ifstream file(path, std::ios::binary);
            if (!file) {
                return false;
            }
            uint64_t header_bytes = 0;
            if (!file.read(reinterpret_cast<char*>(&header_bytes), sizeof(header_bytes))) {
                return false;
            }
            if (header_bytes == 0 || header_bytes > (256ull << 20)) {
                return false;
            }
            std::string text(static_cast<size_t>(header_bytes), '\0');
            if (!file.read(text.data(), static_cast<std::streamsize>(header_bytes))) {
                return false;
            }
            header = nlohmann::json::parse(text, nullptr, false);
            if (header.is_discarded() || !header.is_object()) {
                return false;
            }
            file.seekg(0, std::ios::end);
            const auto total = static_cast<uint64_t>(file.tellg());
            const uint64_t start = sizeof(header_bytes) + header_bytes;
            if (total < start) {
                return false;
            }
            payload.resize(static_cast<size_t>(total - start));
            file.seekg(static_cast<std::streamoff>(start), std::ios::beg);
            return static_cast<bool>(file.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size())));
        }
    };

    struct QwenImage21PrefixCache {
        enum class Mode {
            NONE,
            STORE,
            REUSE
        };
        Mode mode = Mode::NONE;
        std::string name;
        std::string cut_group;
        int64_t prefix_length = 0;
        ggml_type type        = GGML_TYPE_F32;
        bool* flash_attn_used = nullptr;
    };

    class QwenImage21ZeroCenterRMSNorm : public RMSNorm {
    public:
        using RMSNorm::RMSNorm;

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
            auto weight = params["weight"];
            if (ctx->weight_adapter) {
                weight = ctx->weight_adapter->patch_weight(ctx, weight, prefix + "weight");
            }
            weight = ggml_scale_bias(ctx->ggml_ctx, weight, 1.f, 1.f);
            return ggml_mul(ctx->ggml_ctx, ggml_rms_norm(ctx->ggml_ctx, x, eps), weight);
        }
    };

    class QwenImage21TextProjection : public GGMLBlock {
    public:
        QwenImage21TextProjection(const QwenImage21Config& config) {
            blocks["text_norm"] = std::make_shared<QwenImage21ZeroCenterRMSNorm>(config.context_dim, 1e-6f);
            blocks["in_layer"]  = std::make_shared<Linear>(config.context_dim, config.hidden_size, false);
            blocks["out_layer"] = std::make_shared<Linear>(config.hidden_size, config.hidden_size, false);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            x = std::dynamic_pointer_cast<QwenImage21ZeroCenterRMSNorm>(blocks["text_norm"])->forward(ctx, x);
            x = std::dynamic_pointer_cast<Linear>(blocks["in_layer"])->forward(ctx, x);
            x = ggml_ext_gelu(ctx, x);
            return std::dynamic_pointer_cast<Linear>(blocks["out_layer"])->forward(ctx, x);
        }
    };

    class QwenImage21Attention : public QwenImageAttention {
    public:
        QwenImage21Attention(const QwenImage21Config& config)
            : QwenImageAttention(config.hidden_size, config.head_dim, config.hidden_size / config.head_dim, 0, 0, false, false) {
            for (const auto* name : {"add_q_proj", "add_k_proj", "add_v_proj", "norm_added_q", "norm_added_k", "to_add_out"}) {
                blocks.erase(name);
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* pe, const std::vector<QwenImage21Segment>& segments, const std::vector<ggml_tensor*>& masks, const QwenImage21PrefixCache& cache, ggml_tensor* detail_k = nullptr, ggml_tensor* detail_v = nullptr) {
            int64_t heads = x->ne[0] / dim_head;
            auto project  = [&](const char* name) {
                auto h = std::dynamic_pointer_cast<Linear>(blocks[name])->forward(ctx, x);
                return ggml_reshape_4d(ctx->ggml_ctx, h, dim_head, heads, x->ne[1], x->ne[2]);
            };
            auto q = project("to_q");
            auto k = project("to_k");
            auto v = project("to_v");
            q      = std::dynamic_pointer_cast<RMSNorm>(blocks["norm_q"])->forward(ctx, q);
            k      = std::dynamic_pointer_cast<RMSNorm>(blocks["norm_k"])->forward(ctx, k);
            q      = Rope::apply_rope(ctx, q, pe);
            k      = Rope::apply_rope(ctx, k, pe);
            if (cache.mode == QwenImage21PrefixCache::Mode::STORE) {
                // Preserve query-first attention evaluation while writing each layer's
                // prefix before its full-sequence K/V can accumulate across layers.
                ctx->expand_graph(q);
                auto persist = [&](ggml_tensor* tensor, int axis, const char* name) {
                    auto part = ggml_ext_slice(ctx, tensor, axis, 0, cache.prefix_length);
                    // Pack the contiguous data into wider rows so quantization blocks
                    // can exceed head_dim without padding or changing element order.
                    part      = ggml_reshape_2d(ctx->ggml_ctx, part, x->ne[0], cache.prefix_length);
                    auto copy = ggml_cast(ctx->ggml_ctx, part, cache.type);
                    // Keep the copy in this layer's segment so graph cuts do not
                    // retain or recompute the full-sequence K/V in the final segment.
                    sd::ggml_graph_cut::mark_graph_cut(copy, cache.cut_group, name);
                    ctx->persist_cache_tensor(cache.name + "." + name, copy);
                };
                persist(k, 1, "k");
                persist(v, 2, "v");
            }
            auto attend = [&](ggml_tensor* aq, ggml_tensor* ak, ggml_tensor* av, ggml_tensor* mask) {
                bool used_flash_attn = false;
                auto out             = ggml_ext_attention_ext(ctx, aq, ak, av, heads, mask, true, ctx->flash_attn_enabled, 1.f, &used_flash_attn);
                if (cache.flash_attn_used != nullptr) {
                    *cache.flash_attn_used &= used_flash_attn;
                }
                return out;
            };
            auto prepend_detail = [&](ggml_tensor* k_in, ggml_tensor* v_in) {
                if (detail_k == nullptr || detail_v == nullptr) {
                    return std::make_pair(k_in, v_in);
                }
                auto dk_input = detail_k;
                auto dv_input = detail_v;
                if (dk_input->type != k_in->type) {
                    dk_input = ggml_cast(ctx->ggml_ctx, dk_input, k_in->type);
                }
                if (dv_input->type != v_in->type) {
                    dv_input = ggml_cast(ctx->ggml_ctx, dv_input, v_in->type);
                }
                if (dk_input->ne[3] != k_in->ne[3]) {
                    auto target_k = ggml_new_tensor_4d(ctx->ggml_ctx, dk_input->type,
                                                       dk_input->ne[0], dk_input->ne[1], dk_input->ne[2], k_in->ne[3]);
                    dk_input      = ggml_repeat(ctx->ggml_ctx, dk_input, target_k);
                }
                if (dv_input->ne[3] != v_in->ne[3]) {
                    auto target_v = ggml_new_tensor_4d(ctx->ggml_ctx, dv_input->type,
                                                       dv_input->ne[0], dv_input->ne[1], dv_input->ne[2], v_in->ne[3]);
                    dv_input      = ggml_repeat(ctx->ggml_ctx, dv_input, target_v);
                }
                return std::make_pair(ggml_concat(ctx->ggml_ctx, dk_input, k_in, 1),
                                      ggml_concat(ctx->ggml_ctx, dv_input, v_in, 2));
            };
            ggml_tensor* k_full = k;
            ggml_tensor* v_full = v;
            ggml_tensor* result = nullptr;
            if (cache.mode == QwenImage21PrefixCache::Mode::REUSE) {
                auto prefix_k = ctx->load_cache_tensor(cache.name + ".k");
                auto prefix_v = ctx->load_cache_tensor(cache.name + ".v");
                GGML_ASSERT(prefix_k != nullptr && prefix_v != nullptr);
                if (prefix_k->type != k->type) {
                    prefix_k = ggml_cast(ctx->ggml_ctx, prefix_k, k->type);
                }
                if (prefix_v->type != v->type) {
                    prefix_v = ggml_cast(ctx->ggml_ctx, prefix_v, v->type);
                }
                prefix_k = ggml_reshape_4d(ctx->ggml_ctx, prefix_k, dim_head, cache.prefix_length, heads, k->ne[3]);
                prefix_v = ggml_reshape_4d(ctx->ggml_ctx, prefix_v, dim_head, heads, cache.prefix_length, v->ne[3]);
                k_full   = ggml_concat(ctx->ggml_ctx, prefix_k, k, 1);
                v_full   = ggml_concat(ctx->ggml_ctx, prefix_v, v, 2);
                // Match STORE key order: [detail, prefix, target].
                auto full = prepend_detail(k_full, v_full);
                k_full    = full.first;
                v_full    = full.second;
                result    = attend(q, k_full, v_full, nullptr);
            } else {
                auto full = prepend_detail(k, v);
                k_full    = full.first;
                v_full    = full.second;
                const int64_t offset = detail_k == nullptr ? 0 : QwenImage21DetailScale::template_len;
                for (size_t i = 0; i < segments.size(); ++i) {
                    const auto& segment = segments[i];
                    auto sq             = ggml_ext_slice(ctx, q, 1, segment.start, segment.end);
                    auto sk             = ggml_ext_slice(ctx, k_full, 1, 0, segment.end + offset);
                    auto sv             = ggml_ext_slice(ctx, v_full, 2, 0, segment.end + offset);
                    auto out            = attend(sq, sk, sv, masks[i]);
                    result              = result == nullptr ? out : ggml_concat(ctx->ggml_ctx, result, out, 1);
                }
            }
            auto to_out = std::dynamic_pointer_cast<Linear>(blocks["to_out.0"]);
            to_out->set_precision_flags(GGML_PRECISION_F32_VULKAN | GGML_PRECISION_F32_ROCM);
            return to_out->forward(ctx, result);
        }
    };

    class QwenImage21TransformerBlock : public GGMLBlock {
    public:
        QwenImage21TransformerBlock(const QwenImage21Config& config) {
            blocks["img_norm1"] = std::make_shared<LayerNorm>(config.hidden_size, 1e-6f, false);
            blocks["img_norm2"] = std::make_shared<LayerNorm>(config.hidden_size, 1e-6f, false);
            blocks["attn"]      = std::make_shared<QwenImage21Attention>(config);
            if (config.fused_mlp) {
                blocks["img_mlp.gate_up"] = std::make_shared<Linear>(config.hidden_size, 2 * config.intermediate_size, false);
            } else {
                blocks["img_mlp.proj"]       = std::make_shared<Linear>(config.hidden_size, config.intermediate_size, false);
                blocks["img_mlp.gate_layer"] = std::make_shared<Linear>(config.hidden_size, config.intermediate_size, false);
            }
            blocks["img_mlp.out"] = std::make_shared<Linear>(config.intermediate_size, config.hidden_size, false);
        }

        static ggml_tensor* modulate(GGMLRunnerContext* runner_ctx, ggml_tensor* x, ggml_tensor* params, int64_t prefix_length, bool gate = false) {
            auto ctx   = runner_ctx->ggml_ctx;
            auto rows  = ggml_ext_chunk(runner_ctx, params, 2, 1);
            auto apply = [&](ggml_tensor* part, ggml_tensor* row) {
                row = gate ? ggml_tanh(ctx, row) : ggml_scale_bias(ctx, row, 1.f, 1.f);
                runner_ctx->expand_graph(row);
                return ggml_mul(ctx, part, row);
            };
            if (prefix_length == 0) {
                return apply(x, rows[0]);
            }
            auto target = apply(ggml_ext_slice(runner_ctx, x, 1, prefix_length, x->ne[1]), rows[0]);
            auto prefix = apply(ggml_ext_slice(runner_ctx, x, 1, 0, prefix_length), rows[1]);
            return ggml_concat(ctx, prefix, target, 1);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, const std::vector<ggml_tensor*>& modulation, ggml_tensor* pe, const QwenImage21Layout& layout, const std::vector<ggml_tensor*>& masks, const QwenImage21PrefixCache& cache, ggml_tensor* detail_k = nullptr, ggml_tensor* detail_v = nullptr) {
            const int64_t prefix_length = cache.mode == QwenImage21PrefixCache::Mode::REUSE ? 0 : layout.prefix_length;
            auto h                      = std::dynamic_pointer_cast<LayerNorm>(blocks["img_norm1"])->forward(ctx, x);
            h                           = modulate(ctx, h, modulation[0], prefix_length);
            h                           = std::dynamic_pointer_cast<QwenImage21Attention>(blocks["attn"])->forward(ctx, h, pe, layout.segments, masks, cache, detail_k, detail_v);
            x                           = ggml_add(ctx->ggml_ctx, x, modulate(ctx, h, modulation[1], prefix_length, true));
            h                           = std::dynamic_pointer_cast<LayerNorm>(blocks["img_norm2"])->forward(ctx, x);
            h                           = modulate(ctx, h, modulation[2], prefix_length);
            auto fused                  = blocks.find("img_mlp.gate_up");
            if (fused != blocks.end()) {
                auto gate_up = std::dynamic_pointer_cast<Linear>(fused->second)->forward(ctx, h);
                h            = ggml_swiglu(ctx->ggml_ctx, gate_up);
            } else {
                auto gate = std::dynamic_pointer_cast<Linear>(blocks["img_mlp.gate_layer"])->forward(ctx, h);
                h         = std::dynamic_pointer_cast<Linear>(blocks["img_mlp.proj"])->forward(ctx, h);
                h         = ggml_swiglu_split(ctx->ggml_ctx, gate, h);
            }
            h = std::dynamic_pointer_cast<Linear>(blocks["img_mlp.out"])->forward(ctx, h);
            return ggml_add(ctx->ggml_ctx, x, modulate(ctx, h, modulation[3], prefix_length, true));
        }
    };

    class QwenImage21Model : public GGMLBlock {
        QwenImage21Config config;

    public:
        QwenImage21Model(const QwenImage21Config& config)
            : config(config) {
            blocks["time_text_embed.timestep_embedder"] = std::make_shared<TimestepEmbedding>(256, config.hidden_size, 0, 0, false);
            blocks["txt_in"]                            = std::make_shared<QwenImage21TextProjection>(config);
            blocks["img_in"]                            = std::make_shared<Linear>(config.in_channels, config.hidden_size, false);
            blocks["modulation.1"]                      = std::make_shared<Linear>(config.hidden_size, 4 * config.hidden_size, false);
            blocks["norm_out.linear"]                   = std::make_shared<Linear>(config.hidden_size, config.hidden_size, false);
            blocks["norm_out.norm"]                     = std::make_shared<LayerNorm>(config.hidden_size, 1e-6f, false);
            blocks["proj_out"]                          = std::make_shared<Linear>(config.hidden_size, config.out_channels, false);
            for (int i = 0; i < config.num_layers; ++i) {
                blocks["transformer_blocks." + std::to_string(i)] = std::make_shared<QwenImage21TransformerBlock>(config);
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* timestep, ggml_tensor* context, const std::vector<ggml_tensor*>& refs, ggml_tensor* pe, const QwenImage21Layout& layout, const std::vector<ggml_tensor*>& masks, const QwenImage21PrefixCache& cache, const std::vector<ggml_tensor*>* detail_inputs = nullptr) {
            auto time = ggml_concat(ctx->ggml_ctx, timestep, ggml_ext_zeros_like(ctx, timestep), 0);
            // Runtime flow timesteps already use the [0, 1000] scale.
            time               = ggml_ext_timestep_embedding(ctx, time, 256, 10000, 1.f);
            time               = std::dynamic_pointer_cast<TimestepEmbedding>(blocks["time_text_embed.timestep_embedder"])->forward(ctx, time);
            time               = ggml_silu(ctx->ggml_ctx, time);
            auto modulation    = std::dynamic_pointer_cast<Linear>(blocks["modulation.1"])->forward(ctx, time);
            auto mod           = ggml_ext_chunk(ctx, modulation, 4, 0);
            auto img_in        = std::dynamic_pointer_cast<Linear>(blocks["img_in"]);
            ggml_tensor* joint = nullptr;
            if (cache.mode == QwenImage21PrefixCache::Mode::REUSE) {
                joint = img_in->forward(ctx, DiT::patchify(ctx, x, 1, 1));
            } else {
                auto text = std::dynamic_pointer_cast<QwenImage21TextProjection>(blocks["txt_in"])->forward(ctx, context);
                for (const auto& segment : layout.segments) {
                    ggml_tensor* h;
                    if (segment.image_index < 0) {
                        h = ggml_ext_slice(ctx, text, 1, segment.context_start,
                                           segment.context_start + segment.end - segment.start);
                    } else {
                        auto image = segment.image_index == static_cast<int>(refs.size()) ? x : refs[segment.image_index];
                        h          = img_in->forward(ctx, DiT::patchify(ctx, image, 1, 1));
                    }
                    joint = joint == nullptr ? h : ggml_concat(ctx->ggml_ctx, joint, h, 1);
                }
            }
            sd::ggml_graph_cut::mark_graph_cut(joint, "qwen_image_2_1.prelude", "joint");
            for (int i = 0; i < config.num_layers; ++i) {
                const std::string layer = "transformer_blocks." + std::to_string(i);
                auto layer_cache        = cache;
                layer_cache.name        = cache.name + "." + std::to_string(i);
                layer_cache.cut_group   = "qwen_image_2_1." + layer;
                auto block              = std::dynamic_pointer_cast<QwenImage21TransformerBlock>(blocks[layer]);
                ggml_tensor* detail_k = nullptr;
                ggml_tensor* detail_v = nullptr;
                if (detail_inputs != nullptr && static_cast<int>(detail_inputs->size()) == config.num_layers * 2) {
                    detail_k = (*detail_inputs)[static_cast<size_t>(i) * 2 + 0];
                    detail_v = (*detail_inputs)[static_cast<size_t>(i) * 2 + 1];
                }
                joint = block->forward(ctx, joint, mod, pe, layout, masks, layer_cache, detail_k, detail_v);
                sd::ggml_graph_cut::mark_graph_cut(joint, layer_cache.cut_group, "joint");
            }
            if (cache.mode != QwenImage21PrefixCache::Mode::REUSE) {
                joint = ggml_ext_slice(ctx, joint, 1, layout.prefix_length, joint->ne[1]);
            }
            auto scale = std::dynamic_pointer_cast<Linear>(blocks["norm_out.linear"])->forward(ctx, ggml_ext_chunk(ctx, time, 2, 1)[0]);
            joint      = std::dynamic_pointer_cast<LayerNorm>(blocks["norm_out.norm"])->forward(ctx, joint);
            joint      = ggml_mul(ctx->ggml_ctx, joint, ggml_scale_bias(ctx->ggml_ctx, scale, 1.f, 1.f));
            joint      = std::dynamic_pointer_cast<Linear>(blocks["proj_out"])->forward(ctx, joint);
            return DiT::unpatchify_and_crop(ctx, joint, x->ne[1], x->ne[0], 1, 1);
        }
    };

    struct QwenImage21Runner : public DiffusionModelRunner {
        sd::PECache pe_cache_;
        QwenImage21Config config;
        QwenImage21Model model;
        std::map<std::string, QwenImage21DetailScale> detail_scale_cache_;
        std::vector<sd::Tensor<float>> mask_data;
        ggml_type prefix_cache_type = GGML_TYPE_COUNT;
        bool prefix_cache_enabled   = true;
        bool prefix_cache_disabled  = false;
        bool prefix_cache_auto_f32  = false;

        static bool supports_prefix_cache_type(ggml_type type) {
            if (type == GGML_TYPE_F32) {
                return true;
            }
            const auto* traits = ggml_get_type_traits(type);
            if (traits->from_float_ref == nullptr || traits->to_float == nullptr) {
                return false;
            }
            auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (cpu == nullptr) {
                return false;
            }
            auto ctx = std::unique_ptr<ggml_context, decltype(&ggml_free)>(
                ggml_init({3 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
            if (ctx == nullptr) {
                return false;
            }
            // Some reference quantizers have no runtime copy support. Query the
            // device through the registry so dynamically loaded CPU backends work.
            auto source  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, ggml_blck_size(type));
            auto encoded = ggml_cast(ctx.get(), source, type);
            auto decoded = ggml_cast(ctx.get(), encoded, GGML_TYPE_F32);
            return ggml_backend_dev_supports_op(cpu, encoded) && ggml_backend_dev_supports_op(cpu, decoded);
        }

        QwenImage21Runner(ggml_backend_t backend, const String2TensorStorage& weights, const std::string& prefix, std::shared_ptr<RunnerWeightManager> weight_manager = nullptr, const char* model_args = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(QwenImage21Config::detect_from_weights(weights, prefix)),
              model(config) {
            for (const auto& [key, value] : parse_key_value_args(model_args, "model arg")) {
                if (key == "qwen_image_2_1_prefix_cache" && !parse_strict_bool(value, prefix_cache_enabled)) {
                    LOG_WARN("ignoring invalid Qwen Image 2.1 model arg '%s=%s'", key.c_str(), value.c_str());
                } else if (key == "qwen_image_2_1_prefix_cache_type") {
                    if (value == "auto") {
                        prefix_cache_type = GGML_TYPE_COUNT;
                        continue;
                    }
                    const auto type = sd_type_to_ggml_type(str_to_sd_type(value.c_str()));
                    if (type == GGML_TYPE_COUNT) {
                        LOG_WARN("ignoring unknown Qwen Image 2.1 cache type '%s'", value.c_str());
                    } else if (!supports_prefix_cache_type(type)) {
                        LOG_WARN("ignoring Qwen Image 2.1 cache type '%s': runtime conversion to and from F32 is unavailable", value.c_str());
                    } else if (config.hidden_size % ggml_blck_size(type) != 0) {
                        LOG_WARN("ignoring Qwen Image 2.1 cache type '%s': block size %" PRId64 " does not divide hidden size %" PRId64,
                                 value.c_str(), ggml_blck_size(type), config.hidden_size);
                    } else {
                        prefix_cache_type = type;
                    }
                }
            }
            model.init(params_ctx, weights, prefix);
        }

        std::string get_desc() override { return "qwen_image_2_1"; }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
        }

        bool has_prefix_cache(const QwenImage21PrefixCache& cache) {
            for (int i = 0; i < config.num_layers; ++i) {
                const auto name = cache.name + "." + std::to_string(i);
                auto k          = get_cache_tensor_by_name(name + ".k");
                auto v          = get_cache_tensor_by_name(name + ".v");
                if (k == nullptr || v == nullptr || k->type != cache.type || v->type != cache.type ||
                    k->ne[0] != config.hidden_size || k->ne[1] != cache.prefix_length || k->ne[2] != 1 || k->ne[3] != 1 ||
                    v->ne[0] != config.hidden_size || v->ne[1] != cache.prefix_length || v->ne[2] != 1 || v->ne[3] != 1) {
                    return false;
                }
            }
            return true;
        }

        sd::Tensor<float> compute(int n_threads, const DiffusionParams& inputs) override {
            const auto& x       = tensor_or_empty(inputs.x);
            const auto& context = tensor_or_empty(inputs.context);
            if (x.empty() || context.empty() || context.dim() < 2 || context.shape()[0] != config.context_dim ||
                tensor_or_empty(inputs.timesteps).numel() != 1 ||
                x.dim() != 4 || x.shape()[3] != 1 || x.shape()[2] != config.in_channels) {
                LOG_ERROR("Qwen Image 2.1 requires an image latent and text conditioning with batch size 1");
                return {};
            }
            static const std::vector<sd::Tensor<float>> empty_refs;
            const auto& refs = inputs.ref_latents ? *inputs.ref_latents : empty_refs;
            std::vector<std::pair<int64_t, int64_t>> shapes;
            for (const auto& ref : refs) {
                if (ref.dim() != 4 || ref.shape()[2] != config.in_channels || ref.shape()[3] != 1) {
                    LOG_ERROR("Qwen Image 2.1: invalid reference latent shape");
                    return {};
                }
                shapes.emplace_back(ref.shape()[1], ref.shape()[0]);
            }
            shapes.emplace_back(x.shape()[1], x.shape()[0]);
            const auto* extra = std::get_if<QwenImage21DiffusionExtra>(&inputs.extra);
            QwenImage21Layout layout;
            try {
                layout = QwenImage21Layout::build(context.shape()[1], tensor_or_empty(extra ? extra->image_slots : nullptr), shapes);
            } catch (const std::exception& error) {
                LOG_ERROR("%s", error.what());
                return {};
            }
            if (!runner_started()) {
                prefix_cache_disabled = false;
                prefix_cache_auto_f32 = false;
            }
            const std::string detail_path = extra != nullptr ? extra->detail_scale_path : std::string();
            QwenImage21DetailScale* detail_scale = nullptr;
            if (!detail_path.empty()) {
                auto it = detail_scale_cache_.find(detail_path);
                if (it == detail_scale_cache_.end()) {
                    QwenImage21DetailScale loaded;
                    if (loaded.load(detail_path,
                                    config.head_dim,
                                    config.hidden_size / config.head_dim,
                                    config.num_layers)) {
                        if (detail_scale_cache_.size() >= 4) {
                            detail_scale_cache_.clear();
                        }
                        it = detail_scale_cache_.emplace(detail_path, std::move(loaded)).first;
                    } else {
                        LOG_ERROR("Qwen Image 2.1: DetailScale preset '%s' could not be loaded; continuing without it",
                                  detail_path.c_str());
                    }
                }
                if (it != detail_scale_cache_.end()) {
                    detail_scale = &it->second;
                }
            }
            const bool detail_active = detail_scale != nullptr && !detail_scale->empty();
            QwenImage21PrefixCache cache;
            if (prefix_cache_enabled && !prefix_cache_disabled && extra != nullptr && extra->prefix_id != 0 && layout.prefix_length > 0) {
                cache.name          = "qwen_image_2_1.prefix." + std::to_string(extra->prefix_id) +
                                      ".circular." + std::to_string(circular_x_enabled) + std::to_string(circular_y_enabled);
                if (detail_active) {
                    cache.name += ".detail." + std::to_string(std::hash<std::string>{}(detail_path));
                }
                cache.prefix_length = layout.prefix_length;
                if (prefix_cache_type != GGML_TYPE_COUNT) {
                    cache.type = prefix_cache_type;
                } else if (!prefix_cache_auto_f32 && flash_attn_enabled && !sage_attn_enabled &&
                           (attn_scale <= 0.f || attn_scale == 1.f)) {
                    cache.type = GGML_TYPE_F16;
                }
                cache.mode = has_prefix_cache(cache) ? QwenImage21PrefixCache::Mode::REUSE : QwenImage21PrefixCache::Mode::STORE;
                LOG_DEBUG("Qwen Image 2.1: prefix %s %" PRIu64 " (%" PRId64 " tokens, %s)",
                          cache.mode == QwenImage21PrefixCache::Mode::STORE ? "STORE" : "REUSE",
                          extra->prefix_id, cache.prefix_length, ggml_type_name(cache.type));
            }
            bool flash_attn_used = true;
            auto run             = [&](const QwenImage21PrefixCache& active_cache) {
                flash_attn_used    = true;
                auto checked_cache = active_cache;
                if (prefix_cache_type == GGML_TYPE_COUNT && active_cache.type == GGML_TYPE_F16) {
                    checked_cache.flash_attn_used = &flash_attn_used;
                }
                const bool cached = active_cache.mode == QwenImage21PrefixCache::Mode::REUSE;
                const int64_t detail_offset = detail_active ? QwenImage21DetailScale::template_len : 0;
                mask_data.clear();
                if (!cached) {
                    for (const auto& segment : layout.segments) {
                        sd::Tensor<float> mask;
                        if (segment.image_index < 0) {
                            const int64_t cols = segment.end - segment.start;
                            const int64_t rows = segment.end + detail_offset;
                            mask = sd::Tensor<float>::zeros({rows, cols});
                            for (int64_t q = segment.start; q < segment.end; ++q) {
                                for (int64_t k = q + 1; k < segment.end; ++k) {
                                    mask[(k + detail_offset) + rows * (q - segment.start)] = -INFINITY;
                                }
                            }
                        }
                        mask_data.push_back(std::move(mask));
                    }
                }
                auto build = [&]() {
                    auto graph = new_graph_custom(detail_active ? QWEN_IMAGE_GRAPH_SIZE * 3 : QWEN_IMAGE_GRAPH_SIZE * 2);
                    sd::PECacheKey pe_key("qwen_image_2_1.pe");
                    pe_key.add(layout.positions).add(cached).add(layout.prefix_length).add(config.axes_dim).add(config.head_dim);
                    pe_key.add(circular_x_enabled).add(circular_y_enabled);
                    for (const auto& region : layout.rope_layout.images) {
                        pe_key.add(region.begin).add(region.count).add(region.height_period).add(region.width_period);
                        pe_key.add(region.height_axis).add(region.width_axis);
                    }
                    auto pe = make_input(pe_cache_.get_or_create(pe_key, [&]() {
                        const auto first_position = layout.positions.begin() + (cached ? layout.prefix_length : 0);
                        Rope::Embedding embedding;
                        embedding.ids.assign(first_position, layout.positions.end());
                        const size_t offset             = cached ? static_cast<size_t>(layout.prefix_length) : 0;
                        embedding.positions.token_count = embedding.ids.size();
                        for (auto region : layout.rope_layout.images) {
                            if (region.begin >= offset) {
                                region.begin -= offset;
                                embedding.positions.images.push_back(region);
                            }
                        }
                        embedding.values     = Rope::embed_nd(embedding.ids, 1, 10000.f, config.axes_dim, embedding.layout, &embedding.frequencies);
                        auto values          = finish_rope_pe(std::move(embedding));
                        const int64_t tokens = static_cast<int64_t>(layout.positions.size()) - (cached ? layout.prefix_length : 0);
                        return sd::Tensor<float>({2, 2, config.head_dim / 2, tokens}, std::move(values));
                    }));
                    std::vector<ggml_tensor*> masks, ref_inputs;
                    for (const auto& mask : mask_data) {
                        masks.push_back(mask.empty() ? nullptr : make_input(mask));
                    }
                    if (!cached) {
                        for (const auto& ref : refs) {
                            ref_inputs.push_back(make_input(ref));
                        }
                    }
                    std::vector<ggml_tensor*> detail_inputs;
                    if (detail_active) {
                        detail_inputs.resize(config.num_layers * 2);
                        for (int i = 0; i < config.num_layers; ++i) {
                            const sd::Tensor<float>* dk = nullptr;
                            const sd::Tensor<float>* dv = nullptr;
                            if (detail_scale->get(i, &dk, &dv)) {
                                detail_inputs[static_cast<size_t>(i) * 2 + 0] = make_input(*dk);
                                detail_inputs[static_cast<size_t>(i) * 2 + 1] = make_input(*dv);
                            }
                        }
                    }
                    auto ctx = get_context(graph);
                    auto out = model.forward(&ctx, make_input(x), make_input(*inputs.timesteps), cached ? nullptr : make_input(context),
                                             ref_inputs, pe, layout, masks, checked_cache, detail_active ? &detail_inputs : nullptr);
                    if (!flash_attn_used) {
                        return static_cast<ggml_cgraph*>(nullptr);
                    }
                    ggml_build_forward_expand(graph, out);
                    return graph;
                };
                return restore_trailing_singleton_dims(GGMLRunner::compute(build, n_threads, false), x.dim());
            };
            auto result = run(cache);
            if (result.empty() && !flash_attn_used) {
                // Casting an F16 cache back to F32 cannot recover its original values.
                // Recompute the prefix before executing a graph that falls back from FA.
                free_cache_ctx_and_buffer();
                prefix_cache_auto_f32 = true;
                cache.type            = GGML_TYPE_F32;
                cache.mode            = QwenImage21PrefixCache::Mode::STORE;
                LOG_DEBUG("Qwen Image 2.1: Flash Attention unavailable; using F32 prefix caching for this sampling run");
                result = run(cache);
            }
            if (result.empty() && last_compute_status() == GGML_STATUS_ALLOC_FAILED &&
                (cache.mode != QwenImage21PrefixCache::Mode::NONE || has_cache_tensors())) {
                // The failed graph has ended before persistent inputs are released.
                free_cache_ctx_and_buffer();
                prefix_cache_disabled = true;
                LOG_WARN("Qwen Image 2.1: insufficient memory for prefix caching; retrying without it for this sampling run");
                return run(QwenImage21PrefixCache{});
            }
            if (!result.empty() && cache.mode == QwenImage21PrefixCache::Mode::STORE) {
                if (!has_prefix_cache(cache)) {
                    free_cache_ctx_and_buffer();
                    prefix_cache_disabled = true;
                    LOG_WARN("Qwen Image 2.1: incomplete prefix cache; disabling it for this sampling run");
                } else {
                    LOG_DEBUG("Qwen Image 2.1: cached prefix %" PRIu64 " (%" PRId64 " tokens, %s)", extra->prefix_id, layout.prefix_length, ggml_type_name(cache.type));
                }
            }
            return result;
        }
    };
}

#endif  // __SD_MODEL_DIFFUSION_QWEN_IMAGE_2_1_H__
