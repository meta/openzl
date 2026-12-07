// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "tests/registry/UntrustedParams.h"

#include <climits>
#include <string>

#include "openzl/zl_reflection.h"
#include "tests/local_params_utils.h"
#include "tests/utils.h"

namespace openzl::tests {
namespace {

struct UntrustedParam {
    int id;
    bool isCopy;
    int intValue;
    std::string copyValue;
};

/**
 * @returns Whether @p untrusted has a parameter of the same kind (int or copy)
 * and ID. A serialized compressor holds one value per kind and ID: each kind is
 * a map keyed by ID, and serialization keeps only the first of several
 * parameters sharing one. An int and a copy parameter may share an ID, since
 * the two kinds are stored separately.
 */
bool replaces(const std::vector<UntrustedParam>& untrusted, int id, bool isCopy)
{
    for (const auto& param : untrusted) {
        if (param.id == id && param.isCopy == isCopy) {
            return true;
        }
    }
    return false;
}

ZL_LocalParams targetParams(
        const Compressor& compressor,
        const OpenZLComponent::ParamTarget& target)
{
    if (const auto* node = std::get_if<NodeID>(&target.target)) {
        return ZL_Compressor_Node_getLocalParams(compressor.get(), *node);
    }
    return ZL_Compressor_Graph_getLocalParams(
            compressor.get(), std::get<GraphID>(target.target));
}

/**
 * Registers the target with @p untrusted parameters in place of its own of the
 * same kind and ID. Its own parameters come first, so if both were kept,
 * serialization would drop the untrusted one and the round tripped graph would
 * carry the target's valid value instead. Its parameters of the other kind
 * under the same ID are kept, since a serialized compressor can carry both and
 * a codec may read the wrong kind. Its reference parameters are kept, since a
 * serialized compressor can't change them, and an untrusted copy parameter
 * under a reference parameter's ID is what a codec must ignore.
 */
GraphID registerUntrustedParamGraph(
        Compressor& compressor,
        const OpenZLComponent::ParamTarget& target,
        const std::vector<UntrustedParam>& untrusted)
{
    const ZL_LocalParams own = targetParams(compressor, target);
    LocalParams params;
    for (size_t i = 0; i < own.intParams.nbIntParams; ++i) {
        const auto& param = own.intParams.intParams[i];
        if (!replaces(untrusted, param.paramId, false)) {
            params.push_back(param);
        }
    }
    for (size_t i = 0; i < own.copyParams.nbCopyParams; ++i) {
        const auto& param = own.copyParams.copyParams[i];
        if (!replaces(untrusted, param.paramId, true)) {
            params.push_back(param);
        }
    }
    for (size_t i = 0; i < own.refParams.nbRefParams; ++i) {
        params.push_back(own.refParams.refParams[i]);
    }
    for (const auto& param : untrusted) {
        if (param.isCopy) {
            params.push_back(
                    ZL_CopyParam{ .paramId   = param.id,
                                  .paramPtr  = param.copyValue.data(),
                                  .paramSize = param.copyValue.size() });
        } else {
            params.push_back(param.id, param.intValue);
        }
    }

    if (const auto* node = std::get_if<NodeID>(&target.target)) {
        const ZL_ParameterizedNodeDesc desc = { .node        = *node,
                                                .localParams = &*params };
        const ZL_NodeID untrustedNode = ZL_Compressor_registerParameterizedNode(
                compressor.get(), &desc);
        if (!ZL_NodeID_isValid(untrustedNode)) {
            return ZL_GRAPH_ILLEGAL;
        }
        return buildTrivialGraph(compressor.get(), untrustedNode);
    }
    const ZL_ParameterizedGraphDesc desc = {
        .graph       = std::get<GraphID>(target.target),
        .localParams = &*params,
    };
    return ZL_Compressor_registerParameterizedGraph(compressor.get(), &desc);
}

UntrustedParam generateUntrustedParam(
        const OpenZLComponent::ParamTarget& target,
        datagen::DataGen& gen)
{
    UntrustedParam param{};
    // Mostly the IDs the target reads, but also others, since a codec may
    // read IDs its registration doesn't set.
    param.id = !target.paramIds.empty() && gen.coin("use_target_param_id", 0.9f)
            ? gen.choices("param_id", target.paramIds)
            : gen.i32_range("param_id", 0, 1023);
    param.isCopy = gen.coin("is_copy_param", 0.75f);
    if (param.isCopy) {
        param.copyValue = gen.randString("copy_param_value", 64);
    } else {
        param.intValue = gen.i32_range("int_param_value", INT_MIN, INT_MAX);
    }
    return param;
}

/**
 * @returns The standard node @p node was built from, or `ZL_NODE_ILLEGAL` if it
 * wasn't built from one.
 */
NodeID standardBaseNode(const Compressor& compressor, NodeID node)
{
    for (auto base = ZL_Compressor_Node_getBaseNodeID(compressor.get(), node);
         ZL_NodeID_isValid(base);
         base = ZL_Compressor_Node_getBaseNodeID(compressor.get(), base)) {
        node = base;
    }
    return ZL_Compressor_Node_isStandard(compressor.get(), node)
            ? node
            : ZL_NODE_ILLEGAL;
}

/**
 * @returns The targets of @p component that a serialized compressor can
 * contain. A component that doesn't support serialization registers nodes that
 * would make @p compressor unserializable, such as ones carrying a callback, so
 * its targets are found on a scratch compressor and replaced by the standard
 * nodes they were built from: those are what a serialized compressor can put
 * untrusted parameters on, and they are valid in any compressor.
 */
std::vector<OpenZLComponent::ParamTarget> serializableParamTargets(
        const OpenZLComponent& component,
        Compressor& compressor)
{
    if (component.supportsSerialization()) {
        return component.paramTargets(compressor);
    }
    Compressor scratch;
    std::vector<OpenZLComponent::ParamTarget> targets;
    for (auto& target : component.paramTargets(scratch)) {
        const auto* node = std::get_if<NodeID>(&target.target);
        if (node == nullptr) {
            continue;
        }
        const auto base = standardBaseNode(scratch, *node);
        if (ZL_NodeID_isValid(base)) {
            targets.push_back({ base, std::move(target.paramIds) });
        }
    }
    return targets;
}

} // namespace

std::vector<GraphID> generateUntrustedParamGraphs(
        const OpenZLComponent& component,
        Compressor& compressor,
        datagen::DataGen& gen,
        size_t num)
{
    const auto targets = serializableParamTargets(component, compressor);
    std::vector<GraphID> graphs;
    if (targets.empty()) {
        return graphs;
    }
    for (size_t i = 0; i < num; ++i) {
        const auto& target = targets[gen.usize_range(
                "untrusted_param_target", 0, targets.size() - 1)];
        std::vector<UntrustedParam> untrusted;
        const size_t nbParams = gen.usize_range("num_untrusted_params", 1, 4);
        for (size_t p = 0; p < nbParams; ++p) {
            auto param = generateUntrustedParam(target, gen);
            // Serialization would keep only the first of two parameters of the
            // same kind and ID.
            if (!replaces(untrusted, param.id, param.isCopy)) {
                untrusted.push_back(std::move(param));
            }
        }
        const auto graph =
                registerUntrustedParamGraph(compressor, target, untrusted);
        if (ZL_GraphID_isValid(graph)) {
            graphs.push_back(graph);
        }
    }
    return graphs;
}

std::vector<GraphID> enumerateUntrustedParamGraphs(
        const OpenZLComponent& component,
        Compressor& compressor,
        datagen::DataGen& gen)
{
    std::vector<GraphID> graphs;
    for (const auto& target : component.paramTargets(compressor)) {
        for (const int id : target.paramIds) {
            std::vector<UntrustedParam> variants;
            for (const size_t size : { 1, 16, 64 }) {
                variants.push_back(
                        { id,
                          true,
                          0,
                          gen.randStringWithLength("copy_param_value", size) });
            }
            variants.push_back(
                    { id,
                      false,
                      gen.i32_range("int_param_value", INT_MIN, INT_MAX),
                      {} });
            for (const auto& variant : variants) {
                const auto graph = registerUntrustedParamGraph(
                        compressor, target, { variant });
                if (ZL_GraphID_isValid(graph)) {
                    graphs.push_back(graph);
                }
            }
        }
    }
    return graphs;
}

} // namespace openzl::tests
