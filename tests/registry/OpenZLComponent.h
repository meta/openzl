// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <stddef.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "openzl/cpp/Compressor.hpp"
#include "openzl/cpp/DCtx.hpp"
#include "openzl/cpp/Input.hpp"
#include "openzl/cpp/Type.hpp"
#include "openzl/zl_ctransform.h"
#include "openzl/zl_localParams.h"
#include "openzl/zl_opaque_types.h"
#include "openzl/zl_reflection.h"
#include "openzl/zl_version.h"
#include "tests/datagen/DataGen.h"
#include "tests/registry/OpenZLInput.h"
#include "tests/utils.h" // @manual

namespace openzl::tests {

/**
 * Base class for components that can be used in OpenZL tests. A component
 * provides a set of predefined and generated node and graph configurations,
 * as well as predefined and generated inputs that MUST succeed for every
 * node and graph configuration.
 *
 * A component can be a node-only component, a graph-only component, or both.
 * There does not need to be a 1:1 mapping between components and nodes or
 * graphs. A single node or codec could have multiple components. Or a single
 * component could be used to test multiple nodes or graphs that are logically
 * similar. This is up to the authors discretion. However, if two nodes or
 * graphs require different inputs, they should be in different components, so
 * the inputs can be specialized to the component.
 *
 * These components are used in the OpenZL test suite to:
 * - Test every possible node and graph configuration against every input
 * - Test version compatbility tests against previous OpenZL versions
 * - Fuzz OpenZL components
 */
class OpenZLComponent {
   public:
    /**
     * @returns the CamelCase name for this component containing only
     alphanumeric
     * characters (not '_').
     *
     * NOTE: This name must be unique.
     */
    virtual std::string name() const = 0;

    /**
     * @returns the minimum format version that this component supports.
     */
    virtual int minFormatVersion() const = 0;

    /**
     * @returns the maximum format version that this component supports.
     * Non-deprecated components do not need to override this method.
     */
    virtual int maxFormatVersion() const
    {
        return ZL_MAX_FORMAT_VERSION;
    }

    /**
     * @returns true if the component is a standard component.
     */
    virtual bool isStandardComponent() const
    {
        return true;
    }

    /**
     * @returns true if the component supports serialization. This means that
     * any compressor using NodeIDs or GraphIDs from this component must be
     * deserializable after the `registerComponent(Compressor& compressor)`
     * call.
     */
    virtual bool supportsSerialization() const
    {
        return true;
    }

    /**
     * Registers the base component with the compressor so it can be used within
     * serialized compressors when `supportsSerialization()` returns true.
     * Standard components do not need to implement this method, since there is
     * nothing to register.
     */
    virtual void registerComponent(Compressor& compressor) const
    {
        (void)compressor;
    }

    /**
     * Registers the component with the DCtx. Standard components do not need to
     * implement this method, since there is nothing to register.
     */
    virtual void registerComponent(DCtx& dctx) const
    {
        (void)dctx;
    }

    /**
     * @returns The maximum compressed size of @p inputs.
     * Components can override this if ZL_compressBound() is not large enough,
     * e.g. because it expands the inputs significantly.
     */
    virtual size_t compressBound(poly::span<const Input> inputs) const
    {
        size_t totalSrcSize = 0;
        for (const auto& input : inputs) {
            totalSrcSize += input.contentSize();
            if (input.type() == openzl::Type::String) {
                totalSrcSize += input.numElts() * sizeof(*input.stringLens());
            }
        }
        totalSrcSize += inputs.size() * 256;
        return ZL_COMPRESSBOUND_UNGUARDED(totalSrcSize);
    }

    /**
     * @returns A list of predefined node configurations for this component.
     *
     * Graph-only components should not implement this method.
     */
    virtual std::vector<NodeID> predefinedNodes(Compressor& compressor) const
    {
        return {};
    }

    /**
     * @returns A list of predefined graph configurations for this component.
     *
     * Node-only components should not implement this method.
     */
    virtual std::vector<GraphID> predefinedGraphs(Compressor& compressor) const
    {
        return {};
    }

    /**
     * @returns A list of at most `num` generated node configurations for this
     * component. This method should only be overridden if there are interesting
     * node configurations that are not covered by `predefinedNodes()`.
     *
     * Graph-only components should not implement this method.
     */
    virtual std::vector<NodeID> generateNodes(
            Compressor& compressor,
            datagen::DataGen& gen,
            size_t num) const
    {
        return {};
    }

    /**
     * @param gen Random number generator (may be backed by a fuzzer or PRNG).
     * @param num Generate at most this number of inputs.
     * @param maxInputSize Each input should be at most this large. This can be
     * interpreted as a loose bound, rather than a strict limit if needed.
     * @returns A list of at most `num` generated graph configurations for this
     * component. This method should only be overridden if there are interesting
     * graph configurations that are not covered by `predefinedGraphs()`.
     *
     * Node-only components should not implement this method.
     */
    virtual std::vector<GraphID> generateGraphs(
            Compressor& compressor,
            datagen::DataGen& gen,
            size_t num) const
    {
        return {};
    }

    /**
     * @returns A list of predefined inputs for this component that MUST succeed
     * compression for every NodeID and GraphID returned by any of the
     * predefined*() or generate*() methods.
     *
     * @note If not all inputs are valid for all nodes and graphs, you should
     * use the generateInputs() method, which is given the GraphID.
     */
    virtual std::vector<std::unique_ptr<OpenZLInput>> predefinedInputs()
            const = 0;

    /**
     * Generates a list of inputs to test the @p graphID that MUST succeed
     * compression. These inputs will only be used to test this @p graphID,
     * so do not need to succeed in general for all possible nodes & graphs.
     *
     * @param gen Random number generator (may be backed by a fuzzer or PRNG).
     * @param num Generate at most this number of inputs.
     * @param maxInputSize Each input should be at most this large. This can be
     * interpreted as a loose bound, rather than a strict limit if needed.
     * @param compressor The compressor that owns the @p graphID.
     * @param graphID The graph that the inputs will be compressed against.
     * This graph comes either from predefinedGraphs() or generateGraphs(), or
     * is a static graph with the head node from either predefinedNodes() or
     * generatedNodes(). You can use this graphID to query the compressor for
     * its parameters, so you can generate inputs that are compatible with the
     * graph. These inputs will only be used to test this one @p graphID.
     * @returns A list of at most `num` generated inputs for this component that
     * MUST succeed compression for every NodeID and GraphID returned by any of
     * the predefined*() or generate*() methods. If there aren't interesting
     * inputs beyond the predefined inputs, this method should not be
     * overridden.
     */
    virtual std::vector<std::unique_ptr<OpenZLInput>> generateInputs(
            datagen::DataGen& gen,
            size_t num,
            size_t maxInputSize,
            const Compressor& compressor,
            GraphID graphID) const
    {
        return {};
    }

    /**
     * @returns true if the component implements generateDictTestCase().
     */
    virtual bool supportsDictionaries() const
    {
        return false;
    }

    struct DictTestCase {
        /// A graph that uses one or more dictionaries from @p fatBundle.
        GraphID graph;
        /// The fat bundle that contains every dictionary used by @p graph.
        std::vector<uint8_t> fatBundle;
        /// Inputs that MUST succeed compression with @p graph.
        std::vector<std::unique_ptr<OpenZLInput>> inputs;
        /// The minimum format version that supports @p graph.
        int minFormatVersion;
    };

    /**
     * Generates a graph that uses dictionaries, along with the dictionaries
     * and inputs to test it with. Inputs should be able to take advantage of
     * the dictionary, so that the dictionary is exercised in decompression.
     *
     * Only called for components where supportsDictionaries() is true.
     *
     * @param compressor The compressor that will own the returned graph.
     * This method must load the fat bundle into @p compressor, so that the
     * graph can be validated.
     * @param maxInputSize Each input should be at most this large. This can be
     * interpreted as a loose bound, rather than a strict limit if needed.
     * @param allowMalformedDict If true, the dictionaries do not need to be
     * well-formed, and compression is allowed to fail (including while loading
     * the bundle into @p compressor, which may throw). If false, the
     * dictionaries and inputs MUST be valid.
     */
    virtual DictTestCase generateDictTestCase(
            Compressor& compressor,
            datagen::DataGen& gen,
            size_t maxInputSize,
            bool allowMalformedDict) const
    {
        throw std::runtime_error("Dictionaries are not supported");
    }

    /**
     * A node or graph whose local parameters this component's codec reads,
     * and the IDs it reads them under.
     */
    struct ParamTarget {
        std::variant<NodeID, GraphID> target;
        std::vector<int> paramIds;
    };

    /**
     * @returns The nodes and graphs of this component that read local
     * parameters, with the IDs they read.
     *
     * The test framework builds these with int and copy parameters of
     * arbitrary values and sizes under these IDs ("untrusted parameters"), as a
     * serialized compressor from an untrusted source can. Unlike the graphs
     * from predefined*() and generate*(), compression with untrusted parameters
     * may fail, but it must not crash, and a frame it produces must round
     * trip. See `generateUntrustedParamGraphs()`.
     *
     * The default lists the head node of every predefined graph and every
     * predefined node that carries local parameters. Override it to add
     * parameters a codec reads that its nodes don't carry when registered,
     * e.g. ones a graph only sets at runtime.
     */
    virtual std::vector<ParamTarget> paramTargets(Compressor& compressor) const
    {
        std::vector<ParamTarget> targets;
        auto addNode = [&](NodeID node) {
            auto ids = paramIds(
                    ZL_Compressor_Node_getLocalParams(compressor.get(), node));
            if (ids.empty()) {
                return;
            }
            targets.push_back({ node, std::move(ids) });
        };
        for (auto node : predefinedNodes(compressor)) {
            addNode(node);
        }
        for (auto graph : predefinedGraphs(compressor)) {
            const auto head =
                    ZL_Compressor_Graph_getHeadNode(compressor.get(), graph);
            if (ZL_NodeID_isValid(head)) {
                addNode(head);
                continue;
            }
            auto ids = paramIds(ZL_Compressor_Graph_getLocalParams(
                    compressor.get(), graph));
            if (!ids.empty()) {
                targets.push_back({ graph, std::move(ids) });
            }
        }
        return targets;
    }

    /**
     * @returns The IDs of all int, copy and reference parameters in @p params.
     */
    static std::vector<int> paramIds(const ZL_LocalParams& params)
    {
        std::vector<int> ids;
        for (size_t i = 0; i < params.intParams.nbIntParams; ++i) {
            ids.push_back(params.intParams.intParams[i].paramId);
        }
        for (size_t i = 0; i < params.copyParams.nbCopyParams; ++i) {
            ids.push_back(params.copyParams.copyParams[i].paramId);
        }
        for (size_t i = 0; i < params.refParams.nbRefParams; ++i) {
            ids.push_back(params.refParams.refParams[i].paramId);
        }
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        return ids;
    }

    struct Benchmark {
        std::string name;
        GraphID graph;
        std::vector<std::unique_ptr<OpenZLInput>> inputs;
    };

    /**
     * @returns A list of benchmarks to run.
     *
     * These benchmarks will be run in two modes:
     *
     * - Overall mode: All the benchmarks will be combined into a single summary
     *                 benchmark for the component.
     * - Detailed Mode: Each benchmark will be run individually.
     *
     * It is recommended to make each benchmark approximately the same "weight"
     * so that in summary mode they all contribute to the overall result. E.g.
     * if one scenario processes 100 bytes, and another processes 1MB, the first
     * scenario won't practically contribute to the summary result.
     *
     * These benchmarks should aim to be the minimal set that captures the
     * interesting behavior of the component.
     */
    virtual std::vector<Benchmark> benchmarks(
            Compressor& compressor,
            datagen::DataGen& gen) const
    {
        return {};
    }

    virtual ~OpenZLComponent() = default;

   private:
};

} // namespace openzl::tests
