// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/graph_text.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <stdexcept>

namespace openzl::gpu::testkit {

namespace {

class Parser {
   public:
    explicit Parser(std::string_view text) : text_{ text } {}

    GraphNode parse()
    {
        GraphNode node = parseNode();
        if (pos_ != text_.size()) {
            fail("unexpected text");
        }
        return node;
    }

   private:
    [[noreturn]] void fail(const std::string& what) const
    {
        throw std::invalid_argument(
                "graph text: " + what + " at offset " + std::to_string(pos_)
                + " of \"" + std::string{ text_ } + "\"");
    }

    bool peek(char c) const
    {
        return pos_ < text_.size() && text_[pos_] == c;
    }

    void expect(char c)
    {
        if (!peek(c)) {
            fail(std::string{ "expected '" } + c + "'");
        }
        ++pos_;
    }

    uint32_t parseNumber()
    {
        const size_t begin = pos_;
        uint64_t value     = 0;
        while (pos_ < text_.size()
               && std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
            value = value * 10 + static_cast<uint64_t>(text_[pos_] - '0');
            if (value > UINT32_MAX) {
                fail("number too large");
            }
            ++pos_;
        }
        if (pos_ == begin) {
            fail("expected a number");
        }
        return static_cast<uint32_t>(value);
    }

    // A stream label: "b", or one of 's', 'n', 'v' and a width.
    void parseLabel(GraphNode& node)
    {
        if (pos_ >= text_.size()) {
            fail("expected a stream type");
        }
        node.type = text_[pos_++];
        if (node.type == 'b') {
            node.width = 1;
            return;
        }
        if (node.type != 's' && node.type != 'n' && node.type != 'v') {
            --pos_;
            fail("unknown stream type");
        }
        node.width = parseNumber();
        if (node.width == 0) {
            fail(node.type == 'v' ? "string streams are not supported"
                                  : "zero element width");
        }
    }

    GraphNode parseNode()
    {
        GraphNode node;
        if (peek('c')) {
            fail("custom codecs are not supported");
        }
        if (pos_ < text_.size()
            && std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
            node.codec = parseNumber();
            if (node.codec == 0) {
                fail("codec ID 0");
            }
            expect(':');
            parseLabel(node);
            parseChildren(node);
            return node;
        }
        parseLabel(node);
        return node;
    }

    void parseChildren(GraphNode& node)
    {
        // Each nesting level takes a stack frame of parseNode(), so very deep
        // text would overflow the stack. Decode graphs are far shallower.
        constexpr size_t kMaxDepth = 64;
        if (++depth_ > kMaxDepth) {
            fail("the graph is nested more than 64 levels deep");
        }
        expect('(');
        char separator = 0;
        while (true) {
            node.children.push_back(parseNode());
            if (peek(')')) {
                break;
            }
            if (!peek(',') && !peek('|')) {
                fail("expected ',', '|' or ')'");
            }
            if (separator != 0 && text_[pos_] != separator) {
                fail("mixed ',' and '|'");
            }
            separator = text_[pos_++];
        }
        expect(')');
        --depth_;
        node.split = peek('*');
        if (node.split) {
            ++pos_;
            if (separator == ',') {
                fail("',' inside a split codec");
            }
        } else if (separator == '|') {
            fail("'|' outside a split codec");
        }
    }

    std::string_view text_;
    size_t pos_   = 0;
    size_t depth_ = 0;
};

} // namespace

GraphNode parseGraphText(std::string_view text)
{
    if (text.find(';') != std::string_view::npos) {
        throw std::invalid_argument(
                "graph text: several root streams are not supported: \""
                + std::string{ text } + "\"");
    }
    return Parser{ text }.parse();
}

std::string graphText(const GraphNode& node)
{
    std::string label = node.type == 'b'
            ? std::string{ "b" }
            : std::string{ node.type } + std::to_string(node.width);
    if (node.stored()) {
        return label;
    }
    std::vector<std::string> children;
    children.reserve(node.children.size());
    for (const GraphNode& child : node.children) {
        children.push_back(graphText(child));
    }
    if (node.split) {
        std::sort(children.begin(), children.end());
    }
    std::string text = std::to_string(node.codec) + ":" + label + "(";
    for (size_t i = 0; i < children.size(); ++i) {
        text += (i == 0 ? "" : (node.split ? "|" : ",")) + children[i];
    }
    return text + ")" + (node.split ? "*" : "");
}

} // namespace openzl::gpu::testkit
