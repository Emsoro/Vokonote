// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace it {

// A small SentencePiece-BPE decoder/encoder driven by the TSV files produced
// by tools/make_vocab.py. No SentencePiece C++ dependency at runtime.
class Tokenizer final {
public:
    bool Load(const std::string& tsvPathUtf8);

    // Returns token ids including the trailing Marian EOS id (0).
    std::vector<int64_t> Encode(const std::string& text) const;

    // Joins pieces, replaces the SentencePiece word marker with a space and
    // drops special tokens.
    std::string Decode(const std::vector<int64_t>& ids) const;

private:
    struct Entry {
        int64_t id;
        float score;
        std::string piece;
    };
    std::vector<Entry> entries_;
    std::vector<const Entry*> byId_;
    std::vector<std::pair<std::string, size_t>> byPiece_; // sorted by piece
    size_t maxPieceBytes_ = 1;

    const Entry* Find(const std::string& piece) const;
};

} // namespace it
