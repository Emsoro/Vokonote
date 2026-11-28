// SPDX-License-Identifier: MIT
#include "tokenizer.h"

#include "util.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace it {
namespace {

bool IsSpecial(const std::string& piece) {
    return !piece.empty() && piece.front() == '<' && piece.back() == '>';
}

// Marian/SentencePiece normalisation for English ASR output: trim, collapse
// whitespace, then mark word boundaries with U+2581. NFKC is intentionally
// left to the small table below (full Unicode normalisation is unnecessary
// for the English sentences this app translates).
std::string Normalize(const std::string& text) {
    std::string collapsed;
    bool previousSpace = true;
    for (unsigned char c : text) {
        const bool space = (c == ' ' || c == '\t' || c == '\n' || c == '\r');
        if (space) {
            if (!previousSpace) collapsed.push_back(' ');
        } else {
            collapsed.push_back(static_cast<char>(c));
        }
        previousSpace = space;
    }
    while (!collapsed.empty() && collapsed.back() == ' ') collapsed.pop_back();
    const std::string marker = "\xE2\x96\x81";
    std::string result;
    if (collapsed.empty() || collapsed.compare(0, marker.size(), marker) != 0)
        result = marker;
    for (size_t i = 0; i < collapsed.size(); ++i) {
        if (collapsed[i] == ' ') result += marker;
        else result.push_back(collapsed[i]);
    }
    return result;
}

} // namespace

bool Tokenizer::Load(const std::string& path) {
    std::string text;
    if (!ReadTextFile(path, text)) {
        Log("tokenizer: cannot read " + path);
        return false;
    }
    std::istringstream stream(text);
    std::string line;
    while (std::getline(stream, line)) {
        if (line.empty()) continue;
        const size_t first = line.find('\t');
        const size_t second = line.find('\t', first + 1);
        if (first == std::string::npos || second == std::string::npos) continue;
        Entry entry;
        entry.id = std::stoll(line.substr(0, first));
        entry.score = std::stof(line.substr(first + 1, second - first - 1));
        entry.piece = line.substr(second + 1);
        if (!entry.piece.empty() && entry.piece.back() == '\r') entry.piece.pop_back();
        maxPieceBytes_ = std::max(maxPieceBytes_, entry.piece.size());
        entries_.push_back(std::move(entry));
    }
    if (entries_.empty()) return false;
    byId_.resize(entries_.size() + 1, nullptr);
    byPiece_.reserve(entries_.size());
    for (size_t index = 0; index < entries_.size(); ++index) {
        const Entry& entry = entries_[index];
        if (entry.id >= 0 && static_cast<size_t>(entry.id) < byId_.size())
            byId_[static_cast<size_t>(entry.id)] = &entry;
        if (!IsSpecial(entry.piece)) byPiece_.emplace_back(entry.piece, index);
    }
    std::sort(byPiece_.begin(), byPiece_.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    return true;
}

const Tokenizer::Entry* Tokenizer::Find(const std::string& piece) const {
    auto it = std::lower_bound(byPiece_.begin(), byPiece_.end(), piece,
                               [](const auto& a, const std::string& value) {
                                   return a.first < value;
                               });
    if (it != byPiece_.end() && it->first == piece) return &entries_[it->second];
    return nullptr;
}

std::vector<int64_t> Tokenizer::Encode(const std::string& text) const {
    const std::string normalized = Normalize(text);
    struct Symbol { std::string piece; float score; };
    std::vector<Symbol> symbols;
    size_t i = 0;
    while (i < normalized.size()) {
        size_t used = 0;
        const size_t limit = std::min(maxPieceBytes_, normalized.size() - i);
        for (size_t length = limit; length >= 1; --length) {
            const Entry* found = Find(normalized.substr(i, length));
            if (found != nullptr) {
                symbols.push_back({found->piece, found->score});
                used = length;
                break;
            }
        }
        if (used == 0) {
            // Unknown byte: fall back to the individual UTF-8 byte.
            symbols.push_back({normalized.substr(i, 1), 0.0f});
            used = 1;
        }
        i += used;
    }

    while (symbols.size() > 1) {
        size_t bestPosition = 0;
        float bestScore = -1.0e30f;
        std::string bestPiece;
        for (size_t k = 0; k + 1 < symbols.size(); ++k) {
            if (symbols[k].piece.empty() || symbols[k + 1].piece.empty()) continue;
            const std::string merged = symbols[k].piece + symbols[k + 1].piece;
            const Entry* found = Find(merged);
            if (found == nullptr || IsSpecial(found->piece)) continue;
            // Higher score wins; ties go to the leftmost pair.
            if (found->score > bestScore) {
                bestScore = found->score;
                bestPosition = k;
                bestPiece = found->piece;
            }
        }
        if (bestPiece.empty()) break;
        symbols[bestPosition] = {bestPiece, bestScore};
        symbols.erase(symbols.begin() + static_cast<long>(bestPosition) + 1);
    }

    std::vector<int64_t> ids;
    ids.reserve(symbols.size() + 1);
    for (const auto& symbol : symbols) {
        const Entry* found = Find(symbol.piece);
        ids.push_back(found != nullptr ? found->id : 1); // 1 = <unk>
    }
    ids.push_back(0); // Marian EOS, also the decoder start token
    return ids;
}

std::string Tokenizer::Decode(const std::vector<int64_t>& ids) const {
    std::string result;
    for (int64_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= byId_.size()) continue;
        const Entry* entry = byId_[static_cast<size_t>(id)];
        if (entry == nullptr || IsSpecial(entry->piece)) continue;
        // Marian target pieces often carry a SentencePiece word marker as a
        // prefix (e.g. ▁我). Replace it everywhere, not only for a standalone
        // marker piece, otherwise the literal U+2581 glyph leaks into output.
        const std::string marker = "\xE2\x96\x81";
        std::string piece = entry->piece;
        size_t position = 0;
        while ((position = piece.find(marker, position)) != std::string::npos) {
            piece.replace(position, marker.size(), " ");
            position += 1;
        }
        result += piece;
    }
    std::string cleaned;
    bool previousSpace = false;
    for (char c : result) {
        const bool space = (c == ' ' || c == '\t' || c == '\n');
        if (space && previousSpace) continue;
        cleaned.push_back(space ? ' ' : c);
        previousSpace = space;
    }
    while (!cleaned.empty() && cleaned.front() == ' ') cleaned.erase(0, 1);
    while (!cleaned.empty() && cleaned.back() == ' ') cleaned.pop_back();
    return cleaned;
}

} // namespace it
