// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <vector>

namespace it {

std::wstring Utf8ToWide(const std::string& text);
std::string WideToUtf8(const std::wstring& text);

// Directory that contains the running exe, as a UTF-8 path with a trailing slash.
std::string ExeDirUtf8();
std::string JoinPath(const std::string& dir, const std::string& name);

bool ReadTextFile(const std::string& path, std::string& out);

// Appends a line to vokonote.log next to the exe. Convenient for a GUI
// process that has no console; safe to call from any thread.
void Log(const std::string& line);

// Removes legacy ASR rich-text tags (SenseVoice style): <|en|><|NEUTRAL|>...
// Returns the language tag ("en", "zh", ...) and the plain text.
struct AsrText {
    std::string language;
    std::string text;
};
AsrText StripAsrTags(const std::string& raw);

std::vector<std::string> SplitUtf8Chars(const std::string& text);

} // namespace it
