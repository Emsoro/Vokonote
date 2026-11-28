// SPDX-License-Identifier: MIT
#include "util.h"

#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <mutex>

namespace it {

std::wstring Utf8ToWide(const std::string& text) {
    if (text.empty()) return {};
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.c_str(),
                                         static_cast<int>(text.size()), nullptr, 0);
    if (size <= 0) return {};
    std::wstring result(static_cast<size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()),
                        result.data(), size);
    return result;
}

std::string WideToUtf8(const std::wstring& text) {
    if (text.empty()) return {};
    const int size = WideCharToMultiByte(CP_UTF8, 0, text.c_str(),
                                         static_cast<int>(text.size()), nullptr, 0,
                                         nullptr, nullptr);
    if (size <= 0) return {};
    std::string result(static_cast<size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.c_str(), static_cast<int>(text.size()),
                        result.data(), size, nullptr, nullptr);
    return result;
}

std::string ExeDirUtf8() {
    wchar_t buffer[MAX_PATH]{};
    const DWORD n = GetModuleFileNameW(nullptr, buffer, MAX_PATH);
    std::wstring path(buffer, n);
    const size_t slash = path.find_last_of(L"\\/");
    if (slash != std::wstring::npos) path.resize(slash + 1);
    return WideToUtf8(path);
}

std::string JoinPath(const std::string& dir, const std::string& name) {
    if (!dir.empty() && (dir.back() == '\\' || dir.back() == '/')) return dir + name;
    return dir + "\\" + name;
}

bool ReadTextFile(const std::string& path, std::string& out) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    out.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    return true;
}

void Log(const std::string& line) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> guard(mutex);

    // 客户机可能把程序装在 Program Files 等无写权限的目录，失败时回退到 %TEMP%。
    const auto writeToFile = [&line](const std::wstring& path, bool fallback) -> bool {
        FILE* file = nullptr;
        if (_wfopen_s(&file, path.c_str(), L"ab") != 0 || file == nullptr) return false;
        SYSTEMTIME now{};
        GetLocalTime(&now);
        if (fallback) {
            std::fprintf(file, "[%02d:%02d:%02d.%03d] log: exe dir not writable, using temp\n",
                         now.wHour, now.wMinute, now.wSecond, now.wMilliseconds);
        }
        std::fprintf(file, "[%02d:%02d:%02d.%03d] %s\n", now.wHour, now.wMinute,
                     now.wSecond, now.wMilliseconds, line.c_str());
        std::fclose(file);
        return true;
    };

    const std::wstring exePath = Utf8ToWide(JoinPath(ExeDirUtf8(), "vokonote.log"));
    if (writeToFile(exePath, false)) return;

    wchar_t temp[MAX_PATH]{};
    const DWORD count = GetTempPathW(MAX_PATH, temp);
    if (count > 0 && count < MAX_PATH) {
        writeToFile(std::wstring(temp) + L"vokonote.log", true);
    }
}

AsrText StripAsrTags(const std::string& raw) {
    AsrText result;
    std::string plain;
    size_t i = 0;
    while (i < raw.size()) {
        if (raw.compare(i, 2, "<|") == 0) {
            const size_t end = raw.find("|>", i + 2);
            if (end != std::string::npos) {
                std::string tag;
                for (char c : raw.substr(i + 2, end - i - 2))
                    if (c != ' ' && c != '\t') tag.push_back(c);
                if (tag == "zh" || tag == "en" || tag == "yue" || tag == "ja" || tag == "ko")
                    result.language = tag;
                i = end + 2;
                continue;
            }
        }
        plain.push_back(raw[i]);
        ++i;
    }
    // SenseVoice uses U+2581 (▁) as a word separator in some exports.
    result.text = plain;
    return result;
}

std::vector<std::string> SplitUtf8Chars(const std::string& text) {
    std::vector<std::string> result;
    size_t i = 0;
    while (i < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        size_t length = 1;
        if (c >= 0xF0) length = 4;
        else if (c >= 0xE0) length = 3;
        else if (c >= 0xC0) length = 2;
        length = std::min(length, text.size() - i);
        result.emplace_back(text.substr(i, length));
        i += length;
    }
    return result;
}

} // namespace it
