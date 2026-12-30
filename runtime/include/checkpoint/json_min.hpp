#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace edge_infer::checkpoint {

// Minimal, zero-dependency, strict JSON parser for config.json and safetensors
// metadata headers. Rejects trailing data, non-finite numbers, duplicate keys
// and excessive nesting depth.
struct JsonValue {
  using Array = std::vector<JsonValue>;
  using Object = std::map<std::string, JsonValue>;
  using Storage = std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object>;

  Storage value = nullptr;

  bool is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(value); }
  bool is_bool() const noexcept { return std::holds_alternative<bool>(value); }
  bool is_int() const noexcept { return std::holds_alternative<int64_t>(value); }
  bool is_number() const noexcept {
    return std::holds_alternative<int64_t>(value) || std::holds_alternative<double>(value);
  }
  bool is_string() const noexcept { return std::holds_alternative<std::string>(value); }
  bool is_array() const noexcept { return std::holds_alternative<Array>(value); }
  bool is_object() const noexcept { return std::holds_alternative<Object>(value); }

  bool as_bool(const char* name = "value") const {
    if (!is_bool()) throw std::invalid_argument(std::string("Expected JSON boolean: ") + name);
    return std::get<bool>(value);
  }
  int64_t as_int(const char* name = "value") const {
    if (!is_int()) throw std::invalid_argument(std::string("Expected JSON integer: ") + name);
    return std::get<int64_t>(value);
  }
  double as_number(const char* name = "value") const {
    if (is_int()) return static_cast<double>(std::get<int64_t>(value));
    if (std::holds_alternative<double>(value)) return std::get<double>(value);
    throw std::invalid_argument(std::string("Expected JSON number: ") + name);
  }
  const std::string& as_string(const char* name = "value") const {
    if (!is_string()) throw std::invalid_argument(std::string("Expected JSON string: ") + name);
    return std::get<std::string>(value);
  }
  const Array& as_array(const char* name = "value") const {
    if (!is_array()) throw std::invalid_argument(std::string("Expected JSON array: ") + name);
    return std::get<Array>(value);
  }
  const Object& as_object(const char* name = "value") const {
    if (!is_object()) throw std::invalid_argument(std::string("Expected JSON object: ") + name);
    return std::get<Object>(value);
  }

  bool contains(const std::string& key) const {
    return is_object() && std::get<Object>(value).count(key) > 0;
  }
  const JsonValue& at(const std::string& key) const {
    const auto& obj = as_object(key.c_str());
    auto it = obj.find(key);
    if (it == obj.end()) throw std::invalid_argument("Missing JSON key: " + key);
    return it->second;
  }
};

namespace detail {

class JsonParser {
 public:
  explicit JsonParser(std::string_view input) : s_(input) {}

  JsonValue parse() {
    skip_ws();
    auto v = parse_value(0);
    skip_ws();
    if (pos_ != s_.size()) throw std::invalid_argument("Unexpected trailing bytes in JSON");
    return v;
  }

 private:
  static constexpr int kMaxDepth = 64;

  void skip_ws() {
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
      else break;
    }
  }

  char peek() const {
    if (pos_ >= s_.size()) throw std::invalid_argument("Unexpected end of JSON");
    return s_[pos_];
  }

  JsonValue parse_value(int depth) {
    if (depth > kMaxDepth) throw std::invalid_argument("JSON nesting depth exceeded");
    skip_ws();
    const char c = peek();
    if (c == '{') return parse_object(depth + 1);
    if (c == '[') return parse_array(depth + 1);
    if (c == '"') return JsonValue{parse_string()};
    if (c == 't') return parse_literal("true", JsonValue{true});
    if (c == 'f') return parse_literal("false", JsonValue{false});
    if (c == 'n') return parse_literal("null", JsonValue{nullptr});
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
    throw std::invalid_argument(std::string("Unexpected JSON character: ") + c);
  }

  JsonValue parse_literal(std::string_view lit, JsonValue result) {
    if (s_.substr(pos_, lit.size()) != lit) {
      throw std::invalid_argument("Invalid JSON literal");
    }
    pos_ += lit.size();
    return result;
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  uint32_t parse_hex4() {
    if (pos_ + 4 > s_.size()) throw std::invalid_argument("Truncated JSON unicode escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = s_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else throw std::invalid_argument("Invalid hex digit in JSON unicode escape");
    }
    return v;
  }

  std::string parse_string() {
    if (s_[pos_++] != '"') throw std::invalid_argument("Expected '\"' in JSON string");
    std::string out;
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') return out;
      if (static_cast<unsigned char>(c) < 0x20) {
        throw std::invalid_argument("Unescaped control character in JSON string");
      }
      if (c == '\\') {
        if (pos_ >= s_.size()) throw std::invalid_argument("Truncated JSON escape");
        const char e = s_[pos_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = parse_hex4();
            if (cp >= 0xD800 && cp <= 0xDBFF) {
              if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                throw std::invalid_argument("Invalid UTF-16 surrogate pair in JSON");
              }
              pos_ += 2;
              const uint32_t low = parse_hex4();
              if (low < 0xDC00 || low > 0xDFFF) {
                throw std::invalid_argument("Invalid UTF-16 low surrogate in JSON");
              }
              cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
            }
            append_utf8(out, cp);
            break;
          }
          default: throw std::invalid_argument("Invalid JSON escape sequence");
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::invalid_argument("Unterminated JSON string");
  }

  JsonValue parse_number() {
    const size_t start = pos_;
    bool is_float = false;
    if (s_[pos_] == '-') ++pos_;
    if (pos_ >= s_.size()) throw std::invalid_argument("Invalid JSON number");
    if (s_[pos_] == '0') {
      ++pos_;
    } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    } else {
      throw std::invalid_argument("Invalid JSON number");
    }
    if (pos_ < s_.size() && s_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
        throw std::invalid_argument("Invalid JSON fraction");
      }
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
        throw std::invalid_argument("Invalid JSON exponent");
      }
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    }
    const std::string token(s_.substr(start, pos_ - start));
    if (!is_float) {
      char* endp = nullptr;
      errno = 0;
      const long long iv = std::strtoll(token.c_str(), &endp, 10);
      if (errno == 0 && endp == token.c_str() + token.size()) {
        return JsonValue{static_cast<int64_t>(iv)};
      }
    }
    char* endp = nullptr;
    errno = 0;
    const double dv = std::strtod(token.c_str(), &endp);
    if (errno != 0 || endp != token.c_str() + token.size() || !std::isfinite(dv)) {
      throw std::invalid_argument("Invalid or non-finite JSON number: " + token);
    }
    return JsonValue{dv};
  }

  JsonValue parse_array(int depth) {
    ++pos_;  // '['
    JsonValue::Array arr;
    skip_ws();
    if (peek() == ']') {
      ++pos_;
      return JsonValue{std::move(arr)};
    }
    while (true) {
      arr.push_back(parse_value(depth));
      skip_ws();
      const char c = peek();
      if (c == ']') {
        ++pos_;
        return JsonValue{std::move(arr)};
      }
      if (c != ',') throw std::invalid_argument("Expected ',' or ']' in JSON array");
      ++pos_;
    }
  }

  JsonValue parse_object(int depth) {
    ++pos_;  // '{'
    JsonValue::Object obj;
    skip_ws();
    if (peek() == '}') {
      ++pos_;
      return JsonValue{std::move(obj)};
    }
    while (true) {
      skip_ws();
      std::string key = parse_string();
      skip_ws();
      if (peek() != ':') throw std::invalid_argument("Expected ':' in JSON object");
      ++pos_;
      JsonValue val = parse_value(depth);
      if (!obj.emplace(std::move(key), std::move(val)).second) {
        throw std::invalid_argument("Duplicate key in JSON object");
      }
      skip_ws();
      const char c = peek();
      if (c == '}') {
        ++pos_;
        return JsonValue{std::move(obj)};
      }
      if (c != ',') throw std::invalid_argument("Expected ',' or '}' in JSON object");
      ++pos_;
    }
  }

  std::string_view s_;
  size_t pos_ = 0;
};

}  // namespace detail

inline JsonValue parse_json(std::string_view text) {
  return detail::JsonParser(text).parse();
}

}  // namespace edge_infer::checkpoint
