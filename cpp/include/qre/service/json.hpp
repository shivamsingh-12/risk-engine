#pragma once
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

//Phase 27: JSON (RFC 8259) for the risk service, written from scratch.
//Strict on input, because it parses what strangers send: no comments, no trailing commas, no NaN or Infinity, no
//duplicate keys (two parsers could pick different values), no control characters in strings, valid UTF-16 escapes
//only. Bounded: nesting depth and number of values are limited, so a small request cannot cost much memory or stack.
//Errors carry the byte offset. Numbers are doubles; the writer prints the shortest text that reads back the same
//double, and writes null for NaN and infinities (JSON has no spelling for them).
namespace qre::service::json{
    struct ParseError : std::runtime_error{
        std::size_t offset;
        ParseError(const std::string& msg, std::size_t at) : std::runtime_error(msg + " at byte " + std::to_string(at)), offset(at) {}
    };

    struct Limits{
        int max_depth = 64;
        std::size_t max_values = 4'000'000;
        bool fast_numbers = true;      //std::from_chars where the library has it; false: strtod (Experiment 32)
    };

#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    inline constexpr bool kHaveFromChars = true;
#else
    inline constexpr bool kHaveFromChars = false;
#endif

    class Value;
    using Array = std::vector<Value>;
    using Member = std::pair<std::string, Value>;
    using Object = std::vector<Member>;           //in document order; lookups are linear, objects here are small

    class Value{
    public:
        enum class Type { Null, Bool, Number, String, List, Map };   //List: a JSON array, Map: a JSON object
        Value() = default;
        Value(std::nullptr_t) {}
        Value(bool b) : v_(b) {}
        Value(double d) : v_(d) {}
        Value(int i) : v_(static_cast<double>(i)) {}
        Value(long i) : v_(static_cast<double>(i)) {}
        Value(long long i) : v_(static_cast<double>(i)) {}
        Value(unsigned long i) : v_(static_cast<double>(i)) {}
        Value(unsigned long long i) : v_(static_cast<double>(i)) {}
        Value(const char* s) : v_(std::string(s)) {}
        Value(std::string s) : v_(std::move(s)) {}
        Value(std::string_view s) : v_(std::string(s)) {}
        Value(Array a) : v_(std::make_shared<Array>(std::move(a))) {}
        Value(Object o) : v_(std::make_shared<Object>(std::move(o))) {}

        Type type() const { return static_cast<Type>(v_.index()); }
        bool is_null() const { return type() == Type::Null; }
        bool is_bool() const { return type() == Type::Bool; }
        bool is_number() const { return type() == Type::Number; }
        bool is_string() const { return type() == Type::String; }
        bool is_array() const { return type() == Type::List; }
        bool is_object() const { return type() == Type::Map; }

        bool as_bool() const { return std::get<bool>(v_); }
        double as_number() const { return std::get<double>(v_); }
        const std::string& as_string() const { return std::get<std::string>(v_); }
        const Array& as_array() const { return *std::get<std::shared_ptr<Array>>(v_); }
        const Object& as_object() const { return *std::get<std::shared_ptr<Object>>(v_); }
        Array& as_array() { return *std::get<std::shared_ptr<Array>>(v_); }
        Object& as_object() { return *std::get<std::shared_ptr<Object>>(v_); }

        //object member, or nullptr if absent (or if this is not an object)
        const Value* find(std::string_view key) const {
            if(!is_object()) return nullptr;
            for(const auto& [k, v] : as_object()) if(k == key) return &v;
            return nullptr;
        }
        //builder convenience: obj.set("a", 1).set("b", "x")
        Value& set(std::string key, Value v){
            if(!is_object()) v_ = std::make_shared<Object>();
            auto& o = as_object();
            for(auto& [k, old] : o) if(k == key){ old = std::move(v); return *this; }
            o.emplace_back(std::move(key), std::move(v));
            return *this;
        }
        Value& push(Value v){
            if(!is_array()) v_ = std::make_shared<Array>();
            as_array().push_back(std::move(v));
            return *this;
        }
        static Value object() { return Value(Object{}); }
        static Value array() { return Value(Array{}); }

    private:
        std::variant<std::monostate, bool, double, std::string, std::shared_ptr<Array>, std::shared_ptr<Object>> v_;
    };

    inline const char* type_name(Value::Type t){
        switch(t){
            case Value::Type::Null: return "null";
            case Value::Type::Bool: return "boolean";
            case Value::Type::Number: return "number";
            case Value::Type::String: return "string";
            case Value::Type::List: return "array";
            case Value::Type::Map: return "object";
        }
        return "?";
    }

    // ---------------------------------------------------------------------------------------- parsing
    namespace detail{
        inline void put_utf8(std::string& out, std::uint32_t cp){
            if(cp < 0x80) out += static_cast<char>(cp);
            else if(cp < 0x800){ out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
            else if(cp < 0x10000){
                out += static_cast<char>(0xE0 | (cp >> 12)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F));
            } else {
                out += static_cast<char>(0xF0 | (cp >> 18)); out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
                out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F));
            }
        }

        class Parser{
        public:
            Parser(std::string_view s, const Limits& lim) : s_(s), lim_(lim) {}

            Value document(){
                ws();
                Value v = value(0);
                ws();
                if(i_ != s_.size()) fail("unexpected text after the JSON value");
                return v;
            }

        private:
            std::string_view s_;
            Limits lim_;
            std::size_t i_ = 0;
            std::size_t count_ = 0;

            [[noreturn]] void fail(const std::string& m) const { throw ParseError(m, i_); }
            void ws(){ while(i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) ++i_; }
            char peek() const { return i_ < s_.size() ? s_[i_] : '\0'; }
            void expect(char c, const char* what){ if(peek() != c) fail(std::string("expected ") + what); ++i_; }

            Value value(int depth){
                if(++count_ > lim_.max_values) fail("too many values");
                if(i_ >= s_.size()) fail("unexpected end of input");
                switch(s_[i_]){
                    case '{': return object(depth + 1);
                    case '[': return array(depth + 1);
                    case '"': return Value(string());
                    case 't': literal("true"); return Value(true);
                    case 'f': literal("false"); return Value(false);
                    case 'n': literal("null"); return Value(nullptr);
                    default: return Value(number());
                }
            }

            void literal(std::string_view word){
                if(s_.substr(i_, word.size()) != word) fail("invalid literal");
                i_ += word.size();
            }

            Value object(int depth){
                if(depth > lim_.max_depth) fail("nesting too deep");
                ++i_;
                Object o;
                ws();
                if(peek() == '}'){ ++i_; return Value(std::move(o)); }
                while(true){
                    ws();
                    if(peek() != '"') fail("expected a string key");
                    std::string k = string();
                    for(const auto& m : o) if(m.first == k) fail("duplicate key \"" + k + "\"");
                    ws();
                    expect(':', "':'");
                    ws();
                    Value v = value(depth);
                    o.emplace_back(std::move(k), std::move(v));
                    ws();
                    if(peek() == ','){ ++i_; continue; }
                    expect('}', "',' or '}'");
                    return Value(std::move(o));
                }
            }

            Value array(int depth){
                if(depth > lim_.max_depth) fail("nesting too deep");
                ++i_;
                Array a;
                ws();
                if(peek() == ']'){ ++i_; return Value(std::move(a)); }
                while(true){
                    ws();
                    a.push_back(value(depth));
                    ws();
                    if(peek() == ','){ ++i_; continue; }
                    expect(']', "',' or ']'");
                    return Value(std::move(a));
                }
            }

            std::uint32_t hex4(){
                if(i_ + 4 > s_.size()) fail("truncated \\u escape");
                std::uint32_t v = 0;
                for(int k = 0; k < 4; ++k){
                    const char c = s_[i_++];
                    v <<= 4;
                    if(c >= '0' && c <= '9') v |= static_cast<std::uint32_t>(c - '0');
                    else if(c >= 'a' && c <= 'f') v |= static_cast<std::uint32_t>(c - 'a' + 10);
                    else if(c >= 'A' && c <= 'F') v |= static_cast<std::uint32_t>(c - 'A' + 10);
                    else fail("invalid hex digit in \\u escape");
                }
                return v;
            }

            std::string string(){
                ++i_;                                       //opening quote
                std::string out;
                while(true){
                    if(i_ >= s_.size()) fail("unterminated string");
                    const unsigned char c = static_cast<unsigned char>(s_[i_]);
                    if(c == '"'){ ++i_; return out; }
                    if(c < 0x20) fail("control character in string");
                    if(c != '\\'){
                        //copy a run of plain bytes at once
                        std::size_t j = i_;
                        while(j < s_.size() && s_[j] != '"' && s_[j] != '\\' && static_cast<unsigned char>(s_[j]) >= 0x20) ++j;
                        out.append(s_.data() + i_, j - i_);
                        i_ = j;
                        continue;
                    }
                    ++i_;
                    if(i_ >= s_.size()) fail("unterminated escape");
                    const char e = s_[i_++];
                    switch(e){
                        case '"': out += '"'; break;
                        case '\\': out += '\\'; break;
                        case '/': out += '/'; break;
                        case 'b': out += '\b'; break;
                        case 'f': out += '\f'; break;
                        case 'n': out += '\n'; break;
                        case 'r': out += '\r'; break;
                        case 't': out += '\t'; break;
                        case 'u': {
                            std::uint32_t cp = hex4();
                            if(cp >= 0xD800 && cp <= 0xDBFF){
                                if(i_ + 2 > s_.size() || s_[i_] != '\\' || s_[i_ + 1] != 'u') fail("unpaired surrogate");
                                i_ += 2;
                                const std::uint32_t lo = hex4();
                                if(lo < 0xDC00 || lo > 0xDFFF) fail("unpaired surrogate");
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            } else if(cp >= 0xDC00 && cp <= 0xDFFF) fail("unpaired surrogate");
                            put_utf8(out, cp);
                            break;
                        }
                        default: fail("invalid escape");
                    }
                }
            }

            double number(){
                const std::size_t start = i_;
                if(peek() == '-') ++i_;
                if(peek() == '0') ++i_;
                else if(peek() >= '1' && peek() <= '9') while(peek() >= '0' && peek() <= '9') ++i_;
                else fail("invalid value");
                if(peek() == '.'){
                    ++i_;
                    if(!(peek() >= '0' && peek() <= '9')) fail("digit expected after '.'");
                    while(peek() >= '0' && peek() <= '9') ++i_;
                }
                if(peek() == 'e' || peek() == 'E'){
                    ++i_;
                    if(peek() == '+' || peek() == '-') ++i_;
                    if(!(peek() >= '0' && peek() <= '9')) fail("digit expected in exponent");
                    while(peek() >= '0' && peek() <= '9') ++i_;
                }
                //the grammar was checked above. from_chars reads the text in place and rounds correctly, like strtod;
                //out of range (overflow, or underflow to a denormal or zero) goes to strtod, which decides
                double d = 0.0;
                if constexpr(kHaveFromChars){
                    if(lim_.fast_numbers){
                        const auto res = std::from_chars(s_.data() + start, s_.data() + i_, d);
                        if(res.ec == std::errc() && res.ptr == s_.data() + i_) return d;
                    }
                }
                //strtod needs a terminated copy (short numbers stay on the stack)
                char buf[64];
                const std::size_t n = i_ - start;
                std::string big;
                const char* p;
                if(n < sizeof(buf)){ std::copy(s_.data() + start, s_.data() + i_, buf); buf[n] = '\0'; p = buf; }
                else { big.assign(s_.data() + start, n); p = big.c_str(); }
                d = std::strtod(p, nullptr);
                if(!std::isfinite(d)) { i_ = start; fail("number out of range"); }
                return d;
            }
        };

        inline void escape(std::string& out, std::string_view s){
            out += '"';
            for(const char ch : s){
                const unsigned char c = static_cast<unsigned char>(ch);
                switch(c){
                    case '"': out += "\\\""; break;
                    case '\\': out += "\\\\"; break;
                    case '\n': out += "\\n"; break;
                    case '\r': out += "\\r"; break;
                    case '\t': out += "\\t"; break;
                    default:
                        if(c < 0x20){
                            static const char* hex = "0123456789abcdef";
                            out += "\\u00"; out += hex[c >> 4]; out += hex[c & 15];
                        } else out += ch;
                }
            }
            out += '"';
        }

        inline void number(std::string& out, double d){
            if(!std::isfinite(d)){ out += "null"; return; }
            if(d == 0.0){ out += '0'; return; }                    //also -0.0
            char buf[32];
            const auto r = std::to_chars(buf, buf + sizeof(buf), d);
            out.append(buf, r.ptr);
        }

        inline void dump(std::string& out, const Value& v){
            switch(v.type()){
                case Value::Type::Null: out += "null"; break;
                case Value::Type::Bool: out += v.as_bool() ? "true" : "false"; break;
                case Value::Type::Number: number(out, v.as_number()); break;
                case Value::Type::String: escape(out, v.as_string()); break;
                case Value::Type::List: {
                    out += '[';
                    bool first = true;
                    for(const auto& x : v.as_array()){ if(!first) out += ','; first = false; dump(out, x); }
                    out += ']';
                    break;
                }
                case Value::Type::Map: {
                    out += '{';
                    bool first = true;
                    for(const auto& [k, x] : v.as_object()){ if(!first) out += ','; first = false; escape(out, k); out += ':'; dump(out, x); }
                    out += '}';
                    break;
                }
            }
        }
    }

    inline Value parse(std::string_view text, const Limits& lim = {}){ return detail::Parser(text, lim).document(); }

    inline std::string dump(const Value& v){
        std::string out;
        detail::dump(out, v);
        return out;
    }
    inline void append_number(std::string& out, double d){ detail::number(out, d); }
    inline void append_string(std::string& out, std::string_view s){ detail::escape(out, s); }
}
