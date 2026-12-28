// engine/src/nemochonk/nc_http_server.hpp - Lightweight cross-platform OpenAI-compatible HTTP+SSE server for strata-nemochonk.
// Connects directly to Strata Web UI (app/host openai-chat provider), strata bench, and any OpenAI client with zero third-party deps.
#pragma once

#ifndef NC_HTTP_SERVER_NO_ENGINE
#  include "nc_engine.hpp"
#endif
#include "nc_tekken.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  pragma comment(lib, "ws2_32.lib")
using nc_sock_t = SOCKET;
static constexpr nc_sock_t NC_INVALID_SOCK = INVALID_SOCKET;
static inline void nc_close_sock(nc_sock_t s) { if (s != INVALID_SOCKET) closesocket(s); }
static inline void nc_shutdown_sock(nc_sock_t s) { if (s != INVALID_SOCKET) ::shutdown(s, SD_BOTH); }
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <poll.h>
#  include <signal.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <unistd.h>
using nc_sock_t = int;
static constexpr nc_sock_t NC_INVALID_SOCK = -1;
static inline void nc_close_sock(nc_sock_t s) { if (s >= 0) ::close(s); }
static inline void nc_shutdown_sock(nc_sock_t s) { if (s >= 0) ::shutdown(s, SHUT_RDWR); }
#endif

namespace strata::nemochonk {

struct NcHttpServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string served_model_name;
    std::string default_reasoning_effort = "low";
    float default_temp = 0.0f;
    float default_top_p = 0.95f;
    float default_min_p = 0.005f;
    int default_top_k = 0;
    uint64_t default_seed = 42;
    int default_max_tokens = 2048;
    int http_workers = 8;           // bounded HTTP worker thread count
    int max_pending_sockets = 32;   // bounded socket handoff queue depth before HTTP 503
    int max_inference_queue = 8;    // bounded waiting FIFO queue depth for /v1/chat/completions before HTTP 503
    int socket_timeout_ms = 30000;  // SO_RCVTIMEO / SO_SNDTIMEO in milliseconds
};

struct NcHttpServerMetadata {
    std::string model_id = "nemochonk-nano-95b";
    int num_gpus = 1;
    int peer_device = -1;
    int peer_direct_signal = -1;
    bool mtp_loaded = false;
    int mtp_depth = 0;
    int max_ctx = 8192;
    int vram_experts = 0;
    int total_experts = 0;
};

struct NcHttpChatRequest {
    std::vector<TekkenTokenizer::ChatMessage> msgs;
    std::vector<std::string> image_urls;
    std::string tools_json;
    bool stream = false;
    int max_tokens = 2048;
    float temp = 0.0f;
    float top_p = 0.95f;
    float min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 42;
    std::string reasoning_effort = "low";
    std::vector<std::string> stop_seqs;
    std::string cors_hdrs;
    std::vector<int> prompt_ids;
};

struct NcHttpInferenceJob {
    nc_sock_t cli = NC_INVALID_SOCK;
    NcHttpChatRequest req;
};

using NcHttpTokenizeFn = std::function<std::vector<int>(
    const std::vector<TekkenTokenizer::ChatMessage>&,
    const std::string&,
    const std::string&)>;
using NcHttpInferenceHandler = std::function<void(NcHttpInferenceJob&, uint64_t req_id, int64_t created_ts)>;

using NcSampleFn = std::function<int(const std::vector<float>&, float, float, float, int, std::mt19937_64&)>;

namespace http_detail {

// Minimal RFC 8259 JSON value for OpenAI chat/completions requests
struct JVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    const JVal* get(const std::string& k) const {
        if (type != Obj) return nullptr;
        auto it = obj.find(k);
        return (it != obj.end()) ? &it->second : nullptr;
    }
    std::string as_str(const std::string& def = "") const { return type == Str ? s : def; }
    double as_num(double def = 0.0) const { return type == Num ? n : def; }
    int as_int(int def = 0) const { return type == Num ? (int)std::llround(n) : def; }
    bool as_bool(bool def = false) const { return type == Bool ? b : def; }

    static void append_escaped(std::ostringstream& os, const std::string& s) {
        os << '"';
        for (unsigned char c : s) {
            switch (c) {
                case '"':  os << "\\\""; break;
                case '\\': os << "\\\\"; break;
                case '\b': os << "\\b"; break;
                case '\f': os << "\\f"; break;
                case '\n': os << "\\n"; break;
                case '\r': os << "\\r"; break;
                case '\t': os << "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                        os << buf;
                    } else {
                        os << (char)c;
                    }
            }
        }
        os << '"';
    }

    void dump_to(std::ostringstream& os) const {
        switch (type) {
            case Null: os << "null"; break;
            case Bool: os << (b ? "true" : "false"); break;
            case Num: {
                double iv = 0.0;
                if (std::isfinite(n) && std::modf(n, &iv) == 0.0 && std::fabs(n) < 9e15) {
                    os << (long long)iv;
                } else {
                    os << n;
                }
                break;
            }
            case Str: append_escaped(os, s); break;
            case Arr:
                os << '[';
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i > 0) os << ',';
                    arr[i].dump_to(os);
                }
                os << ']';
                break;
            case Obj:
                os << '{';
                bool first = true;
                for (const auto& kv : obj) {
                    if (!first) os << ',';
                    first = false;
                    append_escaped(os, kv.first);
                    os << ':';
                    kv.second.dump_to(os);
                }
                os << '}';
                break;
        }
    }

    std::string dump() const {
        std::ostringstream os;
        dump_to(os);
        return os.str();
    }
};

struct JParser {
    const std::string& src;
    size_t pos = 0;

    void skip_ws() {
        while (pos < src.size()) {
            unsigned char c = (unsigned char)src[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos;
            else break;
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back((char)cp);
        } else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back((char)(0xF0 | ((cp >> 18) & 0x07)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos + 4 > src.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src[pos++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos >= src.size() || src[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= src.size()) return false;
                char e = src[pos++];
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
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= src.size() &&
                            src[pos] == '\\' && src[pos + 1] == 'u') {
                            pos += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(JVal& out, int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (pos >= src.size()) return false;
        char c = src[pos];
        if (c == '"') {
            out.type = JVal::Str;
            return parse_string(out.s);
        }
        if (c == '{') {
            out.type = JVal::Obj;
            ++pos;
            skip_ws();
            if (pos < src.size() && src[pos] == '}') { ++pos; return true; }
            while (pos < src.size()) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos >= src.size() || src[pos] != ':') return false;
                ++pos;
                JVal v;
                if (!parse_value(v, depth + 1)) return false;
                out.obj[std::move(k)] = std::move(v);
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.type = JVal::Arr;
            ++pos;
            skip_ws();
            if (pos < src.size() && src[pos] == ']') { ++pos; return true; }
            while (pos < src.size()) {
                JVal v;
                if (!parse_value(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (src.compare(pos, 4, "true") == 0) { out.type = JVal::Bool; out.b = true; pos += 4; return true; }
        if (src.compare(pos, 5, "false") == 0) { out.type = JVal::Bool; out.b = false; pos += 5; return true; }
        if (src.compare(pos, 4, "null") == 0) { out.type = JVal::Null; pos += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = src.c_str() + pos;
            char* endp = nullptr;
            double v = std::strtod(start, &endp);
            if (endp == start) return false;
            out.type = JVal::Num;
            out.n = v;
            pos = (size_t)(endp - src.c_str());
            return true;
        }
        return false;
    }
};

static inline std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 16);
    const size_t n = in.size();
    for (size_t i = 0; i < n;) {
        const unsigned char c = static_cast<unsigned char>(in[i]);
        switch (c) {
            case '"':  out += "\\\""; ++i; break;
            case '\\': out += "\\\\"; ++i; break;
            case '\b': out += "\\b";  ++i; break;
            case '\f': out += "\\f";  ++i; break;
            case '\n': out += "\\n";  ++i; break;
            case '\r': out += "\\r";  ++i; break;
            case '\t': out += "\\t";  ++i; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                    ++i;
                } else if (c < 0x80) {
                    out.push_back((char)c);
                    ++i;
                } else if (c >= 0xC2 && c <= 0xDF && i + 1 < n) {
                    const unsigned char c1 = static_cast<unsigned char>(in[i + 1]);
                    if ((c1 & 0xC0u) == 0x80u) {
                        out.push_back((char)c);
                        out.push_back((char)c1);
                        i += 2;
                    } else {
                        out += "\xEF\xBF\xBD";
                        ++i;
                    }
                } else if (c >= 0xE0 && c <= 0xEF && i + 2 < n) {
                    const unsigned char c1 = static_cast<unsigned char>(in[i + 1]);
                    const unsigned char c2 = static_cast<unsigned char>(in[i + 2]);
                    const bool ok = ((c1 & 0xC0u) == 0x80u) && ((c2 & 0xC0u) == 0x80u) &&
                                    !(c == 0xE0 && c1 < 0xA0) && !(c == 0xED && c1 >= 0xA0);
                    if (ok) {
                        out.push_back((char)c);
                        out.push_back((char)c1);
                        out.push_back((char)c2);
                        i += 3;
                    } else {
                        out += "\xEF\xBF\xBD";
                        ++i;
                    }
                } else if (c >= 0xF0 && c <= 0xF4 && i + 3 < n) {
                    const unsigned char c1 = static_cast<unsigned char>(in[i + 1]);
                    const unsigned char c2 = static_cast<unsigned char>(in[i + 2]);
                    const unsigned char c3 = static_cast<unsigned char>(in[i + 3]);
                    const bool ok = ((c1 & 0xC0u) == 0x80u) && ((c2 & 0xC0u) == 0x80u) && ((c3 & 0xC0u) == 0x80u) &&
                                    !(c == 0xF0 && c1 < 0x90) && !(c == 0xF4 && c1 > 0x8F);
                    if (ok) {
                        out.push_back((char)c);
                        out.push_back((char)c1);
                        out.push_back((char)c2);
                        out.push_back((char)c3);
                        i += 4;
                    } else {
                        out += "\xEF\xBF\xBD";
                        ++i;
                    }
                } else {
                    out += "\xEF\xBF\xBD";
                    ++i;
                }
                break;
        }
    }
    return out;
}

// Split any incomplete trailing UTF-8 multibyte sequence into `pending` so every SSE chunk is 100% valid UTF-8.
static inline std::string flush_complete_utf8(std::string& pending) {
    if (pending.empty()) return {};
    size_t n = pending.size();
    size_t cut = n;
    size_t start = (n >= 3) ? (n - 3) : 0;
    for (size_t i = n; i > start; --i) {
        unsigned char b = (unsigned char)pending[i - 1];
        if ((b & 0x80) == 0) break;
        if ((b & 0xC0) == 0xC0) {
            size_t need = 1;
            if ((b & 0xE0) == 0xC0) need = 2;
            else if ((b & 0xF0) == 0xE0) need = 3;
            else if ((b & 0xF8) == 0xF0) need = 4;
            size_t have = n - (i - 1);
            if (have < need) cut = i - 1;
            break;
        }
    }
    std::string ready = pending.substr(0, cut);
    pending.erase(0, cut);
    return ready;
}

static inline bool send_all(nc_sock_t fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
#ifdef _WIN32
        int n = ::send(fd, data + off, (int)std::min<size_t>(len - off, 1u << 20), 0);
#elif defined(MSG_NOSIGNAL)
        ssize_t n = ::send(fd, data + off, len - off, MSG_NOSIGNAL);
#else
        ssize_t n = ::send(fd, data + off, len - off, 0);
#endif
        if (n <= 0) return false;
        off += (size_t)n;
    }
    return true;
}

static inline bool send_str(nc_sock_t fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

static inline bool is_loopback_host(const std::string& host) {
    if (host == "localhost" || host == "::1") return true;
    if (host.empty() || host == "0.0.0.0") return false;
    in_addr ia{};
    if (::inet_pton(AF_INET, host.c_str(), &ia) == 1) {
        return (ntohl(ia.s_addr) >> 24) == 127u;
    }
    return false;
}

static inline bool is_loopback_origin(const std::string& origin) {
    if (origin.empty() || origin.size() > 256) return false;
    for (unsigned char c : origin) {
        if (c < 0x20 || c == 0x7F) return false; // reject CR/LF/control chars
    }
    static const char* const kPrefixes[] = {
        "http://localhost", "https://localhost",
        "http://127.0.0.1", "https://127.0.0.1",
        "http://[::1]",     "https://[::1]",
    };
    for (const char* pref : kPrefixes) {
        const size_t n = std::strlen(pref);
        if (origin.size() >= n && origin.compare(0, n, pref) == 0) {
            if (origin.size() == n) return true;
            const char next = origin[n];
            if (next == ':') {
                // Verify port digits only
                size_t i = n + 1;
                if (i >= origin.size()) return false;
                while (i < origin.size() && origin[i] >= '0' && origin[i] <= '9') ++i;
                return i == origin.size();
            }
        }
    }
    return false;
}

static inline std::string build_cors_headers(bool bind_loopback, const std::string& req_origin) {
    if (bind_loopback) {
        return "Access-Control-Allow-Origin: *\r\n"
               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
               "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";
    }
    if (is_loopback_origin(req_origin)) {
        return "Access-Control-Allow-Origin: " + req_origin + "\r\n"
               "Vary: Origin\r\n"
               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
               "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";
    }
    // Non-loopback bind: never emit wildcard Access-Control-Allow-Origin: *
    return "Vary: Origin\r\n";
}

static inline void send_json_response(nc_sock_t fd, int status_code, const char* status_text,
                                      const std::string& body, const std::string& cors_hdrs = "") {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << cors_hdrs
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;
    std::string body;
};

static inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return s;
}

static inline bool decode_chunked_body(const std::string& raw, std::string& out) {
    out.clear();
    size_t p = 0;
    while (p < raw.size()) {
        size_t crlf = raw.find("\r\n", p);
        if (crlf == std::string::npos) return false;
        std::string hex = raw.substr(p, crlf - p);
        size_t semi = hex.find(';');
        if (semi != std::string::npos) hex.resize(semi);
        size_t sz = (size_t)std::strtoull(hex.c_str(), nullptr, 16);
        p = crlf + 2;
        if (sz == 0) return true;
        if (sz > raw.size() - p || raw.size() - p - sz < 2) return false;
        out.append(raw, p, sz);
        p += sz + 2;
    }
    return false;
}

static inline bool read_http_request(nc_sock_t fd, HttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
#ifdef _WIN32
        int n = ::recv(fd, tmp, (int)sizeof(tmp), 0);
#else
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) return false;
        buf.append(tmp, (size_t)n);
        if (buf.size() > 64 * 1024 * 1024) return false;
        hdr_end = buf.find("\r\n\r\n");
    }

    std::string hdrs = buf.substr(0, hdr_end);
    size_t line_end = hdrs.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdrs : hdrs.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        iss >> req.method >> req.path;
        size_t q = req.path.find('?');
        if (q != std::string::npos) req.path.resize(q);
    }
    size_t pos = (line_end == std::string::npos) ? hdrs.size() : (line_end + 2);
    while (pos < hdrs.size()) {
        size_t nl = hdrs.find("\r\n", pos);
        std::string line = (nl == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nl - pos);
        pos = (nl == std::string::npos) ? hdrs.size() : (nl + 2);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = to_lower_ascii(line.substr(0, colon));
            std::string v = line.substr(colon + 1);
            size_t b = v.find_first_not_of(" \t");
            v = (b == std::string::npos) ? "" : v.substr(b);
            req.headers[k] = v;
        }
    }

    std::string rest = buf.substr(hdr_end + 4);
    bool is_chunked = false;
    auto te_it = req.headers.find("transfer-encoding");
    if (te_it != req.headers.end() && to_lower_ascii(te_it->second).find("chunked") != std::string::npos) {
        is_chunked = true;
    }

    if (is_chunked) {
        while (rest.find("\r\n0\r\n\r\n") == std::string::npos && rest.rfind("0\r\n\r\n", 0) != 0) {
#ifdef _WIN32
            int n = ::recv(fd, tmp, (int)sizeof(tmp), 0);
#else
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
#endif
            if (n <= 0) break;
            rest.append(tmp, (size_t)n);
            if (rest.size() > 64 * 1024 * 1024) return false;
        }
        return decode_chunked_body(rest, req.body);
    }

    size_t content_len = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        const char* cs = cl_it->second.c_str();
        while (*cs == ' ' || *cs == '\t') ++cs;
        if (*cs == '-') return false;
        content_len = (size_t)std::strtoull(cs, nullptr, 10);
        if (content_len > 64 * 1024 * 1024) return false;
    }
    while (rest.size() < content_len) {
#ifdef _WIN32
        int n = ::recv(fd, tmp, (int)sizeof(tmp), 0);
#else
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) return false;
        rest.append(tmp, (size_t)n);
        if (rest.size() > 64 * 1024 * 1024) return false;
    }
    if (rest.size() > content_len && content_len > 0) rest.resize(content_len);
    req.body = std::move(rest);
    return true;
}

static inline std::string extract_message_text(const JVal& content_val, std::vector<std::string>* out_image_urls = nullptr) {
    if (content_val.type == JVal::Str) return content_val.s;
    if (content_val.type == JVal::Arr) {
        std::string out;
        for (const auto& part : content_val.arr) {
            if (part.type != JVal::Obj) continue;
            const auto* t = part.get("type");
            const std::string tp = t ? t->as_str() : "";
            if (tp.empty() || tp == "text" || tp == "input_text") {
                const auto* txt = part.get("text");
                if (txt && txt->type == JVal::Str) {
                    if (!out.empty()) out.push_back('\n');
                    out += txt->s;
                }
            } else if ((tp == "image_url" || tp == "input_image") && out_image_urls) {
                const auto* iu = part.get("image_url");
                if (iu && iu->type == JVal::Obj) {
                    if (const auto* u = iu->get("url"); u && u->type == JVal::Str && !u->s.empty()) {
                        out_image_urls->push_back(u->s);
                    }
                } else if (iu && iu->type == JVal::Str && !iu->s.empty()) {
                    out_image_urls->push_back(iu->s);
                }
            }
        }
        return out;
    }
    return {};
}

static inline void set_sock_timeouts(nc_sock_t fd, int rcv_ms, int snd_ms) {
#ifdef _WIN32
    DWORD r_to = (DWORD)std::max(1, rcv_ms);
    DWORD s_to = (DWORD)std::max(1, snd_ms);
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&r_to), sizeof(r_to));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&s_to), sizeof(s_to));
#else
    timeval r_to{std::max(1, rcv_ms) / 1000, (std::max(1, rcv_ms) % 1000) * 1000};
    timeval s_to{std::max(1, snd_ms) / 1000, (std::max(1, snd_ms) % 1000) * 1000};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &r_to, sizeof(r_to));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &s_to, sizeof(s_to));
#endif
}

static inline bool wait_sock_readable(nc_sock_t fd, int timeout_ms) {
#ifdef _WIN32
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(fd, &rfds);
    timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
    return ::select(0, &rfds, nullptr, nullptr, &tv) > 0;
#else
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    return ::poll(&pfd, 1, timeout_ms) > 0;
#endif
}

} // namespace http_detail

// Decoupled cross-platform HTTP server:
//  - 1 dedicated accept thread (listen backlog = SOMAXCONN)
//  - N bounded HTTP worker threads (socket reads, HTTP/CORS/JSON parsing, control routes, validation)
//  - 1 single-slot inference execution loop (FIFO bounded queue; runs on caller thread or dedicated thread)
class NcHttpServer {
public:
    NcHttpServer(NcHttpServerConfig scfg,
                 NcHttpServerMetadata meta,
                 NcHttpInferenceHandler inference_handler,
                 NcHttpTokenizeFn tokenize_fn = nullptr)
        : scfg_(std::move(scfg)),
          meta_(std::move(meta)),
          inference_handler_(std::move(inference_handler)),
          tokenize_fn_(std::move(tokenize_fn)),
          bind_loopback_(http_detail::is_loopback_host(scfg_.host)),
          http_workers_(std::max(1, scfg_.http_workers)),
          max_pending_sockets_(std::max(1, scfg_.max_pending_sockets)),
          max_inference_queue_(std::max(1, scfg_.max_inference_queue)),
          socket_timeout_ms_(std::max(100, scfg_.socket_timeout_ms)) {}

    ~NcHttpServer() {
        stop();
    }

    NcHttpServer(const NcHttpServer&) = delete;
    NcHttpServer& operator=(const NcHttpServer&) = delete;

    bool start_listener(bool log_banner = true) {
        using namespace http_detail;
#ifdef _WIN32
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            std::fprintf(stderr, "ERROR: WSAStartup failed\n");
            return false;
        }
        wsa_started_ = true;
#else
        ::signal(SIGPIPE, SIG_IGN);
#endif
        srv_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (srv_ == NC_INVALID_SOCK) {
            std::fprintf(stderr, "ERROR: failed to create TCP socket\n");
            cleanup_wsa();
            return false;
        }
        int yes = 1;
        ::setsockopt(srv_, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)scfg_.port);
        if (scfg_.host == "0.0.0.0" || scfg_.host.empty()) {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else if (::inet_pton(AF_INET, scfg_.host.c_str(), &addr.sin_addr) != 1) {
            std::fprintf(stderr, "ERROR: invalid --host IPv4 address: %s\n", scfg_.host.c_str());
            nc_close_sock(srv_);
            srv_ = NC_INVALID_SOCK;
            cleanup_wsa();
            return false;
        }
        if (::bind(srv_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            std::fprintf(stderr, "ERROR: bind(%s:%d) failed\n", scfg_.host.c_str(), scfg_.port);
            nc_close_sock(srv_);
            srv_ = NC_INVALID_SOCK;
            cleanup_wsa();
            return false;
        }
        if (::listen(srv_, SOMAXCONN) != 0) {
            std::fprintf(stderr, "ERROR: listen(%s:%d) failed\n", scfg_.host.c_str(), scfg_.port);
            nc_close_sock(srv_);
            srv_ = NC_INVALID_SOCK;
            cleanup_wsa();
            return false;
        }

        sockaddr_in bound{};
#ifdef _WIN32
        int bound_len = sizeof(bound);
#else
        socklen_t bound_len = sizeof(bound);
#endif
        if (::getsockname(srv_, reinterpret_cast<sockaddr*>(&bound), &bound_len) == 0) {
            bound_port_ = (int)ntohs(bound.sin_port);
        } else {
            bound_port_ = scfg_.port;
        }

        if (log_banner) {
            std::fprintf(stderr,
                "[nc-http] OpenAI-compatible HTTP+SSE server listening on http://%s:%d/v1\n"
                "[nc-http] model=%s gpus=%d peer=%d mtp=%d (depth=%d) max_ctx=%d vram_experts=%d/%d workers=%d queue=%d\n"
                "[nc-http] Strata Web UI: add OpenAI-compatible connection with base URL http://%s:%d/v1\n",
                scfg_.host.c_str(), bound_port_, meta_.model_id.c_str(), meta_.num_gpus, meta_.peer_device,
                (int)meta_.mtp_loaded, meta_.mtp_depth, meta_.max_ctx, meta_.vram_experts, meta_.total_experts,
                http_workers_, max_inference_queue_,
                scfg_.host.c_str(), bound_port_);
            if (!bind_loopback_) {
                std::fprintf(stderr,
                    "[nc-http] WARNING: binding to non-loopback host '%s' without authentication! "
                    "Wildcard CORS disabled (loopback Origin only); protect this port with a firewall or reverse proxy.\n",
                    scfg_.host.c_str());
            }
            std::fflush(stderr);
        }

        stopping_.store(false, std::memory_order_release);
        worker_threads_.reserve((size_t)http_workers_);
        for (int i = 0; i < http_workers_; ++i) {
            worker_threads_.emplace_back([this]() { worker_loop(); });
        }
        accept_thread_ = std::thread([this]() { accept_loop(); });
        started_ = true;
        return true;
    }

    // Start listener, accept loop, worker pool, AND a dedicated inference thread (used in tests).
    bool start_async(bool log_banner = false) {
        if (!start_listener(log_banner)) return false;
        inference_thread_ = std::thread([this]() { run_inference_loop(); });
        return true;
    }

    // Run single-slot inference loop on the caller thread (preserves CUDA/HIP context affinity with eng.load).
    void run_inference_loop() {
        for (;;) {
            NcHttpInferenceJob job;
            {
                std::unique_lock<std::mutex> lk(inf_mu_);
                inf_cv_.wait(lk, [this]() {
                    return !inf_queue_.empty() || stopping_.load(std::memory_order_acquire);
                });
                if (stopping_.load(std::memory_order_acquire)) break;
                if (inf_queue_.empty()) continue;
                job = std::move(inf_queue_.front());
                inf_queue_.pop_front();
                inf_busy_.store(true, std::memory_order_release);
            }

            {
                std::lock_guard<std::mutex> alk(active_mu_);
                active_inf_sock_ = job.cli;
            }

            const uint64_t req_id = requests_served_.fetch_add(1, std::memory_order_relaxed) + 1;
            const int64_t created_ts = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();

            if (inference_handler_) {
                inference_handler_(job, req_id, created_ts);
            }

            {
                std::lock_guard<std::mutex> alk(active_mu_);
                active_inf_sock_ = NC_INVALID_SOCK;
            }
            if (job.cli != NC_INVALID_SOCK) {
                nc_close_sock(job.cli);
                job.cli = NC_INVALID_SOCK;
            }
            inf_busy_.store(false, std::memory_order_release);
        }

        // Drain any remaining queued jobs on shutdown with HTTP 503 + CORS headers
        std::deque<NcHttpInferenceJob> leftover;
        {
            std::lock_guard<std::mutex> lk(inf_mu_);
            leftover.swap(inf_queue_);
        }
        for (auto& job : leftover) {
            if (job.cli != NC_INVALID_SOCK) {
                http_detail::set_sock_timeouts(job.cli, 250, 250);
                http_detail::send_json_response(
                    job.cli, 503, "Service Unavailable",
                    "{\"error\":{\"message\":\"Server shutting down\",\"type\":\"server_busy\"}}",
                    job.req.cors_hdrs);
                nc_close_sock(job.cli);
            }
        }
    }

    void stop() {
        const bool was_started = started_;
        stopping_.store(true, std::memory_order_release);

        if (srv_ != NC_INVALID_SOCK) {
            nc_shutdown_sock(srv_);
        }
        sock_cv_.notify_all();
        inf_cv_.notify_all();

        // Unblock any active worker sockets (e.g. stalled slow clients) without closing their fds
        {
            std::lock_guard<std::mutex> alk(active_mu_);
            for (nc_sock_t s : active_worker_socks_) {
                nc_shutdown_sock(s);
            }
            if (active_inf_sock_ != NC_INVALID_SOCK) {
                nc_shutdown_sock(active_inf_sock_);
            }
        }

        if (accept_thread_.joinable()) accept_thread_.join();
        if (srv_ != NC_INVALID_SOCK) {
            nc_close_sock(srv_);
            srv_ = NC_INVALID_SOCK;
        }

        for (auto& t : worker_threads_) {
            if (t.joinable()) t.join();
        }
        worker_threads_.clear();

        if (inference_thread_.joinable()) inference_thread_.join();

        // Drain any pending sockets left in the handoff queue
        {
            std::lock_guard<std::mutex> lk(sock_mu_);
            while (!pending_sockets_.empty()) {
                nc_sock_t s = pending_sockets_.front();
                pending_sockets_.pop_front();
                nc_close_sock(s);
            }
        }
        // Drain any queued inference jobs if run_inference_loop was never called
        {
            std::lock_guard<std::mutex> lk(inf_mu_);
            while (!inf_queue_.empty()) {
                nc_sock_t s = inf_queue_.front().cli;
                inf_queue_.pop_front();
                nc_close_sock(s);
            }
        }

        started_ = false;
        if (was_started) cleanup_wsa();
    }

    int bound_port() const { return bound_port_; }
    uint64_t requests_served() const { return requests_served_.load(std::memory_order_relaxed); }
    bool inference_busy() const { return inf_busy_.load(std::memory_order_acquire); }
    size_t inference_queue_depth() const {
        std::lock_guard<std::mutex> lk(inf_mu_);
        return inf_queue_.size();
    }

private:
    void cleanup_wsa() {
#ifdef _WIN32
        if (wsa_started_) {
            WSACleanup();
            wsa_started_ = false;
        }
#endif
    }

    void accept_loop() {
        using namespace http_detail;
        const std::string fallback_cors = build_cors_headers(bind_loopback_, "");
        while (!stopping_.load(std::memory_order_acquire)) {
            if (!wait_sock_readable(srv_, 50)) continue;
            if (stopping_.load(std::memory_order_acquire)) break;

            sockaddr_in cli_addr{};
#ifdef _WIN32
            int cli_len = sizeof(cli_addr);
#else
            socklen_t cli_len = sizeof(cli_addr);
#endif
            nc_sock_t cli = ::accept(srv_, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
            if (cli == NC_INVALID_SOCK) {
                if (stopping_.load(std::memory_order_acquire)) break;
                continue;
            }
            int nodelay = 1;
            ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));

            bool accepted = false;
            {
                std::lock_guard<std::mutex> lk(sock_mu_);
                if (!stopping_.load(std::memory_order_acquire) &&
                    (int)pending_sockets_.size() < max_pending_sockets_) {
                    set_sock_timeouts(cli, socket_timeout_ms_, socket_timeout_ms_);
                    pending_sockets_.push_back(cli);
                    accepted = true;
                }
            }
            if (accepted) {
                sock_cv_.notify_one();
            } else {
                set_sock_timeouts(cli, 250, 250);
                send_json_response(
                    cli, 503, "Service Unavailable",
                    "{\"error\":{\"message\":\"Server busy: HTTP worker pool saturated\",\"type\":\"server_busy\"}}",
                    fallback_cors);
                nc_close_sock(cli);
            }
        }
    }

    void worker_loop() {
        for (;;) {
            nc_sock_t cli = NC_INVALID_SOCK;
            {
                std::unique_lock<std::mutex> lk(sock_mu_);
                sock_cv_.wait(lk, [this]() {
                    return !pending_sockets_.empty() || stopping_.load(std::memory_order_acquire);
                });
                if (pending_sockets_.empty()) {
                    if (stopping_.load(std::memory_order_acquire)) break;
                    continue;
                }
                cli = pending_sockets_.front();
                pending_sockets_.pop_front();
            }
            handle_client(cli);
        }
    }

    void handle_client(nc_sock_t cli) {
        using namespace http_detail;
        {
            std::lock_guard<std::mutex> alk(active_mu_);
            active_worker_socks_.insert(cli);
        }
        bool transferred = false;
        auto cleanup = [&]() {
            {
                std::lock_guard<std::mutex> alk(active_mu_);
                active_worker_socks_.erase(cli);
            }
            if (!transferred && cli != NC_INVALID_SOCK) {
                nc_close_sock(cli);
            }
        };

        HttpRequest req;
        if (!read_http_request(cli, req)) {
            cleanup();
            return;
        }

        std::string req_origin;
        if (auto oit = req.headers.find("origin"); oit != req.headers.end()) req_origin = oit->second;
        const std::string cors_hdrs = build_cors_headers(bind_loopback_, req_origin);

        if (req.method == "OPTIONS") {
            std::string resp =
                "HTTP/1.1 204 No Content\r\n" +
                cors_hdrs +
                "Content-Length: 0\r\nConnection: close\r\n\r\n";
            send_str(cli, resp);
            cleanup();
            return;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"arch\":\"nemochonk\",\"model\":\"" << json_escape(meta_.model_id)
                << "\",\"gpus\":" << meta_.num_gpus
                << ",\"peer_device\":" << meta_.peer_device
                << ",\"peer_direct\":" << meta_.peer_direct_signal
                << ",\"mtp\":" << (meta_.mtp_loaded ? "true" : "false")
                << ",\"mtp_depth\":" << meta_.mtp_depth
                << ",\"max_ctx\":" << meta_.max_ctx
                << ",\"vram_experts\":" << meta_.vram_experts
                << ",\"total_experts\":" << meta_.total_experts
                << ",\"requests_served\":" << requests_served_.load(std::memory_order_relaxed) << "}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            cleanup();
            return;
        }

        if (req.method == "GET" && req.path == "/props") {
            std::ostringstream oss;
            oss << "{\"default_generation_settings\":{\"n_ctx\":" << meta_.max_ctx
                << "},\"total_slots\":1,\"arch\":\"nemochonk\",\"model_path\":\""
                << json_escape(meta_.model_id) << "\"}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            cleanup();
            return;
        }

        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(meta_.model_id)
                << "\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"strata-nemochonk\"}]}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            cleanup();
            return;
        }

        if (req.method != "POST" || (req.path != "/v1/chat/completions" && req.path != "/chat/completions")) {
            send_json_response(cli, 404, "Not Found", "{\"error\":{\"message\":\"Not found\",\"type\":\"not_found\"}}", cors_hdrs);
            cleanup();
            return;
        }

        JVal jreq;
        JParser parser{req.body, 0};
        if (!parser.parse_value(jreq) || jreq.type != JVal::Obj) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            cleanup();
            return;
        }

        const JVal* jmsgs = jreq.get("messages");
        if (!jmsgs || jmsgs->type != JVal::Arr || jmsgs->arr.empty()) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            cleanup();
            return;
        }
        if (const JVal* jrf = jreq.get("response_format"); jrf && jrf->type != JVal::Null) {
            const bool is_text = (jrf->type == JVal::Obj && jrf->get("type") && jrf->get("type")->as_str() == "text");
            if (!is_text) {
                send_json_response(cli, 400, "Bad Request",
                    "{\"error\":{\"message\":\"response_format is not supported by standalone --port; use serve.server for structured outputs\",\"type\":\"invalid_request_error\"}}",
                    cors_hdrs);
                cleanup();
                return;
            }
        }

        NcHttpChatRequest creq;
        creq.cors_hdrs = cors_hdrs;
        creq.msgs.reserve(jmsgs->arr.size());
        for (const auto& jm : jmsgs->arr) {
            if (jm.type != JVal::Obj) continue;
            TekkenTokenizer::ChatMessage m;
            if (const auto* r = jm.get("role")) m.role = r->as_str("user");
            if (const auto* c = jm.get("content")) m.content = extract_message_text(*c, &creq.image_urls);
            if (const auto* rc = jm.get("reasoning_content")) m.reasoning_content = rc->as_str();
            if (const auto* tcs = jm.get("tool_calls"); tcs && tcs->type == JVal::Arr) {
                for (const auto& jtc : tcs->arr) {
                    if (jtc.type != JVal::Obj) continue;
                    const JVal* jfn = jtc.get("function");
                    const JVal* src = (jfn && jfn->type == JVal::Obj) ? jfn : &jtc;
                    TekkenTokenizer::ToolCall tc;
                    if (const auto* nm = src->get("name")) tc.name = nm->as_str();
                    if (const auto* ar = src->get("arguments")) {
                        tc.arguments = (ar->type == JVal::Str) ? ar->s : ar->dump();
                    }
                    if (tc.arguments.empty()) tc.arguments = "{}";
                    if (!tc.name.empty()) m.tool_calls.push_back(std::move(tc));
                }
            }
            creq.msgs.push_back(std::move(m));
        }

        const JVal* jtc_choice = jreq.get("tool_choice");
        const bool tools_disabled = (jtc_choice && jtc_choice->type == JVal::Str && jtc_choice->s == "none");
        if (!tools_disabled) {
            if (const auto* jtools = jreq.get("tools"); jtools && jtools->type == JVal::Arr && !jtools->arr.empty()) {
                creq.tools_json = jtools->dump();
            }
        }

        creq.stream = jreq.get("stream") ? jreq.get("stream")->as_bool(false) : false;
        creq.max_tokens = scfg_.default_max_tokens;
        if (const auto* mt = jreq.get("max_completion_tokens")) creq.max_tokens = mt->as_int(creq.max_tokens);
        else if (const auto* mt2 = jreq.get("max_tokens")) creq.max_tokens = mt2->as_int(creq.max_tokens);
        if (creq.max_tokens < 1) creq.max_tokens = 1;

        creq.temp = jreq.get("temperature") ? (float)jreq.get("temperature")->as_num(scfg_.default_temp) : scfg_.default_temp;
        creq.top_p = jreq.get("top_p") ? (float)jreq.get("top_p")->as_num(scfg_.default_top_p) : scfg_.default_top_p;
        creq.min_p = jreq.get("min_p") ? (float)jreq.get("min_p")->as_num(scfg_.default_min_p) : scfg_.default_min_p;
        creq.top_k = jreq.get("top_k") ? jreq.get("top_k")->as_int(scfg_.default_top_k) : scfg_.default_top_k;
        creq.seed = jreq.get("seed") ? (uint64_t)std::llround(jreq.get("seed")->as_num((double)scfg_.default_seed)) : scfg_.default_seed;

        creq.reasoning_effort = scfg_.default_reasoning_effort;
        if (const auto* re = jreq.get("reasoning_effort")) creq.reasoning_effort = re->as_str(creq.reasoning_effort);
        if (const auto* ctk = jreq.get("chat_template_kwargs")) {
            if (const auto* et = ctk->get("enable_thinking")) {
                if (et->type == JVal::Bool && !et->b) creq.reasoning_effort = "none";
            }
            if (const auto* re2 = ctk->get("reasoning_effort")) creq.reasoning_effort = re2->as_str(creq.reasoning_effort);
        }

        if (const auto* js = jreq.get("stop")) {
            if (js->type == JVal::Str && !js->s.empty()) creq.stop_seqs.push_back(js->s);
            else if (js->type == JVal::Arr) {
                for (const auto& it : js->arr) {
                    if (it.type == JVal::Str && !it.s.empty()) creq.stop_seqs.push_back(it.s);
                }
            }
        }

        if (tokenize_fn_) {
            creq.prompt_ids = tokenize_fn_(creq.msgs, creq.reasoning_effort, creq.tools_json);
            if ((int)creq.prompt_ids.size() >= meta_.max_ctx) {
                send_json_response(cli, 400, "Bad Request",
                    "{\"error\":{\"message\":\"Prompt exceeds configured max_ctx\",\"type\":\"invalid_request_error\"}}",
                    cors_hdrs);
                cleanup();
                return;
            }
            int room = meta_.max_ctx - (int)creq.prompt_ids.size();
            if (creq.max_tokens > room) creq.max_tokens = room;
        }

        // Enqueue validated chat completion job onto the bounded FIFO inference queue.
        // Unregister from active_worker_socks_ before transferring ownership so stop() never touches a closed fd.
        {
            std::lock_guard<std::mutex> alk(active_mu_);
            active_worker_socks_.erase(cli);
        }
        bool enqueued = false;
        {
            std::lock_guard<std::mutex> lk(inf_mu_);
            if (!stopping_.load(std::memory_order_acquire) &&
                (int)inf_queue_.size() < max_inference_queue_) {
                NcHttpInferenceJob job;
                job.cli = cli;
                job.req = std::move(creq);
                inf_queue_.push_back(std::move(job));
                enqueued = true;
            }
        }
        if (enqueued) {
            transferred = true;
            inf_cv_.notify_one();
            return;
        }

        send_json_response(
            cli, 503, "Service Unavailable",
            "{\"error\":{\"message\":\"Server busy: inference queue is full\",\"type\":\"server_busy\"}}",
            cors_hdrs);
        nc_close_sock(cli);
    }

    NcHttpServerConfig scfg_;
    NcHttpServerMetadata meta_;
    NcHttpInferenceHandler inference_handler_;
    NcHttpTokenizeFn tokenize_fn_;
    bool bind_loopback_ = true;
    int http_workers_ = 8;
    int max_pending_sockets_ = 32;
    int max_inference_queue_ = 8;
    int socket_timeout_ms_ = 30000;

    nc_sock_t srv_ = NC_INVALID_SOCK;
    int bound_port_ = 0;
    bool started_ = false;
#ifdef _WIN32
    bool wsa_started_ = false;
#endif
    std::atomic<bool> stopping_{false};
    std::atomic<uint64_t> requests_served_{0};
    std::atomic<bool> inf_busy_{false};

    std::mutex sock_mu_;
    std::condition_variable sock_cv_;
    std::deque<nc_sock_t> pending_sockets_;

    mutable std::mutex inf_mu_;
    std::condition_variable inf_cv_;
    std::deque<NcHttpInferenceJob> inf_queue_;

    std::mutex active_mu_;
    std::set<nc_sock_t> active_worker_socks_;
    nc_sock_t active_inf_sock_ = NC_INVALID_SOCK;

    std::thread accept_thread_;
    std::vector<std::thread> worker_threads_;
    std::thread inference_thread_;
};

#ifndef NC_HTTP_SERVER_NO_ENGINE

inline int run_openai_http_server(NcEngine& eng,
                                  const TekkenTokenizer& tok,
                                  const NcEngineOpts& opts,
                                  const NcHttpServerConfig& scfg,
                                  const NcSampleFn& sample_fn) {
    using namespace http_detail;
    (void)sample_fn;

    const auto& pl = eng.placement();
    std::string model_id = scfg.served_model_name;
    if (model_id.empty()) {
        std::string p = opts.model_dir;
        while (!p.empty() && (p.back() == '/' || p.back() == '\\')) p.pop_back();
        size_t sl = p.find_last_of("/\\");
        model_id = (sl == std::string::npos) ? p : p.substr(sl + 1);
        if (model_id.empty()) model_id = "nemochonk-nano-95b";
    }

    NcHttpServerMetadata meta;
    meta.model_id = model_id;
    meta.num_gpus = pl.num_gpus;
    meta.peer_device = opts.peer_device;
    meta.peer_direct_signal = opts.peer_direct_signal;
    meta.mtp_loaded = pl.mtp_loaded;
    meta.mtp_depth = opts.mtp_depth;
    meta.max_ctx = opts.max_ctx;
    meta.vram_experts = pl.total_vram_experts;
    meta.total_experts = pl.total_moe_experts;

    auto tokenize_fn = [&tok](const std::vector<TekkenTokenizer::ChatMessage>& msgs,
                              const std::string& reasoning_effort,
                              const std::string& tools_json) {
        return tok.encode_chat_v15_messages(msgs, reasoning_effort, tools_json);
    };

    auto inference_handler = [&](NcHttpInferenceJob& job, uint64_t req_counter, int64_t created_ts) {
        nc_sock_t cli = job.cli;
        const auto& creq = job.req;
        const auto& prompt_ids = creq.prompt_ids;
        const auto& image_urls = creq.image_urls;
        const auto& stop_seqs = creq.stop_seqs;
        const auto& cors_hdrs = creq.cors_hdrs;
        const bool stream = creq.stream;
        const int max_tokens = creq.max_tokens;
        const float temp = creq.temp;
        const float top_p = creq.top_p;
        const float min_p = creq.min_p;
        const int top_k = creq.top_k;
        const uint64_t seed = creq.seed;

        std::string comp_id = "chatcmpl-nc-" + std::to_string(created_ts) + "-" + std::to_string(req_counter);

        std::string err;
        const int cache_n = eng.reuse_prefix(prompt_ids.data(), (int)prompt_ids.size(), err);
        if (cache_n < 0) {
            send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
            return;
        }
        const int delta_n = (int)prompt_ids.size() - cache_n;
        eng.reset_stats();
        std::mt19937_64 rng(seed);
        std::vector<float> logits;
        int next_id = 0;
        auto t_pp0 = std::chrono::steady_clock::now();

        // Save a prefix checkpoint at the deepest turn boundary ([/INST] or EOS) before the tail so
        // follow-up turns and branched retries reuse the KV+GDP prefix even when Mistral v15 appends
        // [THINK][/THINK] (reasoning_effort=none) or omits historical [THINK]...[/THINK] blocks.
        const int split_pos = nc_prefix_split_pos(
            prompt_ids.data(), (int)prompt_ids.size(), cache_n,
            TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_INST_END);
        if (split_pos > cache_n && split_pos < (int)prompt_ids.size()) {
            if (!eng.forward_tokens(prompt_ids.data() + cache_n, split_pos - cache_n, false, nullptr, nullptr, err)) {
                send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
                return;
            }
            eng.save_prefix_checkpoint();
            if (!eng.forward_and_sample(prompt_ids.data() + split_pos, (int)prompt_ids.size() - split_pos,
                                        temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
                return;
            }
        } else {
            if (!image_urls.empty() && eng.has_mmproj() && cache_n == 0) {
                int inst_split = 1;
                for (int i = (int)prompt_ids.size() - 1; i >= 0; --i) {
                    if (prompt_ids[(size_t)i] == TekkenTokenizer::ID_INST) { inst_split = i + 1; break; }
                }
                bool img_ok = eng.forward_tokens(prompt_ids.data(), inst_split, false, nullptr, nullptr, err);
                for (const auto& u : image_urls) {
                    if (!img_ok) break;
                    std::vector<uint16_t> img_bf16;
                    int img_toks = 0;
                    img_ok = eng.encode_image_url(u, img_bf16, img_toks, err) &&
                             eng.forward_embeddings_bf16(img_bf16.data(), img_toks, false, nullptr, nullptr, err);
                    if (img_ok) {
                        const int img_end_id = 13; // [IMG_END]
                        img_ok = eng.forward_tokens(&img_end_id, 1, false, nullptr, nullptr, err);
                    }
                }
                if (img_ok) {
                    img_ok = eng.forward_and_sample(prompt_ids.data() + inst_split, (int)prompt_ids.size() - inst_split,
                                                    temp, top_p, min_p, top_k, rng(), &next_id, err);
                }
                if (!img_ok) {
                    send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
                    return;
                }
            } else if (!eng.forward_and_sample(prompt_ids.data() + cache_n, delta_n,
                                               temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
                return;
            }
        }
        auto t_pp1 = std::chrono::steady_clock::now();
        double pp_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();
        if ((int)prompt_ids.size() >= 16) eng.save_prefix_checkpoint();

        bool client_alive = true;
        if (stream) {
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "X-Accel-Buffering: no\r\n" +
                cors_hdrs +
                "Connection: close\r\n\r\n";
            client_alive = send_str(cli, sse_hdr);
            if (client_alive) {
                std::ostringstream c0;
                c0 << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                   << created_ts << ",\"model\":\"" << json_escape(model_id)
                   << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                client_alive = send_str(cli, c0.str());
            }
        }

        eng.reset_stats();
        auto t_tg0 = std::chrono::steady_clock::now();
        bool in_think = false;
        bool in_tool_call = false;
        bool in_tool_args = false;
        std::string cur_call_name;
        std::string cur_call_args;
        struct OutToolCall {
            std::string id;
            std::string name;
            std::string arguments;
        };
        std::vector<OutToolCall> tool_calls_acc;
        std::string utf8_pending;
        std::string stop_pending;
        std::string reasoning_acc, content_acc;
        int gen_cnt = 0;
        const char* finish_reason = "length";
        bool hit_stop_seq = false;

        auto flush_current_tool_call = [&]() -> bool {
            if (!in_tool_call) return true;
            in_tool_call = false;
            in_tool_args = false;
            if (cur_call_name.empty()) {
                cur_call_args.clear();
                return true;
            }
            OutToolCall tc;
            const size_t idx = tool_calls_acc.size();
            tc.id = "call_nc_" + std::to_string(req_counter) + "_" + std::to_string(idx);
            tc.name = std::move(cur_call_name);
            tc.arguments = cur_call_args.empty() ? "{}" : std::move(cur_call_args);
            cur_call_name.clear();
            cur_call_args.clear();
            tool_calls_acc.push_back(tc);
            if (!stream) return true;
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << idx
               << ",\"id\":\"" << tc.id << "\",\"type\":\"function\",\"function\":{\"name\":\""
               << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.arguments)
               << "\"}}]},\"finish_reason\":null}]}\n\n";
            return send_str(cli, ev.str());
        };

        auto emit_piece = [&](const std::string& piece, bool is_reasoning) -> bool {
            if (piece.empty()) return true;
            if (is_reasoning) reasoning_acc += piece;
            else content_acc += piece;
            if (!stream) return true;
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\""
               << (is_reasoning ? "reasoning_content" : "content") << "\":\""
               << json_escape(piece) << "\"},\"finish_reason\":null}]}\n\n";
            return send_str(cli, ev.str());
        };

        // Process visible content through stop_pending holdback so stop sequences NEVER leak to SSE.
        // Returns true if generation should continue, false if a stop sequence matched or socket closed.
        auto feed_visible_piece = [&](const std::string& piece) -> bool {
            if (piece.empty()) return true;
            if (stop_seqs.empty()) {
                if (!emit_piece(piece, false)) { client_alive = false; return false; }
                return true;
            }
            stop_pending += piece;
            size_t earliest = std::string::npos;
            for (const auto& s : stop_seqs) {
                if (s.empty()) continue;
                size_t p = stop_pending.find(s);
                if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                    earliest = p;
                }
            }
            if (earliest != std::string::npos) {
                if (earliest > 0) {
                    if (!emit_piece(stop_pending.substr(0, earliest), false)) client_alive = false;
                }
                stop_pending.clear();
                finish_reason = "stop";
                hit_stop_seq = true;
                return false;
            }
            size_t hold = 0;
            for (const auto& s : stop_seqs) {
                if (s.size() <= 1) continue;
                const size_t max_k = std::min(stop_pending.size(), s.size() - 1);
                for (size_t k = max_k; k > hold; --k) {
                    if (stop_pending.compare(stop_pending.size() - k, k, s, 0, k) == 0) {
                        hold = k;
                        break;
                    }
                }
            }
            size_t emit_len = stop_pending.size() - hold;
            // Never split a multi-byte UTF-8 sequence when holding back a suffix
            while (emit_len > 0 && (((unsigned char)stop_pending[emit_len] & 0xC0u) == 0x80u)) {
                --emit_len;
            }
            if (emit_len > 0) {
                std::string safe_out = stop_pending.substr(0, emit_len);
                stop_pending.erase(0, emit_len);
                if (!emit_piece(safe_out, false)) { client_alive = false; return false; }
            }
            return true;
        };

        auto flush_stop_pending = [&]() -> bool {
            if (stop_pending.empty()) return true;
            std::string rem = std::move(stop_pending);
            stop_pending.clear();
            if (!emit_piece(rem, false)) { client_alive = false; return false; }
            return true;
        };

        auto consume_token = [&](int tid) -> bool {
            if (tid == TekkenTokenizer::ID_EOS) {
                finish_reason = "stop";
                return false;
            }
            ++gen_cnt;
            if (tid == TekkenTokenizer::ID_THINK) {
                if (!utf8_pending.empty()) {
                    bool ok_p = in_think ? emit_piece(utf8_pending, true) : feed_visible_piece(utf8_pending);
                    utf8_pending.clear();
                    if (!ok_p) { if (!hit_stop_seq) client_alive = false; return false; }
                }
                if (!in_think && !flush_stop_pending()) return false;
                in_think = true;
                return gen_cnt < max_tokens;
            }
            if (tid == TekkenTokenizer::ID_THINK_END) {
                if (!utf8_pending.empty()) {
                    if (!emit_piece(utf8_pending, in_think)) { client_alive = false; return false; }
                    utf8_pending.clear();
                }
                in_think = false;
                return gen_cnt < max_tokens;
            }
            if (!in_think && tid == TekkenTokenizer::ID_TOOL_CALLS) {
                if (!utf8_pending.empty()) {
                    if (in_tool_call) {
                        (in_tool_args ? cur_call_args : cur_call_name) += utf8_pending;
                    } else if (!feed_visible_piece(utf8_pending)) {
                        return false;
                    }
                    utf8_pending.clear();
                }
                if (!in_tool_call && !flush_stop_pending()) return false;
                if (!flush_current_tool_call()) { client_alive = false; return false; }
                in_tool_call = true;
                in_tool_args = false;
                return gen_cnt < max_tokens;
            }
            if (!in_think && in_tool_call && tid == TekkenTokenizer::ID_ARGS) {
                if (!utf8_pending.empty()) {
                    cur_call_name += utf8_pending;
                    utf8_pending.clear();
                }
                in_tool_args = true;
                return gen_cnt < max_tokens;
            }
            utf8_pending += tok.decode_token(tid, false);
            std::string ready = flush_complete_utf8(utf8_pending);
            if (!ready.empty()) {
                if (in_think) {
                    if (!emit_piece(ready, true)) { client_alive = false; return false; }
                } else if (in_tool_call) {
                    (in_tool_args ? cur_call_args : cur_call_name) += ready;
                } else {
                    if (!feed_visible_piece(ready)) return false;
                }
            }
            return gen_cnt < max_tokens;
        };

        while (client_alive && gen_cnt < max_tokens) {
            if (!consume_token(next_id)) break;
            if ((pl.mtp_loaded || opts.lookup_min_match > 0) && (temp <= 0.0f || opts.mtp_sample)) {
                std::vector<int> step_toks;
                const bool step_ok = temp <= 0.0f
                    ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)
                    : eng.step_mtp_sample(next_id, opts.mtp_depth, NcSamplingParams{temp, top_p, min_p, top_k}, rng,
                                          step_toks, err);
                if (!step_ok) {
                    std::fprintf(stderr, "[nc-http] MTP step error: %s\n", err.c_str());
                    break;
                }
                bool keep_going = true;
                for (size_t si = 0; si + 1 < step_toks.size() && client_alive; ++si) {
                    if (!consume_token(step_toks[si])) { keep_going = false; break; }
                }
                if (!keep_going || !client_alive || gen_cnt >= max_tokens) break;
                next_id = step_toks.back();
            } else {
                if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                    std::fprintf(stderr, "[nc-http] decode error: %s\n", err.c_str());
                    break;
                }
            }
        }
        if (client_alive && !hit_stop_seq) {
            if (!utf8_pending.empty()) {
                const std::string rep = "\xEF\xBF\xBD";
                if (in_think) emit_piece(rep, true);
                else if (in_tool_call) (in_tool_args ? cur_call_args : cur_call_name) += rep;
                else feed_visible_piece(rep);
                utf8_pending.clear();
            }
            if (in_tool_call && !flush_current_tool_call()) client_alive = false;
            if (client_alive && !hit_stop_seq) {
                flush_stop_pending();
            }
        }
        if (!tool_calls_acc.empty() && std::string(finish_reason) == "stop") {
            finish_reason = "tool_calls";
        }

        auto t_tg1 = std::chrono::steady_clock::now();
        if (gen_cnt > 0 && eng.cur_pos() >= 16) eng.save_prefix_checkpoint();
        double tg_ms = std::chrono::duration<double, std::milli>(t_tg1 - t_tg0).count();
        const int pp_total_n = (int)prompt_ids.size();
        const int pp_n = delta_n;
        const int pred_n = std::max(0, gen_cnt - 1);
        const double pp_tps = (double)pp_n / std::max(pp_ms / 1000.0, 1e-9);
        const double tg_tps = (double)pred_n / std::max(tg_ms / 1000.0, 1e-9);
        const auto& st = eng.stats();
        const double hit_pct = st.total_expert_lookups > 0
            ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
        const double mtp_pct = st.mtp_drafted > 0
            ? (100.0 * (double)st.mtp_accepted / (double)st.mtp_drafted) : 0.0;

        std::ostringstream tail;
        tail << "\"usage\":{\"prompt_tokens\":" << pp_total_n
             << ",\"completion_tokens\":" << gen_cnt
             << ",\"total_tokens\":" << (pp_total_n + gen_cnt)
             << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cache_n << "}}"
             << ",\"timings\":{\"cache_n\":" << cache_n << ",\"prompt_n\":" << pp_n
             << ",\"prompt_ms\":" << pp_ms
             << ",\"prompt_per_second\":" << pp_tps
             << ",\"predicted_n\":" << pred_n
             << ",\"predicted_ms\":" << tg_ms
             << ",\"predicted_per_second\":" << tg_tps
             << ",\"vram_hit_pct\":" << hit_pct
             << ",\"mtp_accept_pct\":" << mtp_pct << "}";

        if (stream) {
            if (client_alive) {
                std::ostringstream fin;
                fin << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    << created_ts << ",\"model\":\"" << json_escape(model_id)
                    << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"}],"
                    << tail.str() << "}\n\ndata: [DONE]\n\n";
                send_str(cli, fin.str());
            }
        } else {
            std::ostringstream body;
            body << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\",\"created\":"
                 << created_ts << ",\"model\":\"" << json_escape(model_id)
                 << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
            if (content_acc.empty() && !tool_calls_acc.empty()) {
                body << "null";
            } else {
                body << "\"" << json_escape(content_acc) << "\"";
            }
            if (!reasoning_acc.empty()) {
                body << ",\"reasoning_content\":\"" << json_escape(reasoning_acc) << "\"";
            }
            if (!tool_calls_acc.empty()) {
                body << ",\"tool_calls\":[";
                for (size_t i = 0; i < tool_calls_acc.size(); ++i) {
                    if (i > 0) body << ',';
                    body << "{\"id\":\"" << json_escape(tool_calls_acc[i].id)
                         << "\",\"type\":\"function\",\"function\":{\"name\":\""
                         << json_escape(tool_calls_acc[i].name) << "\",\"arguments\":\""
                         << json_escape(tool_calls_acc[i].arguments) << "\"}}";
                }
                body << "]";
            }
            body << "},\"finish_reason\":\"" << finish_reason << "\"}]," << tail.str() << "}";
            send_json_response(cli, 200, "OK", body.str(), cors_hdrs);
        }

        std::fprintf(stderr,
            "[nc-http] #%llu %s pp=%d (%.1f tok/s) tg=%d (%.2f tok/s) hit=%.1f%% mtp=%.1f%% finish=%s\n",
            (unsigned long long)req_counter, stream ? "SSE" : "JSON",
            pp_n, pp_tps, gen_cnt, tg_tps, hit_pct, mtp_pct, finish_reason);
        std::fflush(stderr);
    };

    NcHttpServer server(scfg, std::move(meta), std::move(inference_handler), std::move(tokenize_fn));
    if (!server.start_listener(true)) {
        return 1;
    }
    // Run the single-slot inference loop on the calling thread (which called eng.load) to preserve CUDA/HIP context affinity.
    server.run_inference_loop();
    server.stop();
    return 0;
}

#endif // NC_HTTP_SERVER_NO_ENGINE

} // namespace strata::nemochonk
