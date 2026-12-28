// engine/tests/core/nc_http_server_test.cpp - GPU-free CPU tests for decoupled NcHttpServer.
// Verifies control-plane responsiveness during blocking inference, slow-client isolation,
// bounded FIFO inference queue + HTTP 503 overflow, worker-pool saturation 503, CORS headers,
// and clean shutdown.
#define NC_HTTP_SERVER_NO_ENGINE
#include "nc_http_server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace strata::nemochonk;
using namespace strata::nemochonk::http_detail;

namespace {

struct TestHttpResponse {
    int status_code = 0;
    std::string headers_raw;
    std::string body;
    double elapsed_ms = 0.0;
    bool ok = false;
};

nc_sock_t connect_loopback(int port, int timeout_ms = 5000) {
    nc_sock_t s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s == NC_INVALID_SOCK) return NC_INVALID_SOCK;
    int nodelay = 1;
    ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
    set_sock_timeouts(s, timeout_ms, timeout_ms);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        nc_close_sock(s);
        return NC_INVALID_SOCK;
    }
    return s;
}

TestHttpResponse send_raw_http(int port, const std::string& raw_req, int timeout_ms = 5000) {
    TestHttpResponse r;
    auto t0 = std::chrono::steady_clock::now();
    nc_sock_t s = connect_loopback(port, timeout_ms);
    if (s == NC_INVALID_SOCK) return r;
    if (!send_str(s, raw_req)) {
        nc_close_sock(s);
        return r;
    }
    std::string resp;
    char buf[4096];
    for (;;) {
#ifdef _WIN32
        int n = ::recv(s, buf, (int)sizeof(buf), 0);
#else
        ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
        if (n <= 0) break;
        resp.append(buf, (size_t)n);
    }
    nc_close_sock(s);
    auto t1 = std::chrono::steady_clock::now();
    r.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    size_t hdr_end = resp.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return r;
    r.headers_raw = resp.substr(0, hdr_end);
    r.body = resp.substr(hdr_end + 4);
    size_t sp1 = r.headers_raw.find(' ');
    if (sp1 != std::string::npos) {
        r.status_code = std::atoi(r.headers_raw.c_str() + sp1 + 1);
    }
    r.ok = (r.status_code > 0);
    return r;
}

std::string make_chat_post(const std::string& content, const std::string& extra_hdrs = "") {
    std::string body = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"" +
                       json_escape(content) + "\"}]}";
    std::ostringstream oss;
    oss << "POST /v1/chat/completions HTTP/1.1\r\n"
        << "Host: 127.0.0.1\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << extra_hdrs
        << "Connection: close\r\n\r\n"
        << body;
    return oss.str();
}

bool has_cors_header(const std::string& hdrs) {
    return to_lower_ascii(hdrs).find("access-control-allow-origin:") != std::string::npos;
}

bool is_valid_json_object(const std::string& s, JVal& out) {
    JParser p{s, 0};
    return p.parse_value(out) && out.type == JVal::Obj;
}

bool test_http_json_escape_utf8() {
    std::string raw = "hi \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 ";
    raw.push_back((char)0x9C);
    raw.push_back((char)0xC5);
    std::string esc = json_escape(raw);
    std::string expected = "hi \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 \xEF\xBF\xBD\xEF\xBF\xBD";
    bool pass = (esc == expected);
    std::printf("[%s] HTTP json_escape UTF-8 sanitization\n", pass ? "PASS" : "FAIL");
    return pass;
}

// Acceptance Criterion 1:
// Concurrent OPTIONS, /health, /v1/health, /props, and /v1/models finish in < 100 ms
// while an active /v1/chat/completions inference job blocks for 2 s.
bool test_control_responsive_during_blocking_inference() {
    NcHttpServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.http_workers = 4;
    cfg.max_inference_queue = 4;
    cfg.socket_timeout_ms = 5000;

    NcHttpServerMetadata meta;
    meta.model_id = "nemochonk-test-95b";
    meta.max_ctx = 8192;

    std::atomic<bool> inf_entered{false};
    std::mutex mu;
    std::condition_variable cv;

    auto handler = [&](NcHttpInferenceJob& job, uint64_t req_id, int64_t created_ts) {
        {
            std::lock_guard<std::mutex> lk(mu);
            inf_entered.store(true, std::memory_order_release);
        }
        cv.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(2000));
        std::ostringstream body;
        body << "{\"id\":\"chatcmpl-test-" << req_id << "\",\"object\":\"chat.completion\",\"created\":"
             << created_ts << ",\"model\":\"nemochonk-test-95b\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"done\"},\"finish_reason\":\"stop\"}]}";
        send_json_response(job.cli, 200, "OK", body.str(), job.req.cors_hdrs);
    };

    NcHttpServer srv(cfg, meta, handler);
    if (!srv.start_async(false)) {
        std::printf("[FAIL] control_responsive_during_inference: failed to start server\n");
        return false;
    }
    const int port = srv.bound_port();

    TestHttpResponse chat_resp;
    std::thread chat_thr([&]() {
        chat_resp = send_raw_http(port, make_chat_post("long prompt"), 10000);
    });

    {
        std::unique_lock<std::mutex> lk(mu);
        bool entered = cv.wait_for(lk, std::chrono::seconds(5), [&]() { return inf_entered.load(std::memory_order_acquire); });
        if (!entered) {
            srv.stop();
            chat_thr.join();
            std::printf("[FAIL] control_responsive_during_inference: inference never started\n");
            return false;
        }
    }

    struct Probe { const char* name; std::string req; int expect_status; };
    std::vector<Probe> probes = {
        {"OPTIONS /v1/chat/completions", "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", 204},
        {"GET /health", "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", 200},
        {"GET /v1/health", "GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", 200},
        {"GET /props", "GET /props HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", 200},
        {"GET /v1/models", "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", 200},
        {"GET /models", "GET /models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", 200},
        {"GET /unknown", "GET /does-not-exist HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", 404},
    };

    std::vector<TestHttpResponse> results(probes.size());
    std::vector<std::thread> threads;
    for (size_t i = 0; i < probes.size(); ++i) {
        threads.emplace_back([&, i]() {
            results[i] = send_raw_http(port, probes[i].req, 2000);
        });
    }
    for (auto& t : threads) t.join();

    bool ok = true;
    double max_ms = 0.0;
    for (size_t i = 0; i < probes.size(); ++i) {
        const auto& r = results[i];
        max_ms = std::max(max_ms, r.elapsed_ms);
        bool p_ok = r.ok && r.status_code == probes[i].expect_status && r.elapsed_ms < 100.0 && has_cors_header(r.headers_raw);
        if (probes[i].expect_status == 200) {
            JVal jv;
            p_ok &= is_valid_json_object(r.body, jv);
        }
        if (!p_ok) {
            std::printf("  [FAIL] probe %s: status=%d (expect %d) elapsed=%.2fms cors=%d\n",
                        probes[i].name, r.status_code, probes[i].expect_status, r.elapsed_ms, (int)has_cors_header(r.headers_raw));
            ok = false;
        }
    }

    chat_thr.join();
    srv.stop();

    ok &= chat_resp.ok && chat_resp.status_code == 200 && chat_resp.elapsed_ms >= 1800.0;
    std::printf("[%s] Control routes responsive during 2s blocking inference (max_ctrl=%.2fms, chat=%.1fms)\n",
                ok ? "PASS" : "FAIL", max_ms, chat_resp.elapsed_ms);
    return ok;
}

// Acceptance Criterion 2:
// A slow TCP client that connects and sends 0 bytes does not block /health or /v1/models.
bool test_slow_client_does_not_block_control() {
    NcHttpServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.http_workers = 4;
    cfg.socket_timeout_ms = 5000;

    NcHttpServerMetadata meta;
    meta.model_id = "nemochonk-test-95b";

    NcHttpServer srv(cfg, meta, [](NcHttpInferenceJob& job, uint64_t, int64_t) {
        send_json_response(job.cli, 200, "OK", "{\"ok\":true}", job.req.cors_hdrs);
    });
    if (!srv.start_async(false)) {
        std::printf("[FAIL] slow_client: failed to start server\n");
        return false;
    }
    const int port = srv.bound_port();

    // Open a stalled TCP client that sends zero bytes
    nc_sock_t slow_sock = connect_loopback(port, 5000);
    if (slow_sock == NC_INVALID_SOCK) {
        srv.stop();
        std::printf("[FAIL] slow_client: failed to connect slow socket\n");
        return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    auto r_health = send_raw_http(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", 2000);
    auto r_models = send_raw_http(port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", 2000);

    // Stop server WHILE slow_sock is still open to also verify clean shutdown unblocks stalled workers!
    auto t_stop0 = std::chrono::steady_clock::now();
    srv.stop();
    double stop_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_stop0).count();
    nc_close_sock(slow_sock);

    bool ok = r_health.ok && r_health.status_code == 200 && r_health.elapsed_ms < 100.0 &&
              r_models.ok && r_models.status_code == 200 && r_models.elapsed_ms < 100.0 &&
              stop_ms < 1000.0;
    std::printf("[%s] Slow stalled TCP client non-blocking (/health=%.2fms, /v1/models=%.2fms, shutdown=%.2fms)\n",
                ok ? "PASS" : "FAIL", r_health.elapsed_ms, r_models.elapsed_ms, stop_ms);
    return ok;
}

// Acceptance Criterion 3:
// Submitting more /v1/chat/completions requests than bounded queue capacity returns HTTP 503
// with valid JSON and CORS headers for excess requests while queued requests complete in FIFO order.
bool test_bounded_inference_queue_fifo_and_503() {
    NcHttpServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.http_workers = 6;
    cfg.max_inference_queue = 2; // 1 active + 2 waiting = 3 accepted; 4th & 5th must get 503
    cfg.socket_timeout_ms = 5000;

    NcHttpServerMetadata meta;
    meta.model_id = "nemochonk-test-95b";

    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool first_entered = false;
    bool release_first = false;
    std::vector<std::string> exec_order;
    std::mutex order_mu;

    auto handler = [&](NcHttpInferenceJob& job, uint64_t req_id, int64_t) {
        const std::string tag = job.req.msgs.empty() ? "" : job.req.msgs[0].content;
        {
            std::lock_guard<std::mutex> lk(order_mu);
            exec_order.push_back(tag);
        }
        if (tag == "req-1") {
            {
                std::lock_guard<std::mutex> lk(gate_mu);
                first_entered = true;
            }
            gate_cv.notify_all();
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return release_first; });
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        std::ostringstream body;
        body << "{\"id\":\"chatcmpl-" << req_id << "\",\"tag\":\"" << json_escape(tag) << "\"}";
        send_json_response(job.cli, 200, "OK", body.str(), job.req.cors_hdrs);
    };

    NcHttpServer srv(cfg, meta, handler);
    if (!srv.start_async(false)) {
        std::printf("[FAIL] bounded_queue: failed to start server\n");
        return false;
    }
    const int port = srv.bound_port();

    // 1. Start req-1 and wait until it is actively executing on the inference thread
    TestHttpResponse r1, r2, r3, r4, r5;
    std::thread t1([&]() { r1 = send_raw_http(port, make_chat_post("req-1"), 10000); });
    {
        std::unique_lock<std::mutex> lk(gate_mu);
        if (!gate_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return first_entered; })) {
            srv.stop();
            t1.join();
            std::printf("[FAIL] bounded_queue: req-1 did not enter inference\n");
            return false;
        }
    }

    // 2. Enqueue req-2 and wait until queue depth == 1, then enqueue req-3 and wait until queue depth == 2
    std::thread t2([&]() { r2 = send_raw_http(port, make_chat_post("req-2"), 10000); });
    for (int i = 0; i < 200 && srv.inference_queue_depth() < 1; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::thread t3([&]() { r3 = send_raw_http(port, make_chat_post("req-3"), 10000); });
    for (int i = 0; i < 200 && srv.inference_queue_depth() < 2; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    // 3. Submit excess req-4 and req-5 concurrently: both must get immediate HTTP 503 + valid JSON + CORS
    std::thread t4([&]() { r4 = send_raw_http(port, make_chat_post("req-4"), 2000); });
    std::thread t5([&]() { r5 = send_raw_http(port, make_chat_post("req-5"), 2000); });
    t4.join();
    t5.join();

    // 4. Release req-1 so req-1, req-2, req-3 complete in FIFO order
    {
        std::lock_guard<std::mutex> lk(gate_mu);
        release_first = true;
    }
    gate_cv.notify_all();
    t1.join();
    t2.join();
    t3.join();

    // 5. Check /health reports requests_served == 3
    auto r_health = send_raw_http(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", 2000);
    srv.stop();

    JVal j4, j5, jh;
    bool ok = true;
    ok &= r1.ok && r1.status_code == 200;
    ok &= r2.ok && r2.status_code == 200;
    ok &= r3.ok && r3.status_code == 200;
    ok &= r4.ok && r4.status_code == 503 && has_cors_header(r4.headers_raw) && is_valid_json_object(r4.body, j4) && j4.get("error") != nullptr;
    ok &= r5.ok && r5.status_code == 503 && has_cors_header(r5.headers_raw) && is_valid_json_object(r5.body, j5) && j5.get("error") != nullptr;
    ok &= (exec_order.size() == 3 && exec_order[0] == "req-1" && exec_order[1] == "req-2" && exec_order[2] == "req-3");
    ok &= r_health.ok && r_health.status_code == 200 && is_valid_json_object(r_health.body, jh) &&
          jh.get("requests_served") && jh.get("requests_served")->as_int(-1) == 3;

    std::printf("[%s] Bounded inference queue FIFO + 503 overflow (order=[%s,%s,%s], r4=%d, r5=%d, served=%d)\n",
                ok ? "PASS" : "FAIL",
                exec_order.size() > 0 ? exec_order[0].c_str() : "?",
                exec_order.size() > 1 ? exec_order[1].c_str() : "?",
                exec_order.size() > 2 ? exec_order[2].c_str() : "?",
                r4.status_code, r5.status_code,
                (jh.get("requests_served") ? jh.get("requests_served")->as_int(-1) : -1));
    return ok;
}

// Worker-pool saturation test: when all HTTP workers + pending socket slots are occupied,
// excess connections receive HTTP 503 with valid JSON and CORS headers.
bool test_worker_pool_saturation_503() {
    NcHttpServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.http_workers = 1;
    cfg.max_pending_sockets = 1;
    cfg.socket_timeout_ms = 5000;

    NcHttpServerMetadata meta;
    meta.model_id = "nemochonk-test-95b";

    NcHttpServer srv(cfg, meta, [](NcHttpInferenceJob& job, uint64_t, int64_t) {
        send_json_response(job.cli, 200, "OK", "{\"ok\":true}", job.req.cors_hdrs);
    });
    if (!srv.start_async(false)) {
        std::printf("[FAIL] worker_pool_saturation: failed to start server\n");
        return false;
    }
    const int port = srv.bound_port();

    // Occupy the 1 worker thread and the 1 pending socket slot
    nc_sock_t stall1 = connect_loopback(port, 5000);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    nc_sock_t stall2 = connect_loopback(port, 5000);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    // 3rd connection must get immediate HTTP 503 with valid JSON and CORS headers
    auto r3 = send_raw_http(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", 2000);

    srv.stop();
    nc_close_sock(stall1);
    nc_close_sock(stall2);

    JVal j3;
    bool ok = r3.ok && r3.status_code == 503 && has_cors_header(r3.headers_raw) &&
              is_valid_json_object(r3.body, j3) && j3.get("error") != nullptr;
    std::printf("[%s] Worker pool saturation returns HTTP 503 + JSON + CORS (status=%d, elapsed=%.2fms)\n",
                ok ? "PASS" : "FAIL", r3.status_code, r3.elapsed_ms);
    return ok;
}

// Microbenchmark comparing control-plane p99 latency under active 500ms inference
// and single-client request overhead.
void run_latency_benchmark() {
    NcHttpServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.http_workers = 8;
    cfg.max_inference_queue = 8;
    cfg.socket_timeout_ms = 5000;

    NcHttpServerMetadata meta;
    meta.model_id = "nemochonk-bench";

    std::atomic<bool> inf_active{false};
    auto handler = [&](NcHttpInferenceJob& job, uint64_t req_id, int64_t) {
        if (!job.req.msgs.empty() && job.req.msgs[0].content == "slow") {
            inf_active.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(1000));
            inf_active.store(false, std::memory_order_release);
        }
        send_json_response(job.cli, 200, "OK", "{\"id\":" + std::to_string(req_id) + "}", job.req.cors_hdrs);
    };

    NcHttpServer srv(cfg, meta, handler);
    if (!srv.start_async(false)) return;
    const int port = srv.bound_port();

    // 1. Measure control-plane p50/p99 latency during a 1000ms blocking inference turn
    std::thread slow_thr([&]() {
        send_raw_http(port, make_chat_post("slow"), 5000);
    });
    while (!inf_active.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    std::vector<double> ctrl_ms;
    ctrl_ms.reserve(100);
    for (int i = 0; i < 100; ++i) {
        const char* path = (i % 3 == 0) ? "/health" : (i % 3 == 1 ? "/props" : "/v1/models");
        std::string req = std::string("GET ") + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        auto r = send_raw_http(port, req, 2000);
        if (r.ok && r.status_code == 200) ctrl_ms.push_back(r.elapsed_ms);
    }
    slow_thr.join();

    std::sort(ctrl_ms.begin(), ctrl_ms.end());
    double p50 = ctrl_ms.empty() ? -1.0 : ctrl_ms[ctrl_ms.size() / 2];
    double p99 = ctrl_ms.empty() ? -1.0 : ctrl_ms[(ctrl_ms.size() * 99) / 100];

    // 2. Measure single-client fast-path chat round-trip overhead (100 sequential requests)
    auto t0 = std::chrono::steady_clock::now();
    int fast_ok = 0;
    for (int i = 0; i < 100; ++i) {
        auto r = send_raw_http(port, make_chat_post("fast"), 2000);
        if (r.ok && r.status_code == 200) ++fast_ok;
    }
    double fast_total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    srv.stop();

    std::printf("[BENCH] Control-plane during 1000ms inference (n=%zu): p50=%.3fms p99=%.3fms (baseline single-thread: ~1000ms)\n",
                ctrl_ms.size(), p50, p99);
    std::printf("[BENCH] Single-client chat dispatch overhead (%d/100 ok): avg=%.3fms/req\n",
                fast_ok, fast_total_ms / 100.0);
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    bool ok = true;
    ok &= test_http_json_escape_utf8();
    ok &= test_control_responsive_during_blocking_inference();
    ok &= test_slow_client_does_not_block_control();
    ok &= test_bounded_inference_queue_fifo_and_503();
    ok &= test_worker_pool_saturation_503();
    if (do_bench) run_latency_benchmark();

    std::printf("NC_HTTP_SERVER_TEST: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
