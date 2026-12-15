#include <klan/engine/engine.hpp>
#include <iostream>
#include <cassert>
#include <chrono>
#include <fstream>
#include <filesystem>
#include <thread>

// Minimal dummy for ILemmatizer if needed during tests, though Engine header
// accepts a shared_ptr so we can just pass nullptr.

using namespace klan::engine;

void test_sync_analysis() {
    Engine engine;
    auto result = engine.run("hello world sync test");
    assert(result.total_tokens == 4);
    assert(!result.cancelled);
    std::cout << "test_sync_analysis [PASS]\n";
}

void test_async_analysis() {
    Engine engine;
    auto future = engine.run_async("hello world async test");
    auto result = future.get();
    assert(result.total_tokens == 4);
    assert(!result.cancelled);
    std::cout << "test_async_analysis [PASS]\n";
}

void test_async_cancellation() {
    Engine engine;
    std::stop_source stop_source;

    auto future = engine.run_async("first word second word", AnalysisMode::Full, stop_source.get_token(),
        [&](const Progress&) { stop_source.request_stop(); });
    auto result = future.get();
    assert(result.cancelled == true);
    std::cout << "test_async_cancellation [PASS]\n";
}

void test_batch_analysis() {
    Engine engine;
    std::filesystem::path p1 = "test_file_1.txt";
    std::filesystem::path p2 = "test_file_2.txt";

    {
        std::ofstream(p1) << "file one content";
        std::ofstream(p2) << "file two content here";
    }

    auto future = engine.run_batch_async({p1, p2});
    auto results = future.get();

    assert(results.size() == 2);
    assert(results[0].total_tokens == 3);
    assert(results[1].total_tokens == 4);

    std::filesystem::remove(p1);
    std::filesystem::remove(p2);
    std::cout << "test_batch_analysis [PASS]\n";
}

void test_progress_callback() {
    Engine engine;
    int progress_calls = 0;

    auto future = engine.run_async("progress test text", AnalysisMode::Full, {}, [&](const Progress& p) {
        progress_calls++;
    });

    future.wait();
    assert(progress_calls > 0);
    std::cout << "test_progress_callback [PASS]\n";
}

void test_is_running() {
    Engine engine;
    assert(!engine.is_running());

    std::promise<void> entered;
    std::promise<void> resume;
    auto resumed = resume.get_future();
    auto future = engine.run_async("word", AnalysisMode::Full, {}, [&](const Progress&) {
        entered.set_value();
        resumed.wait();
    });
    entered.get_future().wait();
    assert(engine.is_running());
    resume.set_value();
    future.get();
    assert(!engine.is_running());
    std::cout << "test_is_running [PASS]\n";
}

int main() {
    test_sync_analysis();
    test_async_analysis();
    test_async_cancellation();
    test_batch_analysis();
    test_progress_callback();
    test_is_running();

    std::cout << "\nAll 6 tests passed successfully.\n";
    return 0;
}
