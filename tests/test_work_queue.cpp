// Checks the waiting line: every piece of work runs exactly once, on more than one thread.
#include "../work_queue.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <set>

int main() {
    const int N = 500;
    std::vector<std::atomic<int>> ran(N);
    std::mutex mu;
    std::set<std::thread::id> who;
    auto start = std::chrono::steady_clock::now();
    {
        WorkQueue q(4);
        for (int i = 0; i < N; i++)
            q.push([&, i] {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));   // pretend to embed something
                ran[i]++;
                std::lock_guard<std::mutex> g(mu);
                who.insert(std::this_thread::get_id());
            });
        double pushed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        printf("pushed %d pieces in %.4f s (did not wait for the work)\n", N, pushed);
    }   // leaving this block waits for the line to empty
    double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    int once = 0;
    for (int i = 0; i < N; i++) once += ran[i] == 1;
    printf("ran exactly once: %d of %d\nthreads used: %zu\nall done in %.2f s (one thread would take %.2f s)\n",
           once, N, who.size(), total, N * 0.002);

    // Work added "for later" does not start early, and does not hold up work that is ready now.
    std::atomic<int> order{0};
    int later_was = 0, now_was = 0;
    double waited = 0;
    {
        WorkQueue q(2);
        auto t0 = std::chrono::steady_clock::now();
        q.push_after([&] {
            waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            later_was = ++order;
        }, 80);
        q.push([&] { now_was = ++order; });
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    printf("later work started after %.0f ms (asked for 80), after the work that was ready: %s\n", waited * 1000,
           now_was == 1 && later_was == 2 ? "yes" : "NO");
    bool later_ok = waited >= 0.079 && now_was == 1 && later_was == 2;
    return once == N && who.size() > 1 && later_ok ? 0 : 1;
}
