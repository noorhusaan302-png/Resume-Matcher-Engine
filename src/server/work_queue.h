// work_queue.h - a waiting line for work.
//
// A big upload (500 job posts, 200 resumes) cannot be done while the browser
// waits on one request. So each piece of work is put in a line, the request
// returns right away, and a few worker threads take work from the front of the
// line, one piece each, until the line is empty.
//
// Think of order tickets on the rail in a kitchen: the cashier adds tickets at
// one end, each cook takes the next ticket from the other end. Nobody takes the
// same ticket twice, and a cook with nothing to do waits for the next one.
//
// Work can also be added "for later" (push_after). That is how a retry waits
// before it tries again, without a worker standing around doing nothing.
#pragma once
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

class WorkQueue {
  public:
    using Task = std::function<void()>;
    using Clock = std::chrono::steady_clock;

    explicit WorkQueue(int workers) {
        for (int i = 0; i < workers; i++) threads_.emplace_back([this] { work(); });
    }

    // Finishes what is in the line now, then stops. Work that is still waiting
    // for its "later" time is not run: the caller's journal (bulk.h) remembers it.
    ~WorkQueue() {
        {
            std::lock_guard<std::mutex> g(mu_);
            closing_ = true;
        }
        wake_.notify_all();
        for (std::thread &t : threads_) t.join();
    }

    // Add one piece of work at the back of the line. Returns right away.
    void push(Task t) {
        {
            std::lock_guard<std::mutex> g(mu_);
            line_.push_back(std::move(t));
        }
        wake_.notify_one();               // wake one sleeping worker
    }

    // Add work that must not start before `delay_ms` from now.
    void push_after(Task t, long delay_ms) {
        {
            std::lock_guard<std::mutex> g(mu_);
            later_.push({Clock::now() + std::chrono::milliseconds(delay_ms), seq_++, std::move(t)});
        }
        wake_.notify_all();               // a sleeper may need to wake earlier than it planned
    }

    // Work that is waiting, now or later (not counting what a worker is doing).
    size_t waiting() {
        std::lock_guard<std::mutex> g(mu_);
        return line_.size() + later_.size();
    }

  private:
    struct Later {
        Clock::time_point when;
        unsigned long seq;                // keeps equal times in the order they were added
        Task task;
        bool operator>(const Later &o) const { return when != o.when ? when > o.when : seq > o.seq; }
    };

    // What every worker thread does: sleep until there is work, take the piece
    // at the front, let go of the lock, then do the work.
    void work() {
        for (;;) {
            Task t;
            {
                std::unique_lock<std::mutex> g(mu_);
                for (;;) {
                    // Anything whose "later" time has come moves into the line.
                    while (!later_.empty() && later_.top().when <= Clock::now()) {
                        line_.push_back(later_.top().task);
                        later_.pop();
                    }
                    if (!line_.empty()) break;
                    if (closing_) return;
                    if (later_.empty()) {
                        wake_.wait(g);                                    // nothing at all: sleep until told
                    } else {
                        // A copy, not a reference: while we sleep the lock is free, and
                        // another thread adding work can move the list in memory.
                        Clock::time_point due = later_.top().when;
                        wake_.wait_until(g, due);                         // sleep until the next one is due
                    }
                }
                t = std::move(line_.front());
                line_.pop_front();
            }                                       // lock released here: the slow part runs unlocked
            t();
        }
    }

    std::mutex mu_;                       // one thread at a time may touch the line
    std::condition_variable wake_;        // how a sleeping worker hears about new work
    std::deque<Task> line_;               // ready now
    std::priority_queue<Later, std::vector<Later>, std::greater<Later>> later_;   // soonest first
    std::vector<std::thread> threads_;
    unsigned long seq_ = 0;
    bool closing_ = false;
};
