#pragma once
#include <thread>
#include <condition_variable>
#include <mutex>
#include <deque>
#include <atomic>
#ifndef THREADS
#define THREADS 2
#endif
// Ordered work per stratum; neither model selection nor the coding order
// depends on the timing of tasks. THREADS=0 executes them synchronously.
struct Queue {
    struct Job {void (*run)(void*);void* arg;};
    std::deque<Job> jobs;
    std::mutex m;
    std::condition_variable cv;
    bool stop=false;
    std::thread th;
    void run(){
        std::unique_lock<std::mutex> lock(m);
        while(true){
            cv.wait(lock,[&](){return stop||!jobs.empty();});
            if(jobs.empty())break;
            Job j=jobs.front();jobs.pop_front();
            lock.unlock();j.run(j.arg);lock.lock();
        }
    }
    void submit(Job j){
        if(!THREADS){j.run(j.arg);return;}
        {std::lock_guard<std::mutex> lock(m);jobs.push_back(j);}
        cv.notify_one();
    }
    Queue(){if(THREADS)th=std::thread([this]{run();});}
    ~Queue(){if(THREADS){
        {std::lock_guard<std::mutex> lock(m);stop=true;}
        cv.notify_one();th.join();
    }}
};
