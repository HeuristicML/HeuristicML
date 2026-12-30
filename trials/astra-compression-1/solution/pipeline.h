#pragma once
#include "parallel.h"
#include "ppm.h"
#ifndef PIPE
#define PIPE (THREADS>0)
#endif
// Overlap whole-symbol prediction with the hashed table lookups.
// The worker only reads bytes strictly before the symbol being coded.
struct Pipeline : PPM {
    alignas(64) std::atomic<int> requested{-1},done{-1};
    const u8* data=nullptr;
    std::thread thread;
    static inline void relax(){ _mm_pause(); }
    void calc(int i){
        if(i)update(data,i-1,data[i-1]);
        predict();
    }
    void begin(const u8*s,int i){
        if(!i){
            data=s;
            if(PIPE)thread=std::thread([this]{
                for(int k=0;;k++){
                    int n;
                    while((n=requested.load(std::memory_order_acquire))==-1)relax();
                    if(n<0)break;
                    requested.store(-1,std::memory_order_relaxed);
                    calc(k);
                    done.store(k,std::memory_order_release);
                }
            });
        }
        if(PIPE)requested.store(i,std::memory_order_release);
        else calc(i);
    }
    inline void sync(int i){if(PIPE)while(done.load(std::memory_order_acquire)!=i)relax();}
    ~Pipeline(){
        if(thread.joinable()){
            requested.store(-2,std::memory_order_release);
            thread.join();
        }
    }
};
