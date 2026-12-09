#include <cstdint>
#include <cstdio>
#include <vector>
#include "resize.h"
using namespace fastresize;

int main(){
    struct Case { int sh, sw, dh, dw, ch; };
    std::vector<Case> cases = {
        {1,1,1,1,1},{1,1,5,5,3},{5,5,1,1,4},{2,3,7,4,2},{7,4,3,9,3},
        {1,100,1,40,1},{100,1,40,1,1},{13,17,13,17,3},{31,29,17,23,4},
        {3,3,100,100,3},{100,100,3,3,1},{2,2,2,2,2},
    };
    int failures = 0;
    for (const auto& c : cases) {
        for (int dtype = 0; dtype <= 1; ++dtype) {
            if (dtype == 0) {
                std::vector<uint8_t> src((size_t)c.sh*c.sw*c.ch);
                for (size_t i=0;i<src.size();++i) src[i]=(uint8_t)(i*7+3);
                std::vector<uint8_t> dst((size_t)c.dh*c.dw*c.ch, 0xCD);
                int rc = resize_2d(src.data(),c.sh,c.sw,c.ch,dst.data(),
                                   c.dh,c.dw,dtype);
                if (rc != 0){ printf("FAIL rc=%d case\n",rc); failures++; }
            } else {
                std::vector<float> src((size_t)c.sh*c.sw*c.ch);
                for (size_t i=0;i<src.size();++i) src[i]=i*0.5f-3.0f;
                std::vector<float> dst((size_t)c.dh*c.dw*c.ch, 0.0f);
                int rc = resize_2d(src.data(),c.sh,c.sw,c.ch,dst.data(),
                                   c.dh,c.dw,dtype);
                if (rc != 0){ printf("FAIL rc=%d\n",rc); failures++; }
            }
        }
    }
    // invalid arguments must return error codes, never crash
    uint8_t tiny[4] = {1,2,3,4};
    uint8_t out[4];
    if (resize_2d(tiny,0,2,1,out,2,2,0) != -1) failures++;
    if (resize_2d(tiny,2,2,1,out,-1,2,0) != -2) failures++;
    if (resize_2d(nullptr,2,2,1,out,2,2,0) != -3) failures++;
    if (resize_2d(tiny,2,2,1,out,2,2,99) != -4) failures++;
    // zero-sized output is a no-op success
    if (resize_2d(tiny,2,2,1,out,0,2,0) != 0) failures++;
    if (failures) printf("FAILURES: %d\n", failures);
    else printf("ALL ASAN/UBSAN CASES PASSED\n");
    return failures ? 1 : 0;
}
