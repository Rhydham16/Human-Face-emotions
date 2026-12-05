#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

struct HeartRate {
    uint16_t bpm = 0;
    int contact = -1; // -1 unknown/unsupported, 0 absent, 1 detected
    int energy = -1;
    std::vector<float> rr;
};
inline bool parseHeartRate(const uint8_t* p, size_t n, HeartRate& output) {
    if (!p || n < 2) return false;
    HeartRate h;
    const auto flags = p[0];
    size_t i = 1;
    auto read16 = [&]() -> uint16_t { uint16_t v = p[i] | (uint16_t(p[i+1])<<8); i+=2; return v; };
    if (flags & 1) { if (i+2>n) return false; h.bpm=read16(); }
    else h.bpm=p[i++];
    if (flags & 4) h.contact=(flags & 2) ? 1 : 0;
    if (flags & 8) { if (i+2>n) return false; h.energy=read16(); }
    if (flags & 16) {
        if (i==n || (n-i)%2) return false;
        while (i+2<=n) h.rr.push_back(read16()*1000.f/1024.f);
    }
    output=h;
    return true;
}
