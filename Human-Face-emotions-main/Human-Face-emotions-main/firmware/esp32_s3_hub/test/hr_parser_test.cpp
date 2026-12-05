#include "../include/hr_parser.h"
#include <cassert>
#include <cmath>
#include <iostream>
int main() {
    unsigned checks=0;
    auto check=[&](bool value) { assert(value); ++checks; };
    HeartRate h;
    const uint8_t eight[]={0,72};
    check(parseHeartRate(eight,sizeof eight,h) && h.bpm==72 && h.contact==-1 && h.rr.empty());
    const uint8_t full[]={0x1f,0x2c,0x01,0x34,0x12,0x00,0x04,0x00,0x02};
    check(parseHeartRate(full,sizeof full,h) && h.bpm==300 && h.contact==1 && h.energy==0x1234);
    check(h.rr.size()==2 && std::abs(h.rr[0]-1000)<.01 && std::abs(h.rr[1]-500)<.01);
    const uint8_t absent[]={4,60};
    check(parseHeartRate(absent,sizeof absent,h) && h.contact==0);
    const uint8_t truncated[]={0x19,70};
    check(!parseHeartRate(truncated,sizeof truncated,h));
    const uint8_t oddRR[]={0x10,70,0};
    check(!parseHeartRate(oddRR,sizeof oddRR,h));
    const uint8_t missingRR[]={0x10,70};
    check(!parseHeartRate(missingRR,sizeof missingRR,h));
    check(!parseHeartRate(eight,1,h));
    check(!parseHeartRate(nullptr,8,h));
    const uint8_t hr16[]={1,0xff,0xff};
    check(parseHeartRate(hr16,sizeof hr16,h) && h.bpm==65535);
    const uint8_t unsupportedContact[]={2,72};
    check(parseHeartRate(unsupportedContact,sizeof unsupportedContact,h) && h.contact==-1);
    const uint8_t energy8[]={8,72,0x34,0x12};
    check(parseHeartRate(energy8,sizeof energy8,h) && h.energy==0x1234 && h.rr.empty());
    const uint8_t reserved[]={0xe0,72};
    check(parseHeartRate(reserved,sizeof reserved,h) && h.bpm==72);
    h.bpm=99;
    check(!parseHeartRate(truncated,sizeof truncated,h) && h.bpm==99);
    std::cout << checks << " BLE parser assertions passed\n";
}

