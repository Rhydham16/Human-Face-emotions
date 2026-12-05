#pragma once
#include <Wire.h>
#include "config.h"
struct ImuSample { float ax,ay,az,gx,gy,gz; };
class ImuDriver {
public:
    virtual bool begin()=0;
    virtual bool read(ImuSample& sample)=0;
    virtual ~ImuDriver()=default;
};
class MPU6050Driver : public ImuDriver {
    bool write(uint8_t reg,uint8_t value) {
        Wire.beginTransmission(IMU_ADDRESS); Wire.write(reg); Wire.write(value);
        return Wire.endTransmission()==0;
    }
public:
    bool begin() override {
        Wire.begin(IMU_SDA,IMU_SCL);
        Wire.setTimeOut(20);
        Wire.beginTransmission(IMU_ADDRESS); Wire.write(0x75);
        if (Wire.endTransmission(false)!=0 || Wire.requestFrom(uint8_t(IMU_ADDRESS),uint8_t(1))!=1) return false;
        if ((Wire.read() & 0x7e)!=0x68) return false;
        return write(0x6b,0x01) && write(0x1a,0x03) && write(0x19,1000/IMU_HZ-1) && write(0x1b,0) && write(0x1c,0);
    }
    bool read(ImuSample& s) override {
        Wire.beginTransmission(IMU_ADDRESS); Wire.write(0x3b);
        if (Wire.endTransmission(false)!=0 || Wire.requestFrom(uint8_t(IMU_ADDRESS),uint8_t(14))!=14) return false;
        auto word=[]() -> int16_t { int hi=Wire.read(); return int16_t((hi<<8)|Wire.read()); };
        s.ax=word()/16384.f*9.80665f; s.ay=word()/16384.f*9.80665f; s.az=word()/16384.f*9.80665f;
        word(); // temperature
        s.gx=word()/131.f; s.gy=word()/131.f; s.gz=word()/131.f;
        return true;
    }
};
