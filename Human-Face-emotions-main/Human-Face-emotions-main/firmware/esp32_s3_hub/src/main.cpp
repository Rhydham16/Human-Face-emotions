#include <Arduino.h>
#include <ArduinoJson.h>
#include <NimBLEDevice.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <atomic>
#include "config.h"
#include "imu.h"
#include "hr_parser.h"

MPU6050Driver imu;
WiFiUDP udp;
NimBLEClient* client = nullptr;
const NimBLEAdvertisedDevice* candidate = nullptr;
std::atomic<bool> pending{false}, connected{false};
SemaphoreHandle_t hrMutex;
HeartRate latest;
std::vector<float> pendingRR;
uint32_t hrTimestamp=0;
bool haveHR=false;
bool imuReady=false;

void notification(NimBLERemoteCharacteristic*, uint8_t* data, size_t len, bool) {
    HeartRate parsed;
    if (!parseHeartRate(data,len,parsed)) return;
    xSemaphoreTake(hrMutex,portMAX_DELAY);
    latest=parsed;
    hrTimestamp=millis(); haveHR=true;
    for (auto rr: parsed.rr) if (pendingRR.size()<128) pendingRR.push_back(rr);
    xSemaphoreGive(hrMutex);
}
class ClientCallbacks : public NimBLEClientCallbacks {
    void onDisconnect(NimBLEClient*, int) override {
        xSemaphoreTake(hrMutex,portMAX_DELAY);
        connected=false;
        haveHR=false; pendingRR.clear(); latest=HeartRate{};
        xSemaphoreGive(hrMutex);
    }
} clientCallbacks;
class ScanCallbacks : public NimBLEScanCallbacks {
    void onResult(const NimBLEAdvertisedDevice* device) override {
        if (!pending && device->haveName() && device->getName().find(POLAR_NAME_PREFIX)==0 &&
            device->isAdvertisingService(NimBLEUUID(uint16_t(0x180d)))) {
            candidate=device;
            pending=true;
            NimBLEDevice::getScan()->stop();
        }
    }
} scanCallbacks;

void bleWorker(void*) {
    auto scan=NimBLEDevice::getScan();
    while (true) {
        if (pending.exchange(false)) {
            bool ok=client->connect(candidate);
            if (ok) {
                auto service=client->getService(NimBLEUUID(uint16_t(0x180d)));
                auto characteristic=service ? service->getCharacteristic(NimBLEUUID(uint16_t(0x2a37))) : nullptr;
                ok=characteristic && characteristic->canNotify() && characteristic->subscribe(true,notification);
            }
            connected=ok;
            if (!ok && client->isConnected()) client->disconnect();
            candidate=nullptr;
        }
        if (!connected && !pending && !scan->isScanning()) scan->start(5000);
        vTaskDelay(pdMS_TO_TICKS(250));
    }
}
void setup() {
    Serial.begin(SERIAL_BAUD);
    hrMutex=xSemaphoreCreateMutex();
    imuReady=imu.begin();
    NimBLEDevice::init("DrivePulse Hub");
    client=NimBLEDevice::createClient();
    client->setClientCallbacks(&clientCallbacks,false);
    client->setConnectTimeout(5);
    auto scan=NimBLEDevice::getScan();
    scan->setScanCallbacks(&scanCallbacks,false);
    scan->setActiveScan(true);
    scan->setMaxResults(16);
    xTaskCreate(bleWorker,"polar",8192,nullptr,1,nullptr);
#if ENABLE_WIFI_UDP
    WiFi.mode(WIFI_STA); WiFi.begin(WIFI_SSID,WIFI_PASSWORD); WiFi.setAutoReconnect(true);
#endif
}
void loop() {
    static uint32_t last=0,lastRetry=0;
    uint32_t now=millis();
    if (uint32_t(now-last)<1000/IMU_HZ) { delay(1); return; }
    last=now;
    if (!imuReady && uint32_t(now-lastRetry)>2000) { imuReady=imu.begin(); lastRetry=now; }
    ImuSample sample;
    bool valid=imuReady && imu.read(sample);
    if (!valid) imuReady=false;
    JsonDocument doc;
    doc["esp_timestamp_ms"]=now;
    if (valid) {
        auto obj=doc["imu"].to<JsonObject>();
        obj["ax"]=sample.ax; obj["ay"]=sample.ay; obj["az"]=sample.az;
        obj["gx"]=sample.gx; obj["gy"]=sample.gy; obj["gz"]=sample.gz;
    } else doc["imu"]=nullptr;
    auto p=doc["polar"].to<JsonObject>();
    auto rr=p["rr_intervals_ms"].to<JsonArray>();
    xSemaphoreTake(hrMutex,portMAX_DELAY);
    p["connected"]=connected.load();
    if (haveHR) {
        p["hr_bpm"]=latest.bpm;
        p["measurement_age_ms"]=uint32_t(millis()-hrTimestamp);
        if (latest.contact<0) p["contact"]=nullptr; else p["contact"]=bool(latest.contact);
        if (latest.energy<0) p["energy_expended"]=nullptr; else p["energy_expended"]=latest.energy;
        for (auto value: pendingRR) rr.add(value);
    } else { p["hr_bpm"]=nullptr; p["contact"]=nullptr; p["measurement_age_ms"]=nullptr; }
    pendingRR.clear();
    xSemaphoreGive(hrMutex);
    String line; serializeJson(doc,line);
    Serial.println(line);
#if ENABLE_WIFI_UDP
    if (WiFi.status()==WL_CONNECTED) {
        udp.beginPacket(UDP_HOST,UDP_PORT); udp.print(line); udp.endPacket();
    }
#endif
}
