#include <Wire.h>
#include <WiFi.h>
#include <Adafruit_INA219.h>
#include <Firebase_ESP_Client.h>
#include <time.h>

const char* WIFI_SSID = "YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* FIREBASE_API_KEY = "YOUR_FIREBASE_WEB_API_KEY";
const char* FIREBASE_DATABASE_URL =
    "https://edi-sem-3-f2ddb-default-rtdb.asia-southeast1.firebasedatabase.app";
const char* FIREBASE_USER_EMAIL = "YOUR_DEDICATED_FIREBASE_USER_EMAIL";
const char* FIREBASE_USER_PASSWORD = "YOUR_DEDICATED_FIREBASE_USER_PASSWORD";
const char* METER_ID = "ESP32-METER-001";
const float LOW_CURRENT_THRESHOLD_MA = 50.0;

Adafruit_INA219 ina219;
FirebaseData firebaseData;
FirebaseAuth firebaseAuth;
FirebaseConfig firebaseConfig;

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);

  if (!ina219.begin()) {
    Serial.println("INA219 NOT FOUND. Check sensor wiring.");
    while (true) {
      delay(1000);
    }
  }
  Serial.println("INA219 connected.");

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\nWi-Fi connected.");
  configTime(0, 0, "pool.ntp.org", "time.nist.gov");

  firebaseConfig.api_key = FIREBASE_API_KEY;
  firebaseConfig.database_url = FIREBASE_DATABASE_URL;
  firebaseAuth.user.email = FIREBASE_USER_EMAIL;
  firebaseAuth.user.password = FIREBASE_USER_PASSWORD;

  Firebase.begin(&firebaseConfig, &firebaseAuth);
  Firebase.reconnectWiFi(true);
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("Wi-Fi disconnected; reconnecting.");
    WiFi.reconnect();
    delay(2000);
    return;
  }

  if (!Firebase.ready()) {
    Serial.println("Waiting for Firebase sign-in...");
    delay(2000);
    return;
  }

  const float voltage = ina219.getBusVoltage_V();
  const float current_mA = ina219.getCurrent_mA();
  const float power_mW = ina219.getPower_mW();
  const String status =
      current_mA > LOW_CURRENT_THRESHOLD_MA ? "NORMAL" : "LOW CONSUMPTION";

  Serial.println("-------------------------");
  Serial.printf("Voltage: %.2f V\n", voltage);
  Serial.printf("Current: %.2f mA\n", current_mA);
  Serial.printf("Power: %.2f mW\n", power_mW);
  Serial.printf("STATUS: %s\n", status.c_str());

  FirebaseJson reading;
  reading.set("meter_id", METER_ID);
  reading.set("meter_type", "DC Prototype");
  reading.set("voltage", voltage);
  reading.set("current", current_mA / 1000.0);
  reading.set("current_mA", current_mA);
  reading.set("power", power_mW / 1000.0);
  reading.set("power_mW", power_mW);
  reading.set("status", status);

  const time_t timestamp = time(nullptr);
  if (timestamp > 1700000000) {
    reading.set("timestamp", (long)timestamp);
  }

  if (Firebase.RTDB.pushJSON(&firebaseData, "/readings", &reading)) {
    Serial.print("Firebase upload OK. Path: ");
    Serial.println(firebaseData.dataPath());
  } else {
    Serial.print("Firebase upload failed: ");
    Serial.println(firebaseData.errorReason());
  }

  delay(5000);
}
