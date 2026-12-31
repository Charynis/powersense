/*
 * ════════════════════════════════════════════════════════════════════════
 *  POWERSENSE PRO — ESP32 + PZEM-004T Energy Monitor
 *  Reads Voltage, Current, Active Power, Active Energy, Frequency, PF
 *  Sends data to Supabase every READ_INTERVAL seconds
 * ════════════════════════════════════════════════════════════════════════
 *
 *  WIRING:
 *  ───────────────────────────────────────────
 *  PZEM-004T Pin    →    ESP32 Pin
 *  ───────────────────────────────────────────
 *  VCC (5V)         →    VIN (5V)
 *  GND              →    GND
 *  TX               →    GPIO16  (ESP32 RX2)
 *  RX               →    GPIO17  (ESP32 TX2)
 *
 *  PZEM-004T AC side:
 *  ───────────────────────────────────────────
 *  L  (Line in)     →    230V Live from supply (through machine isolator)
 *  N  (Neutral in)  →    230V Neutral from supply
 *  L' (Line out)    →    230V Live to machine
 *  N' (Neutral out) →    230V Neutral to machine
 *
 *  ⚠ Cut only the wire going to the machine — never the main supply line.
 *  ⚠ Always isolate power before wiring. Confirm dead with a tester.
 *
 *  LIBRARIES REQUIRED (Install via Arduino IDE Library Manager):
 *  - PZEM004Tv30 by Jakub Mandula  → search "PZEM004Tv30"
 *  - ArduinoJson by Benoit Blanchon
 *
 * ════════════════════════════════════════════════════════════════════════
 */

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <time.h>
#include <PZEM004Tv30.h>
#include <ArduinoJson.h>

// ─── CONFIGURATION — EDIT THESE ─────────────────────────────────────────
const char* WIFI_SSID     = "";
const char* WIFI_PASSWORD = "";

const char* SUPABASE_URL      = "";
const char* SUPABASE_ANON_KEY = "";   // use SERVICE ROLE key if RLS restricts anon insert
const char* TABLE_NAME        = "";

const char* DEVICE_ID = "";   // unique name for this machine

const unsigned long READ_INTERVAL = 5000;     // read sensor every 5 sec
const unsigned long POST_INTERVAL = 30000;    // send to Supabase every 30 sec

// ─── TLS ─────────────────────────────────────────────────────────────────
// Root CA that signs *.supabase.co (GTS Root R4 — Google Trust Services).
// Pinning this (instead of client.setInsecure()) is what actually stops a
// man-in-the-middle: without it ESP32's HTTPClient will happily complete a
// TLS handshake with ANY certificate, including one from an attacker
// spoofing api.supabase.co on the LAN/DNS.
// If Supabase ever rotates to a different CA, replace this PEM (re-fetch
// with: echo | openssl s_client -connect <project>.supabase.co:443 -showcerts).
const char* SUPABASE_ROOT_CA PROGMEM = R"EOF(
-----BEGIN CERTIFICATE-----
MIICCTCCAY6gAwIBAgINAgPlwGjvYxqccpBQUjAKBggqhkjOPQQDAzBHMQswCQYD
VQQGEwJVUzEiMCAGA1UEChMZR29vZ2xlIFRydXN0IFNlcnZpY2VzIExMQzEUMBIG
A1UEAxMLR1RTIFJvb3QgUjQwHhcNMTYwNjIyMDAwMDAwWhcNMzYwNjIyMDAwMDAw
WjBHMQswCQYDVQQGEwJVUzEiMCAGA1UEChMZR29vZ2xlIFRydXN0IFNlcnZpY2Vz
IExMQzEUMBIGA1UEAxMLR1RTIFJvb3QgUjQwdjAQBgcqhkjOPQIBBgUrgQQAIgNi
AATzdHOnaItgrkO4NcWBMHtLSZ37wWHO5t5GvWvVYRg1rkDdc/eJkTBa6zzuhXyi
QHY7qca4R9gq55KRanPpsXI5nymfopjTX15YhmUPoYRlBtHci8nHc8iMai/lxKvR
HYqjQjBAMA4GA1UdDwEB/wQEAwIBhjAPBgNVHRMBAf8EBTADAQH/MB0GA1UdDgQW
BBSATNbrdP9JNqPV2Py1PsVq8JQdjDAKBggqhkjOPQQDAwNpADBmAjEA6ED/g94D
9J+uHXqnLrmvT/aDHQ4thQEd0dlq7A/Cr8deVl5c1RxYIigL9zC2L7F8AjEA8GE8
p/SgguMh1YQdc4acLa/KNJvxn7kjNuK8YAOdgLOaVsjh4rsUecrNIdSUtUlD
-----END CERTIFICATE-----
)EOF";

WiFiClientSecure secureClient;

// ─── PZEM SETUP ──────────────────────────────────────────────────────────
// Uses ESP32 hardware Serial2: RX=16, TX=17
PZEM004Tv30 pzem(Serial2, 16, 17);

// ─── STATE ───────────────────────────────────────────────────────────────
unsigned long lastReadTime = 0;
unsigned long lastPostTime = 0;

float voltage      = 0;
float current      = 0;
float activePower   = 0;
float activeEnergy  = 0;
float frequency     = 0;
float powerFactor   = 0;

// ════════════════════════════════════════════════════════════════════════
void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println("\n=== POWERSENSE PRO — Booting ===");

  connectWiFi();
  syncTime();

  secureClient.setCACert(SUPABASE_ROOT_CA);

  Serial.println("PZEM-004T initialized on Serial2 (RX=16, TX=17)");
  Serial.println("Setup complete. Starting readings...\n");
}

// ════════════════════════════════════════════════════════════════════════
void loop() {
  unsigned long now = millis();

  // Reconnect WiFi if dropped
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi disconnected. Reconnecting...");
    connectWiFi();
  }

  // Read sensor at READ_INTERVAL
  if (now - lastReadTime >= READ_INTERVAL) {
    lastReadTime = now;
    readPZEM();
  }

  // Post to Supabase at POST_INTERVAL
  if (now - lastPostTime >= POST_INTERVAL) {
    lastPostTime = now;
    postToSupabase();
  }
}

// ════════════════════════════════════════════════════════════════════════
void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  Serial.print("Connecting to WiFi");
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 30) {
    delay(500);
    Serial.print(".");
    attempts++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\nWiFi connected!");
    Serial.print("IP address: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("\nWiFi connection failed. Will retry in loop.");
  }
}

// ════════════════════════════════════════════════════════════════════════
// TLS certificate validation checks the cert's notBefore/notAfter dates
// against the ESP32's clock, so without a synced clock every HTTPS request
// would fail (or tempt a "just use setInsecure()" workaround that reopens
// the door to MITM). Must run once, after Wi-Fi connects, before any POST.
void syncTime() {
  Serial.print("Syncing time via NTP");
  configTime(0, 0, "pool.ntp.org", "time.nist.gov");

  time_t now = time(nullptr);
  int attempts = 0;
  while (now < 8 * 3600 * 2 && attempts < 30) {   // wait for a plausible epoch time
    delay(500);
    Serial.print(".");
    now = time(nullptr);
    attempts++;
  }
  Serial.println();

  if (now < 8 * 3600 * 2) {
    Serial.println("⚠ Time sync failed — HTTPS certificate checks may fail until it succeeds.");
  } else {
    Serial.printf("Time synced: %s", ctime(&now));
  }
}

// ════════════════════════════════════════════════════════════════════════
void readPZEM() {
  voltage     = pzem.voltage();
  current     = pzem.current();
  activePower = pzem.power();
  activeEnergy = pzem.energy();
  frequency   = pzem.frequency();
  powerFactor = pzem.pf();

  // PZEM returns NaN if not connected / no reading yet
  if (isnan(voltage))     { Serial.println("Error reading voltage");     voltage = 0; }
  if (isnan(current))     { Serial.println("Error reading current");     current = 0; }
  if (isnan(activePower)) { Serial.println("Error reading power");       activePower = 0; }
  if (isnan(activeEnergy)){ Serial.println("Error reading energy");      activeEnergy = 0; }
  if (isnan(frequency))   { Serial.println("Error reading frequency");   frequency = 0; }
  if (isnan(powerFactor)) { Serial.println("Error reading power factor");powerFactor = 0; }

  Serial.println("─────────────────────────────");
  Serial.printf("Voltage:      %.2f V\n", voltage);
  Serial.printf("Current:      %.3f A\n", current);
  Serial.printf("Active Power: %.2f W\n", activePower);
  Serial.printf("Active Energy:%.4f kWh\n", activeEnergy);
  Serial.printf("Frequency:    %.2f Hz\n", frequency);
  Serial.printf("Power Factor: %.3f\n", powerFactor);
}

// ════════════════════════════════════════════════════════════════════════
void postToSupabase() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("Skipping POST — WiFi not connected");
    return;
  }

  HTTPClient http;
  String url = String(SUPABASE_URL) + "/rest/v1/" + String(TABLE_NAME);

  // begin(client, url) — routes the request through secureClient, which is
  // pinned to Supabase's root CA, so a spoofed/self-signed cert (the
  // hallmark of a MITM proxy) makes the handshake fail instead of silently
  // succeeding.
  http.begin(secureClient, url);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("apikey", SUPABASE_ANON_KEY);
  http.addHeader("Authorization", "Bearer " + String(SUPABASE_ANON_KEY));
  http.addHeader("Prefer", "return=minimal");  // faster — don't return inserted row

  // Build JSON payload
  StaticJsonDocument<256> doc;
  doc["voltage"]       = round(voltage * 1000) / 1000.0;
  doc["current"]       = round(current * 10000) / 10000.0;
  doc["active_power"]  = round(activePower * 1000) / 1000.0;
  doc["active_energy"] = round(activeEnergy * 10000) / 10000.0;
  doc["frequency"]     = round(frequency * 1000) / 1000.0;
  doc["power_factor"]  = round(powerFactor * 10000) / 10000.0;
  doc["device_id"]     = DEVICE_ID;

  String payload;
  serializeJson(doc, payload);

  Serial.println("Posting to Supabase...");
  Serial.println(payload);

  int httpCode = http.POST(payload);

  if (httpCode > 0) {
    Serial.printf("HTTP Response: %d\n", httpCode);
    if (httpCode == 201 || httpCode == 200) {
      Serial.println("✓ Data sent successfully");
    } else {
      String response = http.getString();
      Serial.println("Response body: " + response);
    }
  } else {
    Serial.printf("✗ POST failed, error: %s\n", http.errorToString(httpCode).c_str());
  }

  http.end();
  Serial.println("─────────────────────────────\n");
}
