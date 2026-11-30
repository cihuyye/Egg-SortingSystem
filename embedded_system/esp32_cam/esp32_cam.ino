// ==============================================================================
// EGGSORT-AI — ESP32-CAM AUTO-CAPTURE (CONVEYOR SIGNAL -> AI -> FIREBASE SYNC)
// ==============================================================================
// Alur End-to-End Otomatis Penuh:
//   1. ESP32-CAM boot -> WiFi -> ambil config flask_api_ip dari Firebase &
//      daftarkan IP ESP32-CAM ke /sorter/config, lalu aktifkan HTTP server (/capture, /led, /status).
//   2. Loop: Polling Firebase /sorter/status setiap 300ms (sinyal konveyor dari ESP32 DevKit).
//   3. Ketika konveyor berhenti (IR DevKit deteksi telur -> status == "READY_TO_CAPTURE"):
//      a. Ubah /sorter/status -> "PROCESSING"
//      b. Tangkap 1 frame JPEG segar dari sensor OV2640
//      c. Stream multipart/form-data POST ke Flask API:
//         POST /api/v1/predict?sync_firebase=1&compact=1
//      d. Flask menganalisis AI (OpenCV Geometri + YOLOv8-seg + SNI + Gemini LLM),
//         lalu Flask langsung memperbarui Firebase /sorter (grade, status="DONE",
//         stats, last_image, latest_result, history) untuk ESP32 DevKit & Web Dashboard!
//      e. Jika Flask tidak terjangkau / Firebase di Flask offline, ESP32-CAM melakukan
//         fallback PATCH ke /sorter agar DevKit & servo tidak macet.
// ==============================================================================

#include "esp_camera.h"
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include "esp_http_server.h"
#include "soc/soc.h"           // Untuk disable brownout detector
#include "soc/rtc_cntl_reg.h"  // Register brownout

// ==============================================================================
// KONFIGURASI WIFI, FIREBASE & FLASK SERVER
// ==============================================================================
const char* ssid          = "Kontrakan";
const char* password      = "kosongdelapanlima";
const char* firebaseHost  = "https://eggsort-ai-default-rtdb.asia-southeast1.firebasedatabase.app";

// IP Fallback komputer yang menjalankan app_flask.py (akan di-override otomatis dari Firebase /sorter/config)
String flaskHost = "192.168.1.7";
int    flaskPort = 8000;

// Interval polling sinyal konveyor berhenti (/sorter/status) dalam ms
const unsigned long FIREBASE_POLL_INTERVAL = 300;

// Pin & Konfigurasi PWM Flash LED onboard AI-Thinker ESP32-CAM (GPIO 4)
#define FLASH_LED_PIN     4
#define LED_PWM_CHANNEL   2     // Channel terpisah dari kamera (channel 0)
#define LED_PWM_FREQ      5000  // Frekuensi 5 kHz (anti-flicker di kamera)
#define LED_PWM_RES       4     // Resolusi 8-bit (0 - 255)

// Pinout untuk AI-Thinker ESP32-CAM
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

httpd_handle_t camera_httpd = NULL;
WiFiClientSecure fbClient;

const int AUTO_FLASH_PWM = 22; // Flash seimbang ~8.5% agar terang merata tanpa silau/overexposure (22 dari 255)

bool ledState = false;
int ledBrightness = AUTO_FLASH_PWM; // Default 20% (51 dari 255)
unsigned long lastFirebasePollMs = 0;
volatile bool isProcessingCapture = false; // Guard kamera agar tidak bentrok dengan HTTP /capture

// Penerangan utama ruang kamera dibantu Flash LED onboard 20% tiap pengambilan frame.
void setFlashPWM(int duty) {
  duty = constrain(duty, 0, 255);
  ledcWrite(FLASH_LED_PIN, duty);
}

// Helper bersama: nyalakan flash (jika aktif), buang 2 frame buffer lama,
// tangkap 1 frame JPEG terbaru, lalu kembalikan flash ke kondisi awal.
camera_fb_t* captureFrameWithFlash(bool useFlash, int flashDuty) {
  if (useFlash) {
    setFlashPWM(flashDuty);
    delay(120); // Jeda agar pencahayaan & eksposur OV2640 stabil
  }

  for (int i = 0; i < 2; i++) {
    camera_fb_t* old = esp_camera_fb_get();
    if (old) {
      esp_camera_fb_return(old);
    }
  }
  delay(30);

  camera_fb_t* fb = esp_camera_fb_get();

  // Matikan kembali flash setelah capture (kecuali mode LED manual sedang ON)
  setFlashPWM(ledState ? ledBrightness : 0);
  return fb;
}

// ==============================================================================
// HALAMAN STATUS SEDERHANA (READ-ONLY MONITOR)
// ==============================================================================
static const char PROGMEM index_html[] = R"rawliteral(
<html>
  <head>
    <title>ESP32-CAM EggSort-AI (Auto Mode)</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
      body { text-align: center; background-color: #121212; color: white; font-family: sans-serif; margin-top: 30px;}
      img { width: 100%; max-width: 400px; border: 2px solid #4CAF50; border-radius: 8px; background: #1e1e1e; min-height: 240px;}
      .info { max-width: 400px; margin: 15px auto; background: #1e1e1e; padding: 15px; border-radius: 8px; color: #94a3b8; font-size: 14px; }
      button { padding: 12px 20px; font-size: 15px; cursor: pointer; border-radius: 6px; border: none; color: white; font-weight: bold; background: #2196F3; }
    </style>
  </head>
  <body>
    <h2>ESP32-CAM EggSort-AI (Mode Otomatis)</h2>
    <img id="photo" src="/capture"><br>
    <div class="info">
      <p><strong>Mode: OTOMATIS PENUH</strong></p>
      <p>Kamera memantau sinyal konveyor berhenti dari Firebase (<code>READY_TO_CAPTURE</code>), memotret frame, dan langsung mengirim ke server AI Flask.</p>
    </div>
    <button onclick="fetch('/led?toggle=1')">Toggle Flash Onboard</button>
  </body>
</html>
)rawliteral";

static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, index_html, strlen(index_html));
}

// ==============================================================================
// ENDPOINT: /capture — Stream Preview / Snapshot Awal Dashboard
// ==============================================================================
static esp_err_t capture_handler(httpd_req_t *req) {
  if (isProcessingCapture) {
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  camera_fb_t * fb = NULL;
  esp_err_t res = ESP_OK;

  // Secara default setiap /capture menyalakan flash 20% (kecuali ?flash=0)
  bool useFlash = true;
  char query[64];
  if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK) {
    char param[8];
    if (httpd_query_key_value(query, "flash", param, sizeof(param)) == ESP_OK) {
      if (strcmp(param, "0") == 0) {
        useFlash = ledState;
      }
    }
  }

  int targetDuty = ledState ? ledBrightness : AUTO_FLASH_PWM;
  fb = captureFrameWithFlash(useFlash, targetDuty);

  if (!fb) {
    Serial.println("[CAM] Gagal mengambil frame JPEG!");
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store, no-cache, must-revalidate, max-age=0");
  res = httpd_resp_set_type(req, "image/jpeg");
  if (res == ESP_OK) {
    res = httpd_resp_send(req, (const char *)fb->buf, fb->len);
  }
  esp_camera_fb_return(fb);
  return res;
}

// ==============================================================================
// ENDPOINT: /led — Kontrol Flash LED Onboard
// ==============================================================================
static esp_err_t led_handler(httpd_req_t *req) {
  char buf[64];
  size_t buf_len = sizeof(buf);

  if (httpd_req_get_url_query_str(req, buf, buf_len) == ESP_OK) {
    char param[16];
    if (httpd_query_key_value(buf, "brightness", param, sizeof(param)) == ESP_OK) {
      ledBrightness = constrain(atoi(param), 0, 255);
      Serial.printf("[CAM] Kecerahan Flash onboard: %d/255\n", ledBrightness);
    }
    if (httpd_query_key_value(buf, "status", param, sizeof(param)) == ESP_OK) {
      ledState = (strcmp(param, "1") == 0);
    } else if (httpd_query_key_value(buf, "toggle", param, sizeof(param)) == ESP_OK) {
      ledState = !ledState;
    }
  } else {
    ledState = !ledState;
  }

  setFlashPWM(ledState ? ledBrightness : 0);
  Serial.printf("[CAM] Flash LED onboard: %s (PWM: %d)\n", ledState ? "ON" : "OFF", ledBrightness);

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_type(req, "application/json");
  char resp[96];
  snprintf(resp, sizeof(resp), "{\"led\": %s, \"brightness\": %d}", ledState ? "true" : "false", ledBrightness);
  return httpd_resp_send(req, resp, strlen(resp));
}

// ==============================================================================
// ENDPOINT: /status — Status Kesehatan Kamera
// ==============================================================================
static esp_err_t status_handler(httpd_req_t *req) {
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_type(req, "application/json");
  char resp[280];
  snprintf(
    resp,
    sizeof(resp),
    "{\"status\":\"online\",\"mode\":\"auto_capture\",\"ip\":\"%s\",\"flask\":\"%s:%d\",\"rssi\":%d,\"led\":%s,\"brightness\":%d,\"framesize\":\"VGA_640x480\",\"processing\":%s}",
    WiFi.localIP().toString().c_str(),
    flaskHost.c_str(),
    flaskPort,
    WiFi.RSSI(),
    ledState ? "true" : "false",
    ledBrightness,
    isProcessingCapture ? "true" : "false"
  );
  return httpd_resp_send(req, resp, strlen(resp));
}

// ==============================================================================
// HELPER FIREBASE RTDB REST
// ==============================================================================
String cleanJsonString(String raw) {
  raw.trim();
  if (raw.length() >= 2 && raw.startsWith("\"") && raw.endsWith("\"")) {
    raw = raw.substring(1, raw.length() - 1);
  }
  return raw;
}

bool firebaseGetRaw(const char* path, String& outBody) {
  if (WiFi.status() != WL_CONNECTED) return false;
  HTTPClient http;
  String url = String(firebaseHost) + String(path) + ".json";
  if (!http.begin(fbClient, url)) return false;
  http.setTimeout(3500);
  int code = http.GET();
  if (code >= 200 && code < 300) {
    outBody = http.getString();
    http.end();
    return true;
  }
  http.end();
  return false;
}

bool firebasePatch(const char* path, const String& jsonPayload) {
  if (WiFi.status() != WL_CONNECTED) return false;
  HTTPClient http;
  String url = String(firebaseHost) + String(path) + ".json";
  if (!http.begin(fbClient, url)) return false;
  http.setTimeout(3500);
  http.addHeader("Content-Type", "application/json");
  int code = http.PATCH(jsonPayload);
  http.end();
  return (code >= 200 && code < 300);
}

String extractJsonValue(const String& json, const String& key) {
  String searchKey = "\"" + key + "\"";
  int keyIdx = json.indexOf(searchKey);
  if (keyIdx < 0) return "";

  int colonIdx = json.indexOf(':', keyIdx + searchKey.length());
  if (colonIdx < 0) return "";

  int valStart = colonIdx + 1;
  while (valStart < (int)json.length() && (json.charAt(valStart) == ' ' || json.charAt(valStart) == '\t')) {
    valStart++;
  }
  if (valStart >= (int)json.length()) return "";

  if (json.charAt(valStart) == '"') {
    int valEnd = json.indexOf('"', valStart + 1);
    if (valEnd < 0) return "";
    return json.substring(valStart + 1, valEnd);
  } else {
    int valEnd = valStart;
    while (valEnd < (int)json.length() && json.charAt(valEnd) != ',' && json.charAt(valEnd) != '}' && json.charAt(valEnd) != '\r' && json.charAt(valEnd) != '\n') {
      valEnd++;
    }
    String val = json.substring(valStart, valEnd);
    val.trim();
    return val;
  }
}

void syncConfigWithFirebase() {
  if (WiFi.status() != WL_CONNECTED) return;

  // 1. Daftarkan IP ESP32-CAM ke Firebase
  String camPayload = "{\"esp32_cam_ip\":\"http://" + WiFi.localIP().toString() + "\"}";
  bool patched = firebasePatch("/sorter/config", camPayload);
  Serial.printf("[CAM] Sinkronisasi IP ke Firebase (/sorter/config): %s (%s)\n",
                camPayload.c_str(), patched ? "OK" : "GAGAL");

  // 2. Ambil IP & Port server Flask aktif dari Firebase (auto-discovery LAN)
  String ipRaw;
  if (firebaseGetRaw("/sorter/config/flask_api_ip", ipRaw)) {
    String detectedIp = cleanJsonString(ipRaw);
    if (detectedIp.length() >= 7 && detectedIp != "null" && detectedIp != "127.0.0.1") {
      flaskHost = detectedIp;
      Serial.printf("[CAM] Flask IP terdeteksi dari Firebase: %s\n", flaskHost.c_str());
    }
  }

  String portRaw;
  if (firebaseGetRaw("/sorter/config/flask_api_port", portRaw)) {
    int parsedPort = cleanJsonString(portRaw).toInt();
    if (parsedPort > 0 && parsedPort <= 65535) {
      flaskPort = parsedPort;
    }
  }
}

String mapGradeCodeToSorter(const String& gradeCode, const String& isEggVal) {
  if (isEggVal == "false" || gradeCode == "NOT_EGG") return "NOT_EGG";
  if (gradeCode == "MUTU_I" || gradeCode == "GRADE_A") return "GRADE_A";
  if (gradeCode == "MUTU_II" || gradeCode == "GRADE_B") return "GRADE_B";
  return "REJECT";
}

// ==============================================================================
// STREAM MULTIPART JPEG LANGSUNG KE FLASK API (HEMAT RAM, TANPA MALLOC BESAR)
// ==============================================================================
bool postFrameToFlask(camera_fb_t* fb, int& outHttpCode, String& outBody) {
  outHttpCode = -1;
  outBody = "";
  if (!fb) return false;

  WiFiClient client;
  if (!client.connect(flaskHost.c_str(), flaskPort)) {
    // Coba refresh IP Flask dari Firebase barangkali IP laptop berubah oleh DHCP
    Serial.printf("[AUTO] Gagal connect ke Flask %s:%d, cek update IP dari Firebase...\n",
                  flaskHost.c_str(), flaskPort);
    syncConfigWithFirebase();
    if (!client.connect(flaskHost.c_str(), flaskPort)) {
      Serial.printf("[AUTO] ❌ Tetap gagal connect ke Flask %s:%d\n", flaskHost.c_str(), flaskPort);
      return false;
    }
  }

  String boundary = "----ESP32CamBoundary" + String(millis());
  String bodyStart = "--" + boundary + "\r\n";
  bodyStart += "Content-Disposition: form-data; name=\"files\"; filename=\"esp32_egg.jpg\"\r\n";
  bodyStart += "Content-Type: image/jpeg\r\n\r\n";
  String bodyEnd = "\r\n--" + boundary + "--\r\n";

  size_t totalLen = bodyStart.length() + fb->len + bodyEnd.length();

  // Kirim HTTP/1.0 POST ke Flask dengan parameter sync_firebase=1 & compact=1
  // agar Flask langsung memproses AI dan memperbarui Firebase /sorter + Web Dashboard!
  client.print("POST /api/v1/predict?sync_firebase=1&compact=1 HTTP/1.0\r\n");
  client.print("Host: " + flaskHost + ":" + String(flaskPort) + "\r\n");
  client.print("Content-Type: multipart/form-data; boundary=" + boundary + "\r\n");
  client.print("Content-Length: " + String(totalLen) + "\r\n");
  client.print("Connection: close\r\n\r\n");

  // Header multipart
  client.print(bodyStart);

  // Kirim bytes JPEG secara bertahap per 1024 byte (nol alokasi buffer tambahan!)
  const size_t CHUNK_SIZE = 1024;
  size_t offset = 0;
  while (offset < fb->len) {
    size_t toSend = min(CHUNK_SIZE, fb->len - offset);
    size_t written = client.write(fb->buf + offset, toSend);
    if (written == 0) {
      Serial.println("[AUTO] ❌ Koneksi terputus saat mengirim JPEG ke Flask!");
      client.stop();
      return false;
    }
    offset += written;
  }

  // Penutup multipart
  client.print(bodyEnd);

  // Tunggu respons dari Flask (maksimal 18 detik untuk inferensi YOLOv8 + OpenCV + LLM)
  unsigned long waitStart = millis();
  while (!client.available() && client.connected() && (millis() - waitStart < 18000)) {
    delay(15);
  }

  if (!client.available()) {
    Serial.println("[AUTO] ❌ Timeout menunggu respons Flask API!");
    client.stop();
    return false;
  }

  // Baca HTTP status line (cth: HTTP/1.1 200 OK)
  String statusLine = client.readStringUntil('\n');
  statusLine.trim();
  int sp1 = statusLine.indexOf(' ');
  if (sp1 > 0) {
    outHttpCode = statusLine.substring(sp1 + 1).toInt();
  }

  // Lewati HTTP headers sampai baris kosong
  while (client.connected() || client.available()) {
    String headerLine = client.readStringUntil('\n');
    if (headerLine == "\r" || headerLine.length() == 0) {
      break;
    }
  }

  // Baca compact JSON response body (dibatasi maks 2048 byte agar RAM aman)
  unsigned long readStart = millis();
  while ((client.connected() || client.available()) && (millis() - readStart < 3000)) {
    while (client.available() && outBody.length() < 2048) {
      outBody += (char)client.read();
    }
    if (!client.available()) {
      delay(10);
    }
  }

  client.stop();
  return true;
}

// ==============================================================================
// PIPELINE UTAMA: Sinyal Konveyor Berhenti -> Auto-Capture -> Analisis AI Flask
// ==============================================================================
void pollFirebaseAndAutoCapture() {
  if (isProcessingCapture) return;
  if (WiFi.status() != WL_CONNECTED) return;

  unsigned long now = millis();
  if (now - lastFirebasePollMs < FIREBASE_POLL_INTERVAL) return;
  lastFirebasePollMs = now;

  // 1. Cek sinyal konveyor berhenti di Firebase (/sorter/status)
  String statusRaw;
  if (!firebaseGetRaw("/sorter/status", statusRaw)) return;
  String statusVal = cleanJsonString(statusRaw);

  if (statusVal != "READY_TO_CAPTURE") return;

  // === KONVEYOR BERHENTI: JALANKAN CAPTURE + AI OTOMATIS ===
  isProcessingCapture = true;
  Serial.println("\n[AUTO] ══════════════════════════════════════════════════");
  Serial.println("[AUTO] Sinyal konveyor STOP diterima (READY_TO_CAPTURE)!");

  // Kunci status menjadi PROCESSING agar tidak terjadi trigger ganda
  firebasePatch("/sorter", "{\"status\":\"PROCESSING\"}");

  // 2. Nyalakan Flash LED 20% lalu ambil frame JPEG terbaru dari kamera OV2640
  Serial.printf("[AUTO] Menyalakan Flash LED 20%% (PWM %d/255) & mengambil frame OV2640...\n", AUTO_FLASH_PWM);
  camera_fb_t* fb = captureFrameWithFlash(true, AUTO_FLASH_PWM);
  if (!fb) {
    Serial.println("[AUTO] ❌ Gagal mengambil frame JPEG! Kembalikan ke READY_TO_CAPTURE.");
    firebasePatch("/sorter", "{\"status\":\"READY_TO_CAPTURE\"}");
    isProcessingCapture = false;
    return;
  }

  Serial.printf("[AUTO] ✓ Frame tertangkap: %u bytes (%dx%d)\n", fb->len, fb->width, fb->height);
  Serial.printf("[AUTO] Mengirim frame ke AI Flask: http://%s:%d/api/v1/predict?sync_firebase=1&compact=1\n",
                flaskHost.c_str(), flaskPort);

  // 3. Kirim JPEG ke Flask AI (dan Flask otomatis menyinkronkan hasil ke Firebase + Web!)
  unsigned long tStart = millis();
  int httpCode = -1;
  String flaskBody = "";
  bool postSent = postFrameToFlask(fb, httpCode, flaskBody);

  // Segera bebaskan frame buffer kamera setelah pengiriman selesai
  esp_camera_fb_return(fb);
  fb = NULL;

  unsigned long durationMs = millis() - tStart;

  if (!postSent || httpCode < 200 || httpCode >= 300) {
    Serial.printf("[AUTO] ❌ Gagal memproses di Flask (HTTP %d, %lums)\n", httpCode, durationMs);
    firebasePatch("/sorter", "{\"grade\":\"REJECT\",\"status\":\"DONE\"}");
    Serial.println("[AUTO] Fallback -> Grade=REJECT, Status=DONE agar konveyor lanjut.");
    Serial.println("[AUTO] ══════════════════════════════════════════════════\n");
    isProcessingCapture = false;
    return;
  }

  Serial.printf("[AUTO] ✓ AI Flask selesai (HTTP %d, %lums): %s\n",
                httpCode, durationMs, flaskBody.c_str());

  // 4. Verifikasi apakah Flask sudah menyinkronkan Firebase (/sorter/status = DONE & /latest_result)
  String syncedVal = extractJsonValue(flaskBody, "firebase_synced");
  if (syncedVal == "true") {
    Serial.println("[AUTO] ✓ Web Dashboard & DevKit tersinkronisasi penuh via Flask -> Firebase DONE!");
  } else {
    // Fallback jika Firebase di Flask sedang offline
    String sorterGrade = extractJsonValue(flaskBody, "sorter_grade");
    if (sorterGrade.length() == 0) {
      String gradeCode = extractJsonValue(flaskBody, "grade_code");
      String isEggVal  = extractJsonValue(flaskBody, "is_egg");
      sorterGrade = mapGradeCodeToSorter(gradeCode, isEggVal);
    }
    String fallbackPayload = "{\"grade\":\"" + sorterGrade + "\",\"status\":\"DONE\"}";
    firebasePatch("/sorter", fallbackPayload);
    Serial.printf("[AUTO] Fallback sync ESP32 -> Firebase: %s\n", fallbackPayload.c_str());
  }

  Serial.println("[AUTO] ══════════════════════════════════════════════════\n");
  isProcessingCapture = false;
}

// ==============================================================================
// HTTP SERVER (UNTUK LIVE PREVIEW & KONTROL FLASH DARI DASHBOARD)
// ==============================================================================
void startCameraServer() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.max_uri_handlers = 8;

  httpd_uri_t index_uri   = { .uri = "/",        .method = HTTP_GET, .handler = index_handler,   .user_ctx = NULL };
  httpd_uri_t capture_uri = { .uri = "/capture", .method = HTTP_GET, .handler = capture_handler, .user_ctx = NULL };
  httpd_uri_t led_uri     = { .uri = "/led",     .method = HTTP_GET, .handler = led_handler,     .user_ctx = NULL };
  httpd_uri_t status_uri  = { .uri = "/status",  .method = HTTP_GET, .handler = status_handler,  .user_ctx = NULL };

  if (httpd_start(&camera_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(camera_httpd, &index_uri);
    httpd_register_uri_handler(camera_httpd, &capture_uri);
    httpd_register_uri_handler(camera_httpd, &led_uri);
    httpd_register_uri_handler(camera_httpd, &status_uri);
  }
}

// ==============================================================================
// SETUP
// ==============================================================================
void setup() {
  Serial.begin(115200);

  // Nonaktifkan brownout detector agar tidak reboot saat WiFi tarik arus puncak
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);

  // Inisialisasi PWM Flash LED onboard
  ledcAttachChannel(FLASH_LED_PIN, LED_PWM_FREQ, LED_PWM_RES, LED_PWM_CHANNEL);
  setFlashPWM(0);

  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;

  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size   = FRAMESIZE_SXGA; // 1280x1024 (HD Plus, aspek rasio 5:4 ideal untuk telur di konveyor)
  config.jpeg_quality = 8;              // Kualitas lebih tinggi (kompresi sangat rendah, detail kontur cangkang maksimal)
  config.fb_count     = 2;              // 2 frame buffer di PSRAM agar capture mulus & tidak lag

  if (esp_camera_init(&config) != ESP_OK) {
    Serial.println("[CAM] Kamera gagal inisialisasi!");
    return;
  }

  // --- KALIBRASI SENSOR OV2640 (NATURAL & ANTI-SILAU / TIDAK OVEREXPOSURE) ---
  sensor_t * s = esp_camera_sensor_get();
  if (s != NULL) {
    s->set_brightness(s, 0);     // Normal (0), jangan dinaikkan agar tidak memutihkan telur
    s->set_contrast(s, 1);       // Kontras sedikit dinaikkan agar batas cangkang tegas
    s->set_saturation(s, 1);     // Saturasi +1 (warna telur lebih hidup & hangat tanpa distorsi)
    s->set_whitebal(s, 1);       // Auto White Balance ON
    s->set_awb_gain(s, 1);       // AWB Gain ON
    s->set_wb_mode(s, 0);        // Auto WB
    s->set_exposure_ctrl(s, 1);  // Auto Exposure ON
    s->set_aec2(s, 0);           // Matikan AEC2 DSP agar tidak memaksakan booster cahaya berlebih
    s->set_ae_level(s, -1);      // Turunkan target Auto Exposure (-1) agar objek putih/terang tidak blown-out
    s->set_gain_ctrl(s, 1);      // Auto Gain ON
    s->set_gainceiling(s, (gainceiling_t)2); // Batasi gain maksimal 4x agar tidak silau & noise berkurang
    s->set_bpc(s, 1);            // Black Pixel Correction ON
    s->set_wpc(s, 1);            // White Pixel Correction ON
    s->set_raw_gma(s, 1);        // Gamma Correction ON
    s->set_lenc(s, 1);           // Lens Correction ON
    Serial.println("[CAM] Kalibrasi sensor OV2640: Flash 4%, Ae-level -1, Saturation +1, Gain ceiling limit");
  }

  fbClient.setInsecure();

  WiFi.begin(ssid, password);
  WiFi.setSleep(false);
  Serial.print("[CAM] Menghubungkan WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();

  startCameraServer();
  syncConfigWithFirebase();

  Serial.println("================================================");
  Serial.println("  ESP32-CAM AUTO-CAPTURE READY (EGGSORT-AI)");
  Serial.printf("  IP Kamera : http://%s\n", WiFi.localIP().toString().c_str());
  Serial.printf("  Flask AI  : http://%s:%d/api/v1/predict\n", flaskHost.c_str(), flaskPort);
  Serial.printf("  Firebase  : %s\n", firebaseHost);
  Serial.printf("  Polling   : setiap %lu ms (menunggu READY_TO_CAPTURE)\n", FIREBASE_POLL_INTERVAL);
  Serial.println("================================================");
}

// ==============================================================================
// LOOP — Pantau Sinyal Konveyor Berhenti & Auto-Capture
// ==============================================================================
void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.print("[WIFI] Terputus, menyambung ulang");
    WiFi.disconnect();
    WiFi.begin(ssid, password);
    unsigned long wifiStart = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - wifiStart < 10000) {
      delay(300);
      Serial.print(".");
    }
    if (WiFi.status() == WL_CONNECTED) {
      Serial.println("\n[WIFI] Tersambung kembali!");
      syncConfigWithFirebase();
    } else {
      Serial.println("\n[WIFI] Gagal reconnect. Coba lagi...");
      delay(2000);
      return;
    }
  }

  pollFirebaseAndAutoCapture();
  delay(10);
}
