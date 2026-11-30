// ==============================================================================
// EGGSORT-AI — ESP32 DEVKIT CONTROLLER (STATE MACHINE + FIREBASE + SERVO LATCH)
// ==============================================================================
// Alur End-to-End:
// 1. Setup: Servo1 & Servo2 posisi awal, /sorter/status="IDLE", Konveyor ON.
// 2. Konveyor Berjalan (IDLE): Menunggu Sensor IR mendeteksi telur (LOW = objek terdeteksi).
// 3. Delay Kalibrasi Posisi: Tunggu telur tepat di tengah FOV kamera -> Motor STOP,
//    set /sorter/grade="NONE", /sorter/status="READY_TO_CAPTURE".
// 4. Tunggu AI: Polling Firebase sampai /sorter/status == "DONE".
// 5. Eksekusi Servo (LATCH): Gerakkan Servo 1 & 2 sesuai /sorter/grade,
//    dan TAHAN posisi servo tersebut sampai ada grade telur berikutnya yang DONE.
// 6. Penjatuhan Telur: Motor Konveyor ON kembali -> tunggu sensor IR LOW lagi (clear) ->
//    reset /sorter/status="IDLE" -> kembali ke langkah 2.
//
// CATATAN SENSOR IR E18-D80NK:
//   - Output tipe NPN Open-Collector (Active-LOW)
//   - LOW  = Objek TERDETEKSI (transistor conduct, pin ditarik ke GND)
//   - HIGH = Tidak ada objek (pull-up internal ESP32 menarik ke VCC)
//   - Gunakan pinMode(pinIR, INPUT_PULLUP)
// ==============================================================================

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <ESP32Servo.h>

// --- KONFIGURASI WIFI & FIREBASE RTDB ---
const char* WIFI_SSID     = "Kontrakan";
const char* WIFI_PASSWORD = "kosongdelapanlima";
const char* FIREBASE_HOST = "https://eggsort-ai-default-rtdb.asia-southeast1.firebasedatabase.app";
const char* FIREBASE_AUTH = ""; // Kosong jika RTDB rules public read/write

// --- PIN DEFINISI (SESUAI HARDWARE) ---
const int pinENA    = 16;   // PWM Kecepatan Motor L298N
const int pinIN1    = 17;   // Arah Motor 1
const int pinIN2    = 18;   // Arah Motor 2

const int pinServo1 = 13;   // Servo Gate 1
const int pinServo2 = 14;   // Servo Gate 2

// Sensor IR di alat ini: HIGH = objek terdeteksi (LED mati), LOW = kosong (LED hidup)
// Berbeda dari E18-D80NK standar. Sudah diverifikasi via Serial Monitor.
const int pinIR     = 32;   // Sensor IR (HIGH = objek terdeteksi, LOW = kosong)

// --- KALIBRASI KECEPATAN, TIMING & SUDUT SERVO ---
const int            MOTOR_SPEED_PWM       = 200;    // Kecepatan konveyor (0–255)
const unsigned long  IR_DEBOUNCE_MS        = 15;     // Filter noise cepat (15 ms agar telur cepat tidak terlewat)
const unsigned long  DELAY_SEBELUM_STOP_MS = 900;    // Delay setelah IR deteksi sebelum konveyor STOP
const unsigned long  POLL_INTERVAL_MS      = 300;    // Interval polling Firebase saat menunggu AI
const unsigned long  CONTROL_POLL_INTERVAL_MS = 2000; // Interval polling tombol Toggle ON/OFF (2 detik agar IR tidak sering terblokir HTTPS)
const unsigned long  AI_WAIT_TIMEOUT_MS    = 20000;  // Timeout total menunggu AI & ESP32-CAM (ms)
const unsigned long  SERVO_SETTLE_MS       = 400;    // Jeda mekanik servo ke sudut target
const unsigned long  EJECT_CONVEYOR_MS     = 2000;   // Durasi konveyor mendorong telur ke jalur sortir
const unsigned long  IR_CLEAR_TIMEOUT_MS   = 6000;   // Timeout maksimal menunggu sensor IR kembali HIGH (clear)
const int            FB_MAX_FAIL_BEFORE_IDLE = 20;   // Jumlah gagal Firebase berturut-turut sebelum kembali IDLE

// --- SUDUT SERVO PER GRADE ---
// (Sesuaikan dengan konstruksi mekanik jalur sortir Anda)
const int SERVO1_DEFAULT = 20;
const int SERVO2_DEFAULT = 20;

const int SERVO1_GRADE_A = 0;     // Grade A (Jalur 1)
const int SERVO2_GRADE_A = 0;

const int SERVO1_GRADE_B = 20;    // Grade B (Jalur 2)
const int SERVO2_GRADE_B = 20;

const int SERVO1_CRACK   = 50;   // Crack / Reject (Jalur 3)
const int SERVO2_CRACK   = 50;

// --- STATE MACHINE ---
Servo servo1;
Servo servo2;

enum SorterState {
  STATE_IDLE_CONVEYOR,
  STATE_WAIT_AI_DONE,
  STATE_EJECT_EGG
};

SorterState   currentState      = STATE_IDLE_CONVEYOR;
bool          systemActive      = false; // Dikontrol oleh Toggle ON/OFF di Dashboard Web (/sorter/system_active)
int           latchedServo1     = SERVO1_DEFAULT;
int           latchedServo2     = SERVO2_DEFAULT;
unsigned long waitAiStartMs     = 0;
unsigned long lastPollMs        = 0;
unsigned long lastControlPollMs = 0;
int           fbFailCount       = 0;   // Hitung berapa kali Firebase gagal dalam satu siklus
bool          fbEverSucceeded   = false; // Apakah Firebase pernah diakses sukses dalam siklus ini
int           lastIrPinState    = -1;    // Untuk log perubahan pin IR di Serial Monitor saat standby

// Hardware interrupt agar telur cepat tidak terlewat saat ESP32 sedang polling HTTPS Firebase
volatile bool          irRisingFlag = false;
volatile unsigned long irRisingMs   = 0;

void IRAM_ATTR onIrRisingISR() {
  if (!irRisingFlag) {
    irRisingFlag = true;
    irRisingMs   = millis();
  }
}

WiFiClientSecure fbClient;

// ==============================================================================
// HELPER KONTROL MOTOR & SERVO (DENGAN LATCH)
// ==============================================================================
void motorMaju() {
  digitalWrite(pinIN1, HIGH);
  digitalWrite(pinIN2, LOW);
  analogWrite(pinENA, MOTOR_SPEED_PWM);
}

void motorStop() {
  digitalWrite(pinIN1, LOW);
  digitalWrite(pinIN2, LOW);
  analogWrite(pinENA, 0);
}

void setServosLatch(int angle1, int angle2) {
  angle1 = constrain(angle1, 0, 180);
  angle2 = constrain(angle2, 0, 180);
  latchedServo1 = angle1;
  latchedServo2 = angle2;
  servo1.write(latchedServo1);
  servo2.write(latchedServo2);
  delay(SERVO_SETTLE_MS);
  Serial.printf("[SERVO LATCH] Servo1=%d deg, Servo2=%d deg (posisi ditahan)\n",
                latchedServo1, latchedServo2);
}

void applyServoByGrade(const String& grade) {
  String g = grade;
  g.toUpperCase();
  g.trim();

  if (g == "GRADE_A" || g == "MUTU_I" || g == "GRADE A") {
    Serial.println("[SORTIR] Grade A -> Jalur Grade A");
    setServosLatch(SERVO1_GRADE_A, SERVO2_GRADE_A);
  } else if (g == "GRADE_B" || g == "MUTU_II" || g == "GRADE B") {
    Serial.println("[SORTIR] Grade B -> Jalur Grade B");
    setServosLatch(SERVO1_GRADE_B, SERVO2_GRADE_B);
  } else if (g == "REJECT" || g == "MUTU_III" || g == "NOT_EGG") {
    Serial.printf("[SORTIR] %s -> Jalur Reject / Afkir\n", g.c_str());
    setServosLatch(SERVO1_CRACK, SERVO2_CRACK);
  } else {
    Serial.printf("[SORTIR] Grade '%s' tidak dikenal -> Pertahankan posisi latch (%d, %d)\n",
                  g.c_str(), latchedServo1, latchedServo2);
  }
}

// ==============================================================================
// HELPER FIREBASE RTDB REST API
// ==============================================================================
String buildFirebaseUrl(const char* path) {
  String url = String(FIREBASE_HOST) + String(path) + ".json";
  if (strlen(FIREBASE_AUTH) > 0) {
    url += "?auth=" + String(FIREBASE_AUTH);
  }
  return url;
}

bool firebasePatch(const char* path, const String& jsonPayload) {
  if (WiFi.status() != WL_CONNECTED) return false;
  HTTPClient http;
  if (!http.begin(fbClient, buildFirebaseUrl(path))) return false;
  http.setTimeout(4000);
  http.addHeader("Content-Type", "application/json");
  int code = http.PATCH(jsonPayload);
  http.end();
  if (code >= 200 && code < 300) return true;
  Serial.printf("[FIREBASE] PATCH %s gagal (HTTP %d)\n", path, code);
  return false;
}

// Mengembalikan: 1=sukses, 0=tidak ada koneksi/error jaringan, -1=HTTP error server
int firebaseGet(const char* path, String& outBody) {
  if (WiFi.status() != WL_CONNECTED) return 0;
  HTTPClient http;
  if (!http.begin(fbClient, buildFirebaseUrl(path))) return 0;
  http.setTimeout(4000);
  int code = http.GET();
  if (code >= 200 && code < 300) {
    outBody = http.getString();
    http.end();
    return 1;
  }
  http.end();
  if (code < 0) {
    // Kode negatif = error jaringan/koneksi (bukan error HTTP server)
    Serial.printf("[FIREBASE] GET %s gagal (jaringan: %d)\n", path, code);
    return 0;
  }
  Serial.printf("[FIREBASE] GET %s gagal (HTTP %d)\n", path, code);
  return -1;
}

String cleanJsonScalar(String raw) {
  raw.trim();
  if (raw.length() >= 2 && raw.startsWith("\"") && raw.endsWith("\"")) {
    raw = raw.substring(1, raw.length() - 1);
  }
  return raw;
}

bool fetchSystemActive(bool& outActive) {
  String raw;
  if (firebaseGet("/sorter/system_active", raw) != 1) {
    return false;
  }
  String val = cleanJsonScalar(raw);
  val.toLowerCase();
  outActive = (val == "true");
  return true;
}

void ensureWifiConnected() {
  if (WiFi.status() == WL_CONNECTED) return;
  Serial.print("[WIFI] Terputus, menyambung ulang");
  WiFi.disconnect();
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 10000) {
    delay(300);
    Serial.print(".");
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("[WIFI] Tersambung kembali!");
  }
}

// ==============================================================================
// INISIALISASI AWAL (SETUP)
// ==============================================================================
void setup() {
  Serial.begin(115200);

  // Motor L298N — matikan dengan digitalWrite agar tidak bentrok timer LEDC servo di setup
  pinMode(pinENA, OUTPUT);
  pinMode(pinIN1, OUTPUT);
  pinMode(pinIN2, OUTPUT);
  digitalWrite(pinIN1, LOW);
  digitalWrite(pinIN2, LOW);
  digitalWrite(pinENA, LOW);

  // Sensor IR E18-D80NK — INPUT_PULLUP agar terdefinisi HIGH saat kosong
  // LOW = objek terdeteksi (NPN open-collector active-low)
  pinMode(pinIR, INPUT_PULLUP);

  // Servo — alokasikan seluruh 4 timer LEDC lalu arahkan ke posisi awal sebelum motorMaju()
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);
  servo1.setPeriodHertz(50);
  servo2.setPeriodHertz(50);
  servo1.attach(pinServo1, 500, 2400);
  servo2.attach(pinServo2, 500, 2400);
  servo1.write(SERVO1_DEFAULT);
  servo2.write(SERVO2_DEFAULT);
  latchedServo1 = SERVO1_DEFAULT;
  latchedServo2 = SERVO2_DEFAULT;

  // Koneksi WiFi
  fbClient.setInsecure();
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  WiFi.setSleep(false);
  Serial.printf("[WIFI] Menghubungkan ke %s", WIFI_SSID);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.printf("\n[WIFI] Terhubung! IP DevKit: %s\n", WiFi.localIP().toString().c_str());

  // Set state awal di Firebase (sistem STANDBY/OFF saat baru dicolok ke listrik)
  firebasePatch("/sorter", "{\"status\":\"IDLE\",\"grade\":\"NONE\",\"system_active\":false}");

  // Pastikan konveyor MATI sampai Toggle ON diaktifkan dari Dashboard Web
  systemActive      = false;
  irRisingFlag      = false;
  lastControlPollMs = 0;
  currentState      = STATE_IDLE_CONVEYOR;
  motorStop();

  attachInterrupt(digitalPinToInterrupt(pinIR), onIrRisingISR, RISING);

  Serial.println("[SISTEM] Inisialisasi selesai. Status=IDLE, Konveyor STANDBY (menunggu Toggle ON di Dashboard).");
  Serial.println("[INFO] Sensor IR: HIGH=terdeteksi, LOW=kosong (Hardware Interrupt RISING aktif)");
}

// ==============================================================================
// STATE MACHINE LOOP (END-TO-END)
// ==============================================================================
void loop() {
  ensureWifiConnected();

  // ============================================================
  // STATE 1 — IDLE: Pantau Toggle ON/OFF dari Web, lalu tunggu deteksi IR
  // ============================================================
  if (currentState == STATE_IDLE_CONVEYOR) {
    unsigned long now = millis();
    if (lastControlPollMs == 0 || (now - lastControlPollMs >= CONTROL_POLL_INTERVAL_MS)) {
      lastControlPollMs = now;
      bool nextActive = systemActive;
      if (fetchSystemActive(nextActive) && nextActive != systemActive) {
        systemActive = nextActive;
        if (systemActive) {
          Serial.println("[SISTEM] Toggle ON dari Dashboard -> Konveyor BERJALAN!");
          motorMaju();
        } else {
          Serial.println("[SISTEM] Toggle OFF dari Dashboard -> Konveyor BERHENTI (Standby).");
          motorStop();
        }
      }
    }

    // Jika sistem belum dinyalakan dari toggle dashboard, konveyor tetap diam
    // (tetap pantau pin IR di Serial Monitor untuk membantu kalibrasi sensor)
    if (!systemActive) {
      irRisingFlag = false;
      int irNow = digitalRead(pinIR);
      if (irNow != lastIrPinState) {
        lastIrPinState = irNow;
        Serial.printf("[IR STANDBY] Pin %d = %s (%s)\n",
                      pinIR,
                      irNow == LOW ? "LOW" : "HIGH",
                      irNow == HIGH ? "TERDETEKSI" : "KOSONG");
      }
      delay(20);
      return;
    }

    // Baca sensor IR (Active-HIGH: HIGH berarti ada telur melintas, atau tertangkap interrupt saat polling)
    bool detectedNow = false;
    unsigned long elapsedSinceIr = 0;

    if (irRisingFlag) {
      elapsedSinceIr = millis() - irRisingMs;
      irRisingFlag = false;
      detectedNow = true;
    } else if (digitalRead(pinIR) == HIGH) {
      delay(IR_DEBOUNCE_MS);
      if (digitalRead(pinIR) == HIGH) {
        detectedNow = true;
      }
    }

    if (detectedNow) {
      Serial.printf("[IR] Telur TERDETEKSI! (elapsed=%lu ms) Menunggu sisa delay...\n", elapsedSinceIr);

      // Tetap jalankan konveyor hingga genap DELAY_SEBELUM_STOP_MS agar telur bergeser ke titik kamera
      if (elapsedSinceIr < DELAY_SEBELUM_STOP_MS) {
        delay(DELAY_SEBELUM_STOP_MS - elapsedSinceIr);
      }

      // Hentikan konveyor
      motorStop();
      Serial.println("[KONVEYOR] STOP! Kirim sinyal ke ESP32-CAM...");

      // Kirim sinyal konveyor berhenti ke Firebase: status = READY_TO_CAPTURE
      bool fbOk = firebasePatch("/sorter", "{\"grade\":\"NONE\",\"status\":\"READY_TO_CAPTURE\"}");
      if (fbOk) {
        Serial.println("[STATE] Konveyor STOP -> Firebase READY_TO_CAPTURE (tunggu capture ESP32-CAM)");
        waitAiStartMs    = millis();
        lastPollMs       = 0;
        fbFailCount      = 0;
        fbEverSucceeded  = false;
        currentState     = STATE_WAIT_AI_DONE;
      } else {
        // Firebase tidak dapat dijangkau: lanjutkan konveyor & tunggu IR clear
        Serial.println("[ERROR] Gagal set READY_TO_CAPTURE ke Firebase. Lanjut konveyor...");
        motorMaju();
        unsigned long irWaitStart = millis();
        while (digitalRead(pinIR) == HIGH && (millis() - irWaitStart < IR_CLEAR_TIMEOUT_MS)) {
          delay(20);
        }
        delay(200);
        irRisingFlag = false;
      }
    }
    delay(5);
  }

  // ============================================================
  // STATE 2 — TUNGGU AI: Polling /sorter/status == "DONE"
  // ============================================================
  else if (currentState == STATE_WAIT_AI_DONE) {
    unsigned long now = millis();

    // Guard timeout: jika AI tidak merespons dalam batas waktu
    if (now - waitAiStartMs > AI_WAIT_TIMEOUT_MS) {
      if (!fbEverSucceeded) {
        // Firebase tidak pernah bisa dihubungi dalam siklus ini
        // -> Kembalikan ke IDLE, JANGAN eject / gerakkan servo
        Serial.println("[TIMEOUT] Firebase tidak terjangkau sepanjang siklus. Kembali ke IDLE.");
        firebasePatch("/sorter", "{\"status\":\"IDLE\"}");
        if (systemActive) motorMaju(); else motorStop();
        currentState = STATE_IDLE_CONVEYOR;
      } else {
        // Firebase bisa dihubungi tapi AI Python tidak merespons tepat waktu
        Serial.println("[TIMEOUT] Backend AI tidak merespons. Perlakukan sebagai REJECT.");
        applyServoByGrade("REJECT");
        currentState = STATE_EJECT_EGG;
      }
      return;
    }

    // Polling setiap POLL_INTERVAL_MS
    if (now - lastPollMs >= POLL_INTERVAL_MS) {
      lastPollMs = now;
      String statusRaw;
      int fbResult = firebaseGet("/sorter/status", statusRaw);

      if (fbResult == 1) {
        // Sukses mendapatkan respons Firebase
        fbEverSucceeded = true;
        fbFailCount     = 0;
        String statusVal = cleanJsonScalar(statusRaw);

        if (statusVal == "DONE") {
          // Ambil grade dari Firebase
          String gradeRaw;
          String gradeVal = "REJECT";
          if (firebaseGet("/sorter/grade", gradeRaw) == 1) {
            gradeVal = cleanJsonScalar(gradeRaw);
          }
          Serial.printf("[FIREBASE] Status DONE! Grade = %s\n", gradeVal.c_str());

          applyServoByGrade(gradeVal);
          currentState = STATE_EJECT_EGG;

        } else if (statusVal == "PROCESSING") {
          Serial.println("[FIREBASE] Masih processing... menunggu.");
        } else if (statusVal == "READY_TO_CAPTURE") {
          Serial.println("[FIREBASE] Menunggu ESP32-CAM menerima sinyal stop & mengambil foto...");
        }

      } else if (fbResult == 0) {
        // Error jaringan (HTTP -1) — JANGAN hitung sebagai AI timeout
        // Hanya tambah counter, biarkan timeout timer berjalan normal
        fbFailCount++;
        Serial.printf("[FIREBASE] Jaringan error (%d/%d), menunggu...\n",
                      fbFailCount, FB_MAX_FAIL_BEFORE_IDLE);

        if (fbFailCount >= FB_MAX_FAIL_BEFORE_IDLE) {
          // Terlalu banyak gagal jaringan berturut-turut — kembali IDLE tanpa eject
          Serial.println("[FIREBASE] Terlalu banyak error jaringan. Kembali ke IDLE.");
          firebasePatch("/sorter", "{\"status\":\"IDLE\"}");
          if (systemActive) motorMaju(); else motorStop();
          currentState = STATE_IDLE_CONVEYOR;
          return;
        }
        // Tunggu lebih lama antar poll jika jaringan bermasalah
        delay(300);
      }
      // fbResult == -1 (HTTP error server) -> biarkan timer timeout bekerja
    }
    delay(15);
  }

  // ============================================================
  // STATE 3 — EJECT: Jatuhkan telur, lalu kembali IDLE
  // ============================================================
  else if (currentState == STATE_EJECT_EGG) {
    Serial.println("[EJECT] Konveyor ON — mendorong telur ke jalur sortir (servo latch tetap)...");
    motorMaju();

    // Tunggu durasi minimal agar telur meluncur masuk ke jalur servo
    delay(EJECT_CONVEYOR_MS);

    // Tunggu sensor IR kembali LOW (tidak ada objek) setelah telur lewat
    unsigned long irWaitStart = millis();
    while (digitalRead(pinIR) == HIGH && (millis() - irWaitStart < IR_CLEAR_TIMEOUT_MS)) {
      delay(50);
    }
    delay(200); // Margin aman anti-retrigger

    // Reset Firebase ke IDLE — servo TETAP di posisi latch terakhir
    firebasePatch("/sorter", "{\"status\":\"IDLE\"}");
    bool nextActive = systemActive;
    if (fetchSystemActive(nextActive)) {
      systemActive = nextActive;
    }
    if (!systemActive) {
      motorStop();
      Serial.println("[STATE] Siklus selesai & Toggle OFF -> Konveyor BERHENTI (Standby).");
    } else {
      Serial.println("[STATE] Siklus selesai. Status=IDLE. Menunggu telur berikutnya...");
    }
    lastControlPollMs = millis();
    irRisingFlag      = false;
    currentState      = STATE_IDLE_CONVEYOR;
  }
}
