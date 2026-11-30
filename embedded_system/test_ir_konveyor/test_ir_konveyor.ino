// ==============================================================================
// TEST SENSOR IR + KONVEYOR (ISOLATED HARDWARE TEST)
// ==============================================================================
// Tujuan:
//   1. Menjalankan motor konveyor secara normal.
//   2. Membaca sensor IR E18-D80NK pada GPIO 32 (Active-LOW + INPUT_PULLUP).
//   3. Jika telur terdeteksi melintas (LOW), tunggu delay 1 detik (1000 ms),
//      lalu hentikan konveyor.
//   4. Setelah berhenti 3 detik (untuk cek posisi telur), konveyor jalan lagi
//      dan menunggu sensor IR kembali HIGH (clear) sebelum deteksi berikutnya.
//
// Serial Monitor: 115200 baud
// ==============================================================================

// --- PIN DEFINISI (SAMA DENGAN esp32_devkit.ino) ---
const int pinENA = 16;   // PWM Kecepatan Motor L298N
const int pinIN1 = 17;   // Arah Motor 1
const int pinIN2 = 18;   // Arah Motor 2
const int pinIR  = 32;   // Sensor E18-D80NK (LOW = objek terdeteksi, HIGH = kosong)

// --- PENGATURAN KECEPATAN & DELAY ---
const int           MOTOR_SPEED_PWM       = 200;   // Kecepatan konveyor (0 - 255)
const unsigned long IR_DEBOUNCE_MS        = 50;    // Filter noise sensor IR (ms)
const unsigned long DELAY_SEBELUM_STOP_MS = 1200;  // Delay ~1 detik sebelum konveyor berhenti
const unsigned long DURASI_STOP_MS        = 3000;  // Lama konveyor berhenti (ms) sebelum jalan lagi

// --- HELPER MOTOR ---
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

void setup() {
  Serial.begin(115200);
  delay(500);

  pinMode(pinENA, OUTPUT);
  pinMode(pinIN1, OUTPUT);
  pinMode(pinIN2, OUTPUT);
  pinMode(pinIR, INPUT_PULLUP); // E18-D80NK NPN Open-Collector (Active-LOW)

  Serial.println("\n==========================================");
  Serial.println("  TEST SENSOR IR + DELAY STOP KONVEYOR");
  Serial.println("==========================================");
  Serial.printf("Pin IR  : GPIO %d (LOW = Terdeteksi, HIGH = Kosong)\n", pinIR);
  Serial.printf("Motor   : ENA=%d, IN1=%d, IN2=%d, PWM=%d\n", pinENA, pinIN1, pinIN2, MOTOR_SPEED_PWM);
  Serial.printf("Delay   : %lu ms sebelum konveyor STOP\n\n", DELAY_SEBELUM_STOP_MS);

  Serial.println("[KONVEYOR] Mulai berjalan...");
  motorMaju();
}

void loop() {
  // Baca sensor IR (Active-LOW: LOW berarti ada telur melintas)
  if (digitalRead(pinIR) == LOW) {
    // Debounce singkat untuk memastikan bukan noise
    delay(IR_DEBOUNCE_MS);
    if (digitalRead(pinIR) == LOW) {
      Serial.println("[IR] Telur TERDETEKSI! Menunggu delay 1 detik (1000 ms)...");

      // Tetap jalankan konveyor selama 1 detik agar telur bergeser ke titik berhenti
      delay(DELAY_SEBELUM_STOP_MS);

      // Hentikan konveyor
      motorStop();
      Serial.println("[KONVEYOR] STOP! (Silakan cek posisi telur)");

      // Tahan berhenti selama DURASI_STOP_MS agar mudah diamati
      delay(DURASI_STOP_MS);

      // Jalankan konveyor kembali
      Serial.println("[KONVEYOR] Jalan kembali...");
      motorMaju();

      // Tunggu sampai telur benar-benar meninggalkan sensor IR (kembali HIGH)
      // agar 1 telur tidak terdeteksi berkali-kali
      while (digitalRead(pinIR) == LOW) {
        delay(20);
      }
      Serial.println("[IR] Sensor kembali HIGH (kosong). Siap mendeteksi telur berikutnya.\n");
    }
  }

  delay(10);
}
