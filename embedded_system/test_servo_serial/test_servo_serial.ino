// ==============================================================================
// TEST PERGERAKAN SERVO GATE (GRADE A, GRADE B, CRACK) VIA SERIAL MONITOR
// ==============================================================================
// Tujuan:
//   Menguji & mengkalibrasi sudut Servo 1 (Kiri, GPIO 13) dan Servo 2 (Kanan, GPIO 14)
//   untuk 3 kategori sortir (Grade A, Grade B, Crack/Reject) lewat Serial Monitor.
//
// Serial Monitor: 115200 baud (Newline / Both NL & CR)
//
// Perintah Serial Monitor:
//   a  (atau 1)     -> Posisi GRADE A
//   b  (atau 2)     -> Posisi GRADE B
//   c  (atau r / 3) -> Posisi CRACK / REJECT
//   0  (atau reset) -> Posisi DEFAULT / NETRAL (terbuka tengah)
//   s1 <0-180>      -> Gerakkan Servo 1 (Kiri) manual, contoh: s1 90
//   s2 <0-180>      -> Gerakkan Servo 2 (Kanan) manual, contoh: s2 45
//   set <s1> <s2>   -> Gerakkan Servo 1 & 2 sekaligus, contoh: set 0 120
//   m on / m off    -> Opsional: nyalakan/matikan motor konveyor untuk uji jatuh telur
//   info / help     -> Tampilkan daftar perintah & sudut saat ini
// ==============================================================================

#include <ESP32Servo.h>

// --- PIN DEFINISI (SAMA DENGAN esp32_devkit.ino) ---
const int pinServo1 = 13;   // Servo Gate 1 (Kiri)
const int pinServo2 = 14;   // Servo Gate 2 (Kanan)

// Opsional pin motor konveyor (default OFF saat startup)
const int pinENA = 16;
const int pinIN1 = 17;
const int pinIN2 = 18;
const int MOTOR_SPEED_PWM = 200;

// --- PRESET SUDUT SERVO PER GRADE (SILAKAN SESUAIKAN HASIL KALIBRASI) ---
const int SERVO1_DEFAULT = 20;
const int SERVO2_DEFAULT = 20;

const int SERVO1_GRADE_A = 0;     // Grade A (Jalur 1)
const int SERVO2_GRADE_A = 0;

const int SERVO1_GRADE_B = 20;    // Grade B (Jalur 2)
const int SERVO2_GRADE_B = 20;

const int SERVO1_CRACK   = 50;   // Crack / Reject (Jalur 3)
const int SERVO2_CRACK   = 50;

Servo servo1;
Servo servo2;

int currentS1 = SERVO1_DEFAULT;
int currentS2 = SERVO2_DEFAULT;

void setServos(int s1, int s2, const char* label) {
  currentS1 = constrain(s1, 0, 180);
  currentS2 = constrain(s2, 0, 180);
  servo1.write(currentS1);
  servo2.write(currentS2);
  Serial.printf("[SERVO] %-14s -> Servo1(Kiri)=%d deg | Servo2(Kanan)=%d deg\n",
                label, currentS1, currentS2);
}

void motorMaju() {
  digitalWrite(pinIN1, HIGH);
  digitalWrite(pinIN2, LOW);
  analogWrite(pinENA, MOTOR_SPEED_PWM);
  Serial.println("[KONVEYOR] ON (Berjalan)");
}

void motorStop() {
  digitalWrite(pinIN1, LOW);
  digitalWrite(pinIN2, LOW);
  analogWrite(pinENA, 0);
  Serial.println("[KONVEYOR] OFF (Berhenti)");
}

void printHelp() {
  Serial.println("\n==================================================");
  Serial.println("  TEST SERVO SORTIR TELUR (SERIAL MONITOR)");
  Serial.println("==================================================");
  Serial.println("Perintah Grade:");
  Serial.printf("  a / 1       -> GRADE A       (S1=%d, S2=%d)\n", SERVO1_GRADE_A, SERVO2_GRADE_A);
  Serial.printf("  b / 2       -> GRADE B       (S1=%d, S2=%d)\n", SERVO1_GRADE_B, SERVO2_GRADE_B);
  Serial.printf("  c / r / 3   -> CRACK/REJECT  (S1=%d, S2=%d)\n", SERVO1_CRACK, SERVO2_CRACK);
  Serial.printf("  0 / reset   -> DEFAULT       (S1=%d, S2=%d)\n", SERVO1_DEFAULT, SERVO2_DEFAULT);
  Serial.println("\nKalibrasi Sudut Manual:");
  Serial.println("  s1 <0-180>  -> Set Servo 1 (Kiri), cth: s1 90");
  Serial.println("  s2 <0-180>  -> Set Servo 2 (Kanan), cth: s2 45");
  Serial.println("  set <s1> <s2> -> Set keduanya, cth: set 0 110");
  Serial.println("\nLainnya:");
  Serial.println("  m on / m off -> Nyalakan / Matikan konveyor");
  Serial.println("  info / help  -> Tampilkan status & menu ini");
  Serial.printf("\n[STATUS] Servo1=%d deg | Servo2=%d deg\n", currentS1, currentS2);
  Serial.println("==================================================\n");
}

void setup() {
  Serial.begin(115200);
  delay(500);

  // Matikan motor saat awal (pakai digitalWrite agar tidak bentrok timer LEDC dengan servo)
  pinMode(pinENA, OUTPUT);
  pinMode(pinIN1, OUTPUT);
  pinMode(pinIN2, OUTPUT);
  digitalWrite(pinIN1, LOW);
  digitalWrite(pinIN2, LOW);
  digitalWrite(pinENA, LOW);

  // Inisialisasi Servo (alokasikan timer PWM khusus untuk servo)
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);
  servo1.setPeriodHertz(50);
  servo2.setPeriodHertz(50);
  servo1.attach(pinServo1, 500, 2400);
  servo2.attach(pinServo2, 500, 2400);

  setServos(SERVO1_DEFAULT, SERVO2_DEFAULT, "DEFAULT");
  printHelp();
}

void loop() {
  if (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    cmd.toLowerCase();

    if (cmd.length() == 0) return;

    if (cmd == "a" || cmd == "1" || cmd == "grade a") {
      setServos(SERVO1_GRADE_A, SERVO2_GRADE_A, "GRADE A");
    }
    else if (cmd == "b" || cmd == "2" || cmd == "grade b") {
      setServos(SERVO1_GRADE_B, SERVO2_GRADE_B, "GRADE B");
    }
    else if (cmd == "c" || cmd == "r" || cmd == "3" || cmd == "crack" || cmd == "reject") {
      setServos(SERVO1_CRACK, SERVO2_CRACK, "CRACK / REJECT");
    }
    else if (cmd == "0" || cmd == "reset" || cmd == "default") {
      setServos(SERVO1_DEFAULT, SERVO2_DEFAULT, "DEFAULT");
    }
    else if (cmd.startsWith("s1 ")) {
      int angle = cmd.substring(3).toInt();
      setServos(angle, currentS2, "MANUAL S1");
    }
    else if (cmd.startsWith("s2 ")) {
      int angle = cmd.substring(3).toInt();
      setServos(currentS1, angle, "MANUAL S2");
    }
    else if (cmd.startsWith("set ")) {
      String rest = cmd.substring(4);
      rest.trim();
      int sp = rest.indexOf(' ');
      if (sp > 0) {
        int a1 = rest.substring(0, sp).toInt();
        int a2 = rest.substring(sp + 1).toInt();
        setServos(a1, a2, "MANUAL BOTH");
      } else {
        Serial.println("[ERROR] Format salah. Contoh: set 0 120");
      }
    }
    else if (cmd == "m on") {
      motorMaju();
    }
    else if (cmd == "m off") {
      motorStop();
    }
    else if (cmd == "info" || cmd == "help") {
      printHelp();
    }
    else {
      Serial.printf("[ERROR] Perintah tidak dikenal: '%s'. Ketik 'help' untuk daftar perintah.\n", cmd.c_str());
    }
  }

  delay(10);
}
