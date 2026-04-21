#include <Wire.h>
#include <Adafruit_VL53L0X.h>
#include <Servo.h>

// --- Pin Definitions ---
#define IR_PIN      2
#define SERVO_PIN   6
#define IN1         8
#define IN2         9
#define ENA         10

// --- Thresholds (mm) ---
#define SURFACE_BUFFER   40   // ignore readings at/above this (conveyor surface noise)
#define SIZE_THRESHOLD   25   // below = large, above = small

// --- Servo Positions ---
#define POS_SMALL    60    // degrees — adjust to hit small bin
#define POS_LARGE    120   // degrees — adjust to hit large bin
#define POS_NEUTRAL  90    // resting position between sorts

// --- Motor Speed ---
#define MOTOR_SPEED  180   // 0-255, adjust to match belt speed

// --- Conveyor stop duration before restart (ms) ---
#define STOP_DURATION_MS  5000

Adafruit_VL53L0X lox;
Servo sortServo;

// --- Function Prototypes ---
void startMotor();
void stopMotor();
int getAverageDistance(int samples);

// =====================
void setup() {
  Serial.begin(9600);

  // Motor
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  pinMode(ENA, OUTPUT);

  // IR Sensor
  pinMode(IR_PIN, INPUT);

  // Servo
  sortServo.attach(SERVO_PIN);
  sortServo.write(POS_NEUTRAL);

  // VL53L0X
  Wire.begin();
  if (!lox.begin()) {
    Serial.println("ERROR: VL53L0X not found! Check wiring on pins 20/21.");
    while (1);
  }

  // Start conveyor
  startMotor();

  Serial.println("=== Size Sorting System Ready ===");
  Serial.println("Sensor height: ~45mm | Buffer: 40mm | Threshold: 25mm");
  Serial.println("==================================");
}

// =====================
void loop() {

  // IR sensor goes LOW when object is detected
  if (digitalRead(IR_PIN) == LOW) {

    // Stop conveyor and record when we stopped
    stopMotor();
    unsigned long stopTime = millis();
    Serial.println(">> Object detected — conveyor stopped");

    delay(150); // brief wait for object to settle under distance sensor

    int distance = getAverageDistance(5); // average of 5 readings

    Serial.print("Averaged Distance: ");
    Serial.print(distance);
    Serial.println(" mm");

    // Ignore surface noise or no valid object
    if (distance >= SURFACE_BUFFER) {
      Serial.println(">> Surface noise / no valid object. Ignoring.");
    } else {
      // Sort based on size
      if (distance < SIZE_THRESHOLD) {
        Serial.println(">> LARGE object detected");
        sortServo.write(POS_LARGE);
      } else {
        Serial.println(">> SMALL object detected");
        sortServo.write(POS_SMALL);
      }

      delay(1000);                    // hold position while object moves into bin
      sortServo.write(POS_NEUTRAL);   // return to neutral
      delay(500);                     // settle before next detection
    }

    // Wait until 5 seconds have elapsed since stopping, then restart
    unsigned long elapsed = millis() - stopTime;
    if (elapsed < STOP_DURATION_MS) {
      delay(STOP_DURATION_MS - elapsed);
    }

    startMotor();
    Serial.println(">> Conveyor restarted — waiting for next object");
  }
}

// =====================
// Take multiple readings and return average
// Filters out single noisy spikes
int getAverageDistance(int samples) {
  long total = 0;
  int valid = 0;

  for (int i = 0; i < samples; i++) {
    VL53L0X_RangingMeasurementData_t measure;
    lox.rangingTest(&measure, false);

    if (measure.RangeStatus != 4) { // 4 = out of range / invalid
      total += measure.RangeMilliMeter;
      valid++;
    }
    delay(20);
  }

  if (valid == 0) return 999; // no valid reading — treat as no object
  return (int)(total / valid);
}

// =====================
// Run conveyor motor continuously
void startMotor() {
  analogWrite(ENA, MOTOR_SPEED);
  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);
}

// =====================
// Stop conveyor motor
void stopMotor() {
  analogWrite(ENA, 0);
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, LOW);
}
