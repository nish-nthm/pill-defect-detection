#include <Servo.h>

const int SERVO_PIN = 4;
const int ON_ANGLE = 60;
const int OFF_ANGLE = 0;

Servo myServo;

void setup() {
  Serial.begin(9600);
  myServo.attach(SERVO_PIN);
  myServo.write(OFF_ANGLE);
}

void loop() {
  if (Serial.available() > 0) {
    char signal = Serial.read();

    if (signal == '1') {
      myServo.write(ON_ANGLE);
      delay(3000);
      myServo.write(OFF_ANGLE);
          }
  }
}