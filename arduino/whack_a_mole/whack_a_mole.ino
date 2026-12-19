/*
  5-BUTTON WHACK-A-MOLE V4
  Arduino UNO R3 + Raspberry Pi 5

  LEDs: D2, D3, D4, D5, D6
  Buttons: D8, D9, D10, D11, D12

  Button wiring: NO -> input, COM -> GND
  LED wiring: Output -> 470ohm -> LED(+) -> GND

  Serial (9600 baud), one command per line:
    START           2.5 s limit per round (level 2)
    START,<1-5>     limit 3.0 / 2.5 / 2.0 / 1.6 / 1.3 s
    ABORT           stop now, LEDs off, back to idle
    PING
  Output: READY,SEND_START / GAME_START / CONFIG,<level>,<limit_ms>,<rounds> / ROUND,<n>,<target>
          RESULT,<n>,<target>,<pressed>,CORRECT|WRONG|MISS,<reaction_ms|-1> / EARLY,<n>,<pressed>,<ms>
          WARN,... / SUMMARY,<correct>,<wrong>,<miss>,<early>,<mean_ms|NA> / GAME_OVER / ABORTED
          BUSY,GAME_RUNNING / ERROR,... / PONG
  The Raspberry Pi (temi_pi/arduino.py) relays a game to the server. Upload: arduino/README.md
*/

#include <stdlib.h>
#include <string.h>

const byte N = 5;

const byte ledPins[N] = {2, 3, 4, 5, 6};
const byte buttonPins[N] = {8, 9, 10, 11, 12};

const byte TOTAL_ROUNDS = 10;

const unsigned long LEVEL_LIMITS[5] = {3000, 2500, 2000, 1600, 1300};
const byte DEFAULT_LEVEL = 2;
const unsigned long RELEASE_STABLE = 300;
const unsigned long RELEASE_TIMEOUT = 8000;
const unsigned long DEBOUNCE = 35;
const unsigned long MIN_REACTION = 100;

enum State {
  IDLE,
  WAIT_RELEASE,
  GAP,
  LED_ON,
  BETWEEN
};

State state = IDLE;

byte roundNum = 0;
byte target = 0;
unsigned long timeLimit = LEVEL_LIMITS[DEFAULT_LEVEL - 1];

byte correctCount = 0;
byte wrongCount = 0;
byte missCount = 0;

unsigned int earlyCount = 0;
unsigned long reactionSum = 0;

unsigned long stateAt = 0;
unsigned long releaseAt = 0;
unsigned long cueAt = 0;
unsigned long gapTime = 0;
unsigned long lastReportAt = 0;

byte previousMask = 0;
unsigned long maskChangedAt = 0;

bool ignoreUntilRelease = false;
bool multiReported = false;

char command[20];
byte commandLength = 0;


// 모든 LED 끄기
void allLedsOff() {
  for (byte i = 0; i < N; i++) {
    digitalWrite(ledPins[i], LOW);
  }
}


// 눌린 버튼들을 비트마스크로 읽기
byte readButtons() {
  byte mask = 0;

  for (byte i = 0; i < N; i++) {
    if (digitalRead(buttonPins[i]) == LOW) {
      mask |= (1 << i);
    }
  }

  return mask;
}


// 한 버튼만 눌렸는지 확인
bool singleButton(byte mask) {
  return mask != 0 && (mask & (mask - 1)) == 0;
}


// 비트마스크를 버튼 번호로 변환
byte getButtonNumber(byte mask) {
  for (byte i = 0; i < N; i++) {
    if (mask == (1 << i)) {
      return i + 1;
    }
  }

  return 0;
}


// 모든 버튼이 해제될 때까지 대기
void waitRelease() {
  state = WAIT_RELEASE;
  stateAt = millis();
  releaseAt = 0;
  lastReportAt = stateAt;
}


// 게임 시작 (level 1~5, 범위 밖이면 기본 난이도)
void startGame(byte level) {
  if (level < 1 || level > 5) {
    level = DEFAULT_LEVEL;
  }
  timeLimit = LEVEL_LIMITS[level - 1];
  roundNum = 0;

  correctCount = 0;
  wrongCount = 0;
  missCount = 0;
  earlyCount = 0;
  reactionSum = 0;

  allLedsOff();

  Serial.println(F("GAME_START"));
  Serial.print(F("CONFIG,"));
  Serial.print(level);
  Serial.print(',');
  Serial.print(timeLimit);
  Serial.print(',');
  Serial.println(TOTAL_ROUNDS);
  waitRelease();
}


// 진행 중인 게임 중단
void abortGame() {
  allLedsOff();
  state = IDLE;
  Serial.println(F("ABORTED"));
}


// 라운드 결과 출력
void finishRound(
  byte pressed,
  const char* result,
  long reaction
) {
  allLedsOff();

  Serial.print(F("RESULT,"));
  Serial.print(roundNum);
  Serial.print(',');
  Serial.print(target + 1);
  Serial.print(',');
  Serial.print(pressed);
  Serial.print(',');
  Serial.print(result);
  Serial.print(',');
  Serial.println(reaction);

  state = BETWEEN;
  stateAt = millis();
}


// 게임 결과 요약
void finishGame() {
  allLedsOff();

  Serial.print(F("SUMMARY,"));
  Serial.print(correctCount);
  Serial.print(',');
  Serial.print(wrongCount);
  Serial.print(',');
  Serial.print(missCount);
  Serial.print(',');
  Serial.print(earlyCount);
  Serial.print(',');

  if (correctCount > 0) {
    Serial.println(reactionSum / correctCount);
  } else {
    Serial.println(F("NA"));
  }

  Serial.println(F("GAME_OVER"));
  state = IDLE;
}


// 시리얼 명령 처리
void handleCommand() {
  if (strcmp(command, "START") == 0 || strncmp(command, "START,", 6) == 0) {
    if (state == IDLE) {
      byte level = command[5] == ',' ? (byte)atoi(command + 6) : DEFAULT_LEVEL;
      startGame(level);
    } else {
      Serial.println(F("BUSY,GAME_RUNNING"));
    }
  }
  else if (strcmp(command, "ABORT") == 0) {
    abortGame();
  }
  else if (strcmp(command, "PING") == 0) {
    Serial.println(F("PONG"));
  }
  else if (commandLength > 0) {
    Serial.println(F("ERROR,UNKNOWN_COMMAND"));
  }
}


// 시리얼 명령 수신
void readCommands() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();

    if (c == '\r') continue;

    if (c == '\n') {
      command[commandLength] = '\0';
      handleCommand();
      commandLength = 0;
    }

    else if (commandLength < sizeof(command) - 1) {
      command[commandLength++] = c;
    }

    else {
      commandLength = 0;
    }
  }
}


// 초기 설정
void setup() {
  Serial.begin(9600);

  for (byte i = 0; i < N; i++) {
    pinMode(ledPins[i], OUTPUT);
    pinMode(buttonPins[i], INPUT_PULLUP);
  }

  allLedsOff();
  randomSeed(analogRead(A0));

  Serial.println(F("READY,SEND_START"));
}


// 메인 루프
void loop() {
  readCommands();

  unsigned long now = millis();
  byte mask = readButtons();

  switch (state) {

    case IDLE:
      break;


    case WAIT_RELEASE:

      if (mask == 0) {
        if (releaseAt == 0) {
          releaseAt = now;
        }

        if (now - releaseAt >= RELEASE_STABLE) {
          gapTime = random(200, 500);
          state = GAP;
          stateAt = now;
        }
      } else {
        releaseAt = 0;
      }

      if (now - lastReportAt >= 1000) {
        Serial.print(F("WAIT_RELEASE,MASK,"));
        Serial.println(mask);
        lastReportAt = now;
      }

      if (now - stateAt >= RELEASE_TIMEOUT) {
        allLedsOff();
        Serial.println(F("ERROR,UNSTABLE_BUTTON_INPUT"));
        state = IDLE;
      }

      break;


    case GAP:

      if (mask != 0) {
        Serial.print(F("WARN,PRE_CUE_INPUT_MASK,"));
        Serial.println(mask);
        waitRelease();
      }

      else if (now - stateAt >= gapTime) {
        roundNum++;
        target = random(0, N);

        Serial.print(F("ROUND,"));
        Serial.print(roundNum);
        Serial.print(',');
        Serial.println(target + 1);

        allLedsOff();
        digitalWrite(ledPins[target], HIGH);

        cueAt = millis();
        previousMask = 0;
        maskChangedAt = cueAt;

        ignoreUntilRelease = false;
        multiReported = false;

        state = LED_ON;
      }

      break;


    case LED_ON:

      if (mask != previousMask) {
        previousMask = mask;
        maskChangedAt = now;
        multiReported = false;
      }

      if (now - cueAt >= timeLimit) {
        missCount++;
        finishRound(0, "MISS", -1);
        break;
      }

      if (now - maskChangedAt < DEBOUNCE) {
        break;
      }

      if (mask == 0) {
        ignoreUntilRelease = false;
        break;
      }

      if (!singleButton(mask)) {
        ignoreUntilRelease = true;

        if (!multiReported) {
          Serial.print(F("WARN,MULTI_BUTTON_MASK,"));
          Serial.println(mask);
          multiReported = true;
        }
        break;
      }

      if (ignoreUntilRelease) break;

      {
        unsigned long reaction = maskChangedAt - cueAt;
        byte pressed = getButtonNumber(mask);

        if (reaction < MIN_REACTION) {
          earlyCount++;
          ignoreUntilRelease = true;

          Serial.print(F("EARLY,"));
          Serial.print(roundNum);
          Serial.print(',');
          Serial.print(pressed);
          Serial.print(',');
          Serial.println(reaction);

          break;
        }

        if (pressed == target + 1) {
          correctCount++;
          reactionSum += reaction;

          finishRound(
            pressed,
            "CORRECT",
            reaction
          );
        }

        else {
          wrongCount++;

          finishRound(
            pressed,
            "WRONG",
            reaction
          );
        }
      }

      break;


    case BETWEEN:

      if (now - stateAt >= 100) {
        if (roundNum >= TOTAL_ROUNDS) {
          finishGame();
        } else {
          waitRelease();
        }
      }

      break;
  }
}
