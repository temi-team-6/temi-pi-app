# 버튼 패드(두더지 잡기) Arduino

`whack_a_mole/whack_a_mole.ino`는 Pi에 USB로 붙은 Arduino Uno에서 돈다. LED 5개(D2~D6), 버튼 5개(D8~D12, 눌리면 LOW). 한 판(10라운드)을 Arduino가 혼자 진행하고 반응 시간을 ms로 잰다. Pi(`temi_pi/arduino.py`)는 서버의 `game.start`를 `START,<난이도>`로 바꿔 보내고, 줄 단위 결과를 모아 `game.completed`(또는 `game.failed`)로 서버에 보낸다.

| Pi → Arduino | 뜻 |
|---|---|
| `START` / `START,<1~5>` | 게임 시작. 라운드 제한 시간 3.0 / 2.5 / 2.0 / 1.6 / 1.3초(`START`만 보내면 2.5초) |
| `ABORT` | 바로 멈추고 LED를 끈다. `ABORTED` |
| `PING` | `PONG` |

Arduino가 보내는 줄: `READY,SEND_START`(부팅), `GAME_START`, `CONFIG,<난이도>,<제한ms>,<라운드수>`, `ROUND,<n>,<불 켠 버튼>`, `RESULT,<n>,<목표>,<누른 버튼>,CORRECT|WRONG|MISS,<ms 또는 -1>`, `EARLY,<n>,<버튼>,<ms>`(100ms 안에 누름, 다시 기다림), `WARN,...`, `SUMMARY,<정답>,<오답>,<놓침>,<너무 빠름>,<평균ms|NA>`, `GAME_OVER`, `BUSY,GAME_RUNNING`, `ERROR,...`.

## 올리기

맥에서 컴파일하고 Pi에서 올린다(Pi에는 `avrdude`만 있으면 된다). 측정 프로그램이 포트를 쥐고 있으면 먼저 끈다.

```bash
arduino-cli compile --fqbn arduino:avr:uno --output-dir /tmp/whack_build arduino/whack_a_mole
scp /tmp/whack_build/whack_a_mole.ino.hex temi@<Pi>:/tmp/
# Pi에서
avrdude -p atmega328p -c arduino -P /dev/ttyACM0 -b 115200 -D -U flash:w:/tmp/whack_a_mole.ino.hex:i
```

포트를 열면 Uno가 리셋되므로 약 2.5초 뒤 `READY,SEND_START`가 온다.
