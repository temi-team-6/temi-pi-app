# temi-pi-app

Temi 위에 올리는 Raspberry Pi 5 프로그램. 이중과제 녹음·업로드(`temi_pi/speech.py`)는 서버 저장소의 `pi/speech_upload.py`(temi-app-server PR #10)를 가져와 붙인 것이다. 서버(`temi-app-server`)의 `/ws/device`에 Pi 기기로 붙어, 보행 검사 한 번(trial)을 카메라 포즈 추적으로 재고 결과를 보낸다. 이중과제 걷기는 ReSpeaker 마이크로 녹음해 서버에 올린다(받아 적기·채점은 서버). 메시지 형식은 서버 저장소의 `docs/protocol.md`를 따른다.

## 하는 일

| 서버 → Pi | Pi 동작 | Pi → 서버 |
|---|---|---|
| `trial.start` | 포즈 추론을 켜고 시작선 앞에 사람이 **한 명** 보일 때까지 기다린다. 이중과제면 녹음을 준비한다 | `trial.ready` (한 번) |
| `trial.go` | 측정을 시작한다. 이중과제면 녹음을 시작한다 | `trial.progress` (0.5초마다, 트윈 지도용) |
| (끝선 통과 또는 15초) | 추론을 끄고 결과를 만든다. 이중과제 녹음은 끝선 뒤 1초 더 받은 뒤 `POST /api/trials/{id}/speech`로 올린다 | `trial.completed` |
| `trial.abort` | 추론을 끄고 녹음을 버린다 | 없음 |
| `game.start` | USB로 붙은 Arduino 버튼 패드에 `START,<난이도>`를 보내고, 라운드 결과를 모은다(`temi_pi/arduino.py`, 스케치와 올리는 법은 `arduino/README.md`). 걷기 측정 중이면 그 측정은 버린다 | `game.completed {game_id, rt_ms[], correct[], raw}`. 놓친 라운드의 반응 시간은 제한 시간. 패드가 없거나, 5초 안에 시작하지 않거나, 오류·연결 끊김·180초 초과면 `game.failed {game_id, reason}` |
| `game.abort` | 패드에 `ABORT`를 보내고 결과를 버린다 | 없음 |
| (검사 중 참가자의 짧은 말) | `trial.*` 메시지가 온 뒤 2분 동안 마이크를 듣고, 소리 크기로 말 덩어리를 잘라(앞 0.3초 포함, 0.7초 조용하면 끝, 최대 8초) 백그라운드로 올린다. 이중과제 걸기를 녹음하는 동안은 멈춘다(마이크는 한 프로세스만 열 수 있다). `LISTEN=0`이면 끄다 | `POST /api/speech`(서버가 받아 적어 `speech.heard`로 처리, Temi 목소리는 서버가 걸러냄) |

- 연결: 25초마다 `ping`, 끊기면 1·2·4·5초 간격으로 다시 붙는다. 끊긴 동안 만든 `trial.completed`는 다시 붙으면 보낸다.
- **포즈 추론은 trial 하나가 진행되는 동안에만 돈다.** 카메라는 계속 열어 두어 노출이 맞은 상태를 유지한다. `trial.go`가 60초 안에 오지 않으면 추론을 끈다.

### 측정 방식

- 카메라 640x480 MJPG 30fps에서 가장 최근 프레임만 쓰고, 추론은 **초당 최대 10번**(`MAX_PROCESS_FPS`)이다. 모델은 FP16 NCNN `yolo11s-pose` 256x320이다. 예전 INT8 `yolo11n-pose`는 실제 검사 녹화(621프레임)에서 사람을 8%만 찾아(INT8 양자화 손실) 끝선 통과를 놓쳤다. 같은 녹화로 Pi 5에서 잰 값: n INT8 8%·22 ms, n FP16 80%·21 ms, **s FP16 82%·46 ms**, n FP16 480x640 82%·75 ms. 변환은 x86 PC의 torch 2.11에서 `YOLO("yolo11s-pose.pt").export(format="ncnn", imgsz=[256, 320], half=True)`(Pi의 torch 2.16에는 `torch.jit.trace`가 없어 변환이 안 된다).
- 시각은 카메라 드라이버가 준 **촬영 시각**을 쓴다(쓸 수 없으면 읽은 시각).
- 시작선·끝선은 **카메라 화면의 바닥 위에 그은 두 선**(`START_LINE`, `END_LINE`, 각각 두 점)이다. 선은 비스듬해도 되고 원근 때문에 평행하지 않아도 된다. 사람이 화면을 가로지르든 카메라 쪽으로 오가든 같은 방식으로 잰다.
- 기준점은 **걷는 방향으로 앞선 발목**("앞발이 선을 넘는 순간"). 발은 바닥에 닿아 있어 바닥에 그은 선과 바로 비교할 수 있다. 두 선까지의 거리로 진행 정도(시작선 0, 끝선 1)를 구하고, 진행 정도가 큰 발목을 쓴다. 발목이 안 보이면 사람 상자 아래 가운데를 쓰고, 어느 것을 썼는지 `raw.start_source`, `raw.end_source`에 남긴다. 선을 지난 시각은 앞뒤 두 프레임 사이를 보간해 구한다. 화면 높이의 `MIN_PERSON_HEIGHT`보다 작게 보이는 사람은 세지 않는다. 잴 사람은 크기로 고르지 않는다: 준비 때 시작선 앞(카메라 쪽)에서 선에 가장 가까운 사람을 잡고, 그 뒤로는 직전 프레임 위치에서 이어지는(한 프레임에 진행 정도 0.35 이내) 사람만 따라간다. 주변에 다른 사람이 있어도 된다. `max_persons`는 걷는 사람의 길을 막은 사람 수(옆으로 겹치고 깊이가 비슷한 사람)에 1을 더한 값이다.
- `trial.completed` 값

| 필드 | 뜻 |
|---|---|
| `speed_mps`, `duration_s` | `COURSE_M` / 시작선~끝선 통과 시간. 두 선을 다 못 지나면 `null` |
| `stopped` | 시작선을 지난 뒤 1초 동안 0.15m/s보다 느린 상태가 0.5초 넘게 이어짐 |
| `max_persons` | `trial.go` 뒤 한 화면의 최대 인원 |
| `min_confidence` | 측정 중 재는 사람의 골반·무릎·발목 신뢰도(좌우 중 큰 값) 가운데 가장 낮은 값의 최솟값. 한쪽 관절은 가려질 수 있어 좌우 중 큰 값을 쓴다 |
| `early_start` | `trial.ready` 뒤 `trial.go` 전에 시작선을 구간의 5% 넘게 지남 |
| `speech_upload` | 이중과제 녹음을 올림(서버가 받아 적을 때까지 판정을 기다림) |

## 설치 (Pi)

```bash
sudo apt install -y alsa-utils
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env    # PI_TOKEN, SERVER, 선 위치를 맞춘다
```

### Pi 접속

- 호스트명 `temiproject`(avahi). 같은 망에서 `ssh temi@temiproject.local`로 붙는다.
- 와이파이는 `eduroam`(EAP-TTLS/PAP, 학교 계정. 이 망에서 PEAP/MSCHAPv2는 안쪽 인증이 거절된다)이다. 학교 망은 기기끼리 서로 보이지 않아 `.local`이 안 될 수 있으므로, Pi가 1분마다 운영 서버에 알리는 IP로 `ssh temi@<IP>` 한다. IP는 트윈 상태판의 Pi 칩 또는 요양사 계정으로 `GET /api/devices`(`heartbeats.pi.ips`)에서 본다. cloud-init의 `network-config`가 NetworkManager에 반영되지 않아, 부팅마다 SD카드 부트 파티션의 `temi-boot.sh`(`temi-netstatus.service`가 실행)가 `nmcli`로 연결 설정을 만든다. 망을 바꾸려면 맥에서 이 파일을 고친다.
- 모니터 없이 연결 상태를 보려면: 부팅 3~4분 뒤 전원을 끄고 SD카드를 맥에 꼽아 부트 파티션의 `net-status.txt`(IP, 연결 상태, NetworkManager 로그)를 본다.

## 실행

```bash
.venv/bin/python -m temi_pi --check        # 카메라 한 장 + 포즈 한 번: 선 위치와 사람의 진행 정도를 출력하고 check.jpg에 선·발목을 그려 저장
.venv/bin/python -m temi_pi --mic-test 5   # 5초 녹음해 소리 크기 확인
.venv/bin/python -m temi_pi                # 서버에 붙어 동작
```

측정 프로그램이 도는 동안 카메라 화면은 브라우저로 본다: `http://<Pi IP>:8080/?token=<PI_TOKEN>`. 초록 시작선, 빨강 끝선, 측정 중이면 노랑 발목이 그려진다(평소 초당 5장, 측정 중 2장). 참가자가 찍히므로 토큰이 없으면 보이지 않는다. `PREVIEW_PORT`를 비우면 끈다.

`DEBUG_VIDEO=1`이면 검사마다 Pi가 추론한 프레임을 `recordings/<시각>_trial<번호>_<조건>.avi`로, 같은 프레임의 검출(사람 상자, 점수, 진행값, 발목)을 같은 이름의 `.jsonl`로 남긴다. 초록 상자는 측정에 쓰인 사람, 회색 상자는 `MIN_PERSON_HEIGHT`보다 작아 빠진 사람이다. 사람을 놓친 이유를 볼 때 쓴다. 최근 30개 검사분만 남긴다. 이때는 이중과제 녹음 원본도 `recordings/<시각>_trial<번호>_mic6ch.wav`로 남긴다(최근 10개).

이중과제 녹음은 ReSpeaker면 6채널로 받아, 칩이 가공한 0번 채널 대신 **원본 마이크 1~4번 평균**을 평균 크기 -20 dBFS로 맞춰 올린다. 걷는 사람은 마이크를 등지고 몇 m 멀어지며 말해서, 가공된 0번 채널은 키워도 받아 적히지 않았고(검사 160: 동물 0개), 원본 평균을 크기 맞춘 것은 다 받아 적혔다(5개).

### 선 자동 검출 (`LINE_DETECT=1`)

카메라가 Temi에 달려 있어 Temi가 서는 방향이 조금만 달라도 화면 속 선이 바닥 표시에서 벗어난다. 그래서 시작선과 끝선을 바닥에 청테이프로 붙이고, Pi가 그 테이프를 찾아 선을 정한다.

- 색(`TAPE_HSV_LOW`~`TAPE_HSV_HIGH`)으로 테이프 픽셀을 고르고, 길고 가로에 가까운 띠만 선으로 본다. 발에 가려 끊긴 조각은 한 선으로 합친다. 문틀(세로), 흩어진 점, 화면 위쪽(`FLOOR_TOP`)은 무시한다.
- `START_LINE`·`END_LINE`이 기준이다. 시작선은 기준 시작선에서 80px 안, 각도 10° 안의 띠 중 가장 큰 것이다(가장 아래 띠로 고르면 잠깐 청록색으로 보인 의자 모서리가 시작선이 됐다). 끝선은 기준 끝선을 시작선이 움직인 만큼 옮긴 자리의 위아래 20px 띠 안에서만 찾는다. 멀리 있는 테이프는 색이 날아가 회색으로 보여서, 띠 안에서는 색과 상관없이 바닥보다 뚜렷하게 어두운 직선(블랙햇 30 이상, 타일 줄눈은 12~16)이면 끝선으로 본다. 띠 밖의 선반 모서리 같은 선은 후보가 아니다. 띠 안에 끝선이 없으면 옮긴 자리를 그대로 쓰지 않고 못 찾은 것으로 한다. 잘못 된 선으로 재면 티 없이 틀리기 때문이다.
- `--check`는 기준 없이 바닥 전체에서 찾은 선도 `START_LINE=... END_LINE=...`로 찍는다(가장 큰 띠가 시작선, 끝선은 그 위의 띠). 멀리 있는 끝선은 화면에서 1~2픽셀 두께에 색이 거의 빠지므로, 띠가 없으면 시작선 위쪽에서 바닥보다 어둡고 청록빛이 도는 가는 직선을 끊긴 곳을 이어 가며 찾는다(Hough). 회색 타일 줄눈은 색이 없어 걸리지 않는다. 일부가 가려져도 같은 직선이면 된다(선은 무한 직선으로 쓴다).
- 검사가 없을 때 초당 5번 찾는다. 가장 최근 검출과 두 선(각도 3°, 화면 중심까지 거리 6px 이내)이 맞는 검출이 최근 2초 안에 3개 이상일 때만 선으로 인정하고, 그중 나머지와 가장 가까운 것(중앙값)을 쓴다. 한 번 튀거나 Temi가 아직 돌고 있으면 그동안은 인정하지 않는다. `trial.start`를 받으면 이렇게 정해진 선을 쓰고, 사람이 테이프를 가려 새 검출이 없으면 60초 안에 정한 선을 쓴다(최근 검출이 다른 자리를 가리키면 쓰지 않는다). 없으면 정해질 때까지 `trial.ready`를 보내지 않는다.
- 실시간 화면에는 지금 쓰는 선이 그려지고, 테이프를 못 찾으면 `TAPE LINES NOT FOUND`가 뜬다. `/frame.jpg?raw=1`은 선을 그리지 않은 원본이라 테이프 색을 맞출 때 쓴다.

선 위치(`START_LINE`, `END_LINE`)는 카메라 화면 캡처에 바닥 위 두 선을 그어 양 끝점을 화면 폭·높이 대비 비율(0~1)로 넣는다(회전한 뒤의 화면 기준). `LINE_DETECT=1`이면 이 값이 기준이니, Temi를 검사 자리에 세운 뒤 테이프에 맞게 넣는다. `--check`가 저장하는 `check.jpg`에서 선(초록 = 시작, 빨강 = 끝)이 바닥 표시와 겹치는지 확인한다. `COURSE_M`은 두 선 사이 실제 거리. 카메라나 Temi 위치가 바뀌면 다시 긋는다.

## 시험

```bash
uv run --no-project --with pytest --with websockets --with numpy --with opencv-python-headless --with pyserial python -m pytest -q   # 카메라·모델 없이 측정·흐름 로직만
```

로컬 서버로 통합 시험할 때(운영 서버를 건드리지 않음):

1. 맥에서 서버를 띄운다: `temi-app-server`에서 `docker compose up -d --build`(트윈을 쓰려면 `.env`에 `TWIN_ENABLED=true`).
2. 맥에서 Pi로 역방향 터널: `ssh -N -R 8000:127.0.0.1:8000 temi@temiproject.local` → Pi의 `.env`는 `SERVER=http://127.0.0.1:8000`.
3. Pi에서 `.venv/bin/python -m temi_pi`, 트윈(`http://127.0.0.1:8000/twin/`)에서 가상 Temi만 붙이고 검사를 시작한다.
4. 사람이 없을 때는 `VIDEO_SOURCE`에 사람이 화면을 가로지르는 영상을 주면 카메라 대신 그 영상으로 잰다.

## 아직 없는 것

- Arduino RFID(`rfid.scanned`)
- 주저앉음 감지(`safety.alert`)
- 부팅 때 자동 실행(systemd)
