# 외출 소지품 체크 도우미 (yolo_detection.py + stttts.py + 6장 JSON 코드 활용)
from ultralytics import YOLO
import subprocess
import cv2
import time


# ===== 설정 =====
YOLO_MODEL_PATH = "src/models/YOLO/yolo11n.pt"
MIC_DEVICE = "plughw:0,0"
AUDIO_FILE = "src/audio/input.wav"
WHISPER_PATH = "whisper.cpp/build-cpu/bin/whisper-cli"
WHISPER_MODEL = "whisper.cpp/models/ggml-base.bin"
RECORD_SECONDS = 5
PIPER_PYTHON = ".piper_venv/bin/python"
PIPER_MODEL = "src/models/Piper/ko_KR-kss-medium.onnx"
OUTPUT_FILE = "src/audio/response.wav"
CHECK_SECONDS = 3      # 카메라로 확인하는 시간(초)

# 챙길 수 있는 물건 (COCO 클래스 영어 이름 -> 한국어 이름)
ITEMS = {
    "cell phone": "휴대폰", "backpack": "가방", "umbrella": "우산",
    "handbag": "핸드백", "laptop": "노트북", "book": "책", "bottle": "물병",
    "cup": "텀블러", "suitcase": "캐리어", "mouse": "마우스",
    "keyboard": "키보드", "remote": "리모컨", "clock": "시계", "tie": "넥타이",
}

# 처음 챙길 목록 (실행할 때마다 이걸로 시작)
checklist = ["cell phone", "backpack", "umbrella"]


# ===== YOLO, 카메라 (yolo_detection.py 그대로) =====
model = YOLO(YOLO_MODEL_PATH)
model.to("cuda")

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

if not cap.isOpened():
    print("카메라를 열 수 없습니다.")
    exit()


# ===== STT, TTS (stttts.py 활용) =====
def start_recording():
    # Popen: 녹음을 시작만 하고 바로 다음 줄로 넘어감 (그동안 카메라 화면 계속 보여주기)
    return subprocess.Popen(
        [
            "pasuspender", "--",
            "arecord",
            "-D", MIC_DEVICE,
            "-f", "S16_LE",
            "-r", "16000",
            "-c", "1",
            "-d", str(RECORD_SECONDS),
            AUDIO_FILE,
        ]
    )


def speech_to_text():
    result = subprocess.run(
        [
            WHISPER_PATH,
            "-m", WHISPER_MODEL,
            "-f", AUDIO_FILE,
            "-l", "ko",
            "--no-timestamps",
        ],
        text=True,
        capture_output=True,
        check=True,
    )

    return result.stdout.strip()


def text_to_speech(text):
    print("말하기:", text)
    subprocess.run(
        [
            PIPER_PYTHON,
            "-m", "piper",
            "-m", PIPER_MODEL,
            "-f", OUTPUT_FILE,
            "--", text,
        ],
        check=True,
    )

    subprocess.run(["aplay", OUTPUT_FILE], check=True)


# ===== 카메라로 지금 보이는 물건 찾기 (6장 objects 만드는 코드 활용) =====
def detect_objects():
    ret, frame = cap.read()
    if not ret:
        return []

    results = model.predict(
        source=frame,
        conf=0.25,
        iou=0.5,
        verbose=False,
    )

    result = results[0]

    output_frame = result.plot()
    cv2.imshow("Outing Helper", output_frame)
    cv2.waitKey(1)

    objects = []
    for box in result.boxes:
        class_id = int(box.cls[0].item())
        objects.append(result.names[class_id])

    return objects


# ===== 말 속에서 물건 이름 찾기 =====
def find_items(text):
    text = text.replace("핸드폰", "휴대폰")     # 핸드폰이라고 해도 휴대폰으로
    found = []
    for eng, kor in ITEMS.items():
        if kor in text:
            found.append(eng)
    return found


def to_korean(eng_list):
    names = []
    for eng in eng_list:
        names.append(ITEMS[eng])
    return ", ".join(names)


# ===== 외출 검사 =====
def check_outing():
    text_to_speech("챙긴 물건을 카메라에 보여주세요.")

    seen = []
    start_time = time.time()
    while time.time() - start_time < CHECK_SECONDS:     # 3초 동안 보인 물건 모으기
        seen = seen + detect_objects()

    missing = []
    for item in checklist:
        if item not in seen:
            missing.append(item)

    if len(missing) == 0:
        text_to_speech("모두 챙기셨어요. 잘 다녀오세요!")
    else:
        text_to_speech(f"잠깐만요! {to_korean(missing)} 안 챙기셨습니다.")


# ===== 메인: 카메라 화면 보여주면서 계속 듣기 =====
text_to_speech("외출 도우미를 시작합니다.")

recording = None

while True:
    detect_objects()                       # 카메라 화면 계속 보여주기

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    if recording is None:
        recording = start_recording()      # 5초 녹음 시작
        continue

    if recording.poll() is None:           # 아직 녹음 중이면 화면만 계속 보여주기
        continue

    recording = None                       # 녹음이 끝났으면 글자로 바꾸기
    text = speech_to_text().replace(" ", "")     # "다녀 올게"도 알아듣게 띄어쓰기 제거
    if text == "":
        continue
    print("들은 말:", text)

    items = find_items(text)

    if "다녀올" in text or "다녀오겠" in text or "나갈게" in text:
        check_outing()

    elif "추가" in text and len(items) > 0:
        for item in items:
            if item not in checklist:
                checklist.append(item)
        text_to_speech(f"{to_korean(items)} 목록에 추가했어요.")

    elif ("삭제" in text or "빼" in text) and len(items) > 0:
        for item in items:
            if item in checklist:
                checklist.remove(item)
        text_to_speech(f"{to_korean(items)} 목록에서 삭제했어요.")

    elif "목록" in text:
        text_to_speech(f"챙길 물건은 {to_korean(checklist)} 입니다.")

    elif "종료" in text:
        text_to_speech("외출 도우미를 종료합니다.")
        break

if recording is not None:
    recording.wait()
cap.release()
cv2.destroyAllWindows()
