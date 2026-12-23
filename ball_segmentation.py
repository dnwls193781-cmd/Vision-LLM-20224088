import cv2
import numpy as np

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "appsink"
)
cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

green_lower = np.array([30, 60, 90], dtype=np.uint8)
green_upper = np.array([230, 115, 180], dtype=np.uint8)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


while True:
    ret, frame = cap.read()

    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    blur = cv2.GaussianBlur(frame, (11, 11), 0)
    lab= cv2.cvtColor(blur,cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)


    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    mask = cv2.inRange(lab,green_lower,green_upper)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    final_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    final_frame = frame.copy()

# 컨투어 추출 (두 번째 반환값인 hierarchy는 바깥쪽 테두리만 검출하는 현재 방식상 무의미하기에 저장하지 않음)
    contours, _ = cv2.findContours(
        final_mask,        # binary mask
        cv2.RETR_EXTERNAL,       # 구멍 뚫린 객체의 바깥쪽 테두리만 검출
        cv2.CHAIN_APPROX_SIMPLE  # 직선 경로 위에 있는 픽셀 좌표 전체 대신 꼭짓점 좌표만 저장
    )

    if len(contours) > 0:
    # 가장 큰 contour
        largest_contour = max(contours, key=cv2.contourArea)

    # 가장 큰 contour만 채운 binary mask 생성
        largest_mask = np.zeros_like(final_mask)
        cv2.drawContours(
            largest_mask,
            [largest_contour],
            -1,
            255,
            thickness=cv2.FILLED
        )

    # 가장 큰 contour만 채운 binary mask를 반투명 빨간색으로 overlay
        #mask_color = np.zeros_like(final_frame)
        #mask_color[:, :, 0] = largest_mask
        #alpha = 0.15
        #final_frame = cv2.addWeighted(final_frame, 1.0, mask_color, alpha, 0)

    # Contour 그리기 (빨간색 외곽선)
        #cv2.drawContours(final_frame, [largest_contour], -1, (255,0,0), 2)

    # 최소 외접원 중심 및 반지름
        (x, y), radius = cv2.minEnclosingCircle(largest_contour)
        center_circle = (int(x), int(y))
        radius = int(radius)

    # 파란색 원
        cv2.circle(final_frame, center_circle, radius, (0,0,255), 3)
        cv2.circle(final_frame, center_circle, 5, (0,0,255), -1)

    cv2.imshow("VideoCapture with GStreamer",final_frame)
    cv2.imshow("mask",final_mask)

    
cap.release()
cv2.destroyAllWindows()