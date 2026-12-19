import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv

# 1. Load YOLO11 Nano (Fastest for real-time)
model = YOLO('yolo11n.pt')

# 2. Setup Video
video_path = r'C:\Users\yuvra\Downloads\17604987-sd_640_360_30fps.mp4'
cap = cv2.VideoCapture(video_path)

# Get video dimensions once to place the line perfectly
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Create the LineZone at 75% height
line_y = int(height * 0.75)
start = sv.Point(0, line_y)
end = sv.Point(width, line_y)
line_zone = sv.LineZone(start=start, end=end)

# 3. Process
while True:
    ret, frame = cap.read()
    if not ret: break

    # Run tracking (Only Cars: class 2)
    results = model.track(frame, persist=True, classes=[2], verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)

    # Update the counter
    line_zone.trigger(detections)

    # Draw Detections
    annotated_frame = sv.BoxAnnotator().annotate(scene=frame, detections=detections)

    # Draw the line manually (Bright Red, Thickness 5)
    cv2.line(annotated_frame, (start.x, start.y), (end.x, end.y), (0, 0, 255), 5)

    # Draw the counts manually
    text = f"In: {line_zone.in_count} | Out: {line_zone.out_count}"
    cv2.putText(annotated_frame, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    cv2.imshow("Professional Vehicle Counter", annotated_frame)
    if cv2.waitKey(1) == ord('q'): break

cap.release()
cv2.destroyAllWindows()


