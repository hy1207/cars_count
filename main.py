import cv2
import numpy as np

# 配置
video_path = "/data/.00HY/车辆计数/traffic.mp4"      # 输入视频
output_path = "/data/.00HY/车辆计数/result.mp4"      # 输出带框视频

# 打开视频
cap = cv2.VideoCapture(video_path)
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 背景减除器
bg_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50)

# 视频写入器
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

# 计数相关
count = 0
line_y = int(height * 0.65)
tracked = {}  # {id: {'y': y, 'counted': False}}
next_id = 0
frame_num = 0

# 形态学内核
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

print(f"处理中... {video_path}")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_num += 1
    
    # 1. 去噪
    blurred = cv2.GaussianBlur(frame, (21, 21), 0)
    
    # 2. 背景减除
    mask = bg_sub.apply(blurred)
    
    # 3. 腐蚀 + 膨胀
    mask = cv2.erode(mask, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=3)
    
    # 4. 查找轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 5. 检测车辆并画框
    for contour in contours:
        area = cv2.contourArea(contour)
        if 800 < area < 80000:
            x, y, w, h = cv2.boundingRect(contour)
            cx, cy = x + w // 2, y + h // 2
            
            # 分配 ID
            obj_id = next_id
            for id, info in tracked.items():
                if not info['counted'] and abs(cx - info['cx']) + abs(cy - info['cy']) < 100:
                    obj_id = id
                    break
            if obj_id == next_id:
                tracked[next_id] = {'cx': cx, 'cy': cy, 'counted': False}
                next_id += 1
            
            # 画框
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"ID:{obj_id}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            
            # 计数（穿越红线）
            if cy >= line_y and tracked[obj_id]['cy'] < line_y and not tracked[obj_id]['counted']:
                count += 1
                tracked[obj_id]['counted'] = True
                cv2.line(frame, (x, y + h), (x + w, y + h), (0, 0, 255), 3)
            
            tracked[obj_id]['cx'], tracked[obj_id]['cy'] = cx, cy
    
    # 6. 画计数线和总数
    cv2.line(frame, (0, line_y), (width, line_y), (0, 0, 255), 2)
    cv2.putText(frame, f"COUNT: {count}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    
    # 7. 保存帧
    out.write(frame)
    
    # 进度
    if frame_num % 100 == 0:
        print(f"  已处理 {frame_num} 帧，当前计数：{count}")

# 清理
cap.release()
out.release()

print(f"\n✅ 完成！")
print(f"   总车辆数：{count}")
print(f"   输出视频：{output_path}")