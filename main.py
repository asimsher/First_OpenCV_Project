import tempfile

import cv2
import streamlit as st
from ultralytics import YOLO
import time
import numpy as np

st.title('Yolo8 + Streamlit + OpenCv')

st.sidebar.header('Меню')
model_name = st.sidebar.selectbox('Выерит модел YOLO', ('yolov8n.pt', 'yolo11n.pt', 'yolov5nu.pt', 'yolov3u.pt',
                                                        'yolov5xu.pt'))
conf_value = st.sidebar.slider('Точност: ', 0.09, 0.99, 0.5, 0.01)
type_button = st.sidebar.radio('Режим работы: ', ['Фото','Видео', 'Камера'])
start_button = st.sidebar.button('Запустить')

model = YOLO(model_name)
all_classes = list(model.names.values())

select_classes = st.sidebar.multiselect('Выберите классы для детекции',
                                        all_classes, default=['person', 'airplane'])

st.sidebar.info(f'Выбрано классов: {len(select_classes)}')


def check_frame(frame):
    result = model(frame, stream=True, conf=conf_value, verbose=False)

    counts = {}

    for i in result:
        for n in i.boxes:
            cls = int(n.cls[0])
            label = model.names[cls]
            conf = round(float(n.conf[0]), 2)
            counts[label] = counts.get(label, 0) + 1

            if label not in select_classes:
                continue

            x, y, w, h = map(int, n.xyxy[0])
            cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 2)
            cv2.putText(frame,f'{label}, {conf*100}%', (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 250, 250), 2)

        return frame, counts

if type_button  == 'Фото':
    image_file = st.file_uploader('Загрузите изображение', type=['jpg', 'jpeg', 'png'])
    if image_file and start_button:
        image_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        frame_class, count = check_frame(frame)
        frame_rgb = cv2.cvtColor(frame_class, cv2.COLOR_BGR2RGB)
        st.image(frame_rgb, caption='Результат YOLO model', use_container_width=True)
        st.write(f'Обнаружено объектов: {sum(count.values())}')
        st.json(count)
elif type_button == 'Видео':
    video_file = st.file_uploader('Загрузите видео', type=['mp4'])
    if video_file and start_button:
        temp_file = tempfile.NamedTemporaryFile(delete=False)
        temp_file.write(video_file.read())
        cap = cv2.VideoCapture(temp_file.name)

        check_video = st.empty()
        total_counts = {}

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_class, counts = check_frame(frame)
            frame_rgb = cv2.cvtColor( frame_class, cv2.COLOR_BGR2RGB )
            check_video.image(frame_rgb)
            for k, v in counts.items():
                total_counts[k] = total_counts.get(k, 0) + v

        cap.release()
        st.write(f'Всего объектов найдено: {sum(total_counts.values())}')
        st.json(check_video)

elif type_button == 'Камера' and start_button:
    cap = cv2.VideoCapture(0)
    start_fps = 0
    check_video = st.empty()
    info_video = st.empty()
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning('Камера недоступа')

        frame_class, counts = check_frame(frame)
        end_fps = time.time()
        fps = 1 / (end_fps - start_fps) if start_fps != 0 else 0
        start_fps = end_fps

        frame_rgb = cv2.cvtColor(frame_class, cv2.COLOR_BGR2RGB)
        check_video.image(frame_rgb)

        info_video.markdown(
            f"""FPS: {fps: 2f},
            Объекты: {sum(counts.values())},
            Классы: {','.join([f'{k}, {v}' for k, v in counts.items()])}"""
        )

    cap.release()


else:

    st.info('Выбери режим, классы и нажмите запустить')


