import cv2
import numpy as np
import os
from PIL import ImageFont, ImageDraw, Image

#загрузка одежды из папки
clothes_path = "clothes"
clothes = []

if not os.path.exists(clothes_path):
    os.makedirs(clothes_path)
    print(f"Создана папка {clothes_path}. Добавьте PNG изображения одежды.")
    exit()
    #здесь обязательно надо чтобы было png
    #(пнг для прозрачной одежды, чтобы не было белого фона, который закрыл бы пол тела)


for file in os.listdir(clothes_path):
    if file.endswith(".png"):
        img = cv2.imread(os.path.join(clothes_path, file), cv2.IMREAD_UNCHANGED)
        if img is not None:
            clothes.append(img)
            print(f"Загружена одежда: {file}")

if len(clothes) == 0:
    print("Нет PNG в папке clothes")
    print("Добавьте PNG изображения одежды с прозрачным фоном в папку 'clothes'")
    exit()

current_cloth = 0

#запуск камеры
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Ошибка: камера не найдена")
    exit()

#каскад для лица
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
#каскад для тела
body_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_upperbody.xml')


def overlay_transparent(background, overlay, x, y):
    #наложение на фон
    h, w = overlay.shape[:2]

    #обрезка если за границы выходит
    if y + h > background.shape[0]:
        h = background.shape[0] - y
    if x + w > background.shape[1]:
        w = background.shape[1] - x
    if h <= 0 or w <= 0:
        return background

    overlay_cropped = overlay[:h, :w]

    #альфа канал (слава богу такие существуют. я без них с ума сошёл бы)
    if overlay_cropped.shape[2] == 4:
        alpha = overlay_cropped[:, :, 3] / 255.0
        for c in range(3):
            background[y:y + h, x:x + w, c] = (1 - alpha) * background[y:y + h, x:x + w, c] + alpha * overlay_cropped[
                :, :, c]
    else:
        background[y:y + h, x:x + w] = overlay_cropped[:, :, :3]

    return background


def detect_body_region(frame):
    #тут ищет тело и лицо
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    #ищет лицо
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) > 0:
        x, y, w, h = faces[0]  #одежду накладывает на первое попавшееся лицо

        #на основе лица определяет область для одежды
        #т.е. ширина одежды = ширина лица * 2.5 (стандартная ширина плеч)
        #позиция X: центр лица - половина ширины одежды
        #позиция Y: нижняя граница лица + небольшой отступ чтобы одежда не падала на лицо

        face_center_x = x + w // 2
        clothing_width = int(w * 2.5)

        return face_center_x, y + h, clothing_width
    else:
        #находит верхнюю часть тела
        bodies = body_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
        if len(bodies) > 0:
            x, y, w, h = bodies[0]
            face_center_x = x + w // 2
            clothing_width = int(w * 0.9)
            return face_center_x, y + int(h * 0.3), clothing_width

    return None, None, None


def detect_shoulders_with_contours(frame):
    #альтернативный метод: детекция плеч через контуры
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    #адаптивная пороговая обработка
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)

    #ищет контуры
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        #ищет самый большой контур (предположительно человек)
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)

        #если контур достаточно большой
        if w > 100 and h > 150:
            face_center_x = x + w // 2
            clothing_width = int(w * 0.8)
            return face_center_x, y + int(h * 0.3), clothing_width

    return None, None, None


#цикл
print("\n=== ВИРТУАЛЬНАЯ ПРИМЕРОЧНАЯ ===")
print(f"Загружено предметов одежды: {len(clothes)}")
print("Управление:")
print("  A/D - смена одежды")
print("  ESC - выход")
print("================================\n")

use_contour_method = True  #метод контуров для детекции силуэта

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  #зеркальное отражение

    #пытается определить область для одежды
    clothing_x = None
    clothing_y = None
    clothing_width = None

    #метод детекции лица и тела
    center_x, top_y, width = detect_body_region(frame)
    if center_x is not None:
        clothing_x = center_x
        clothing_y = top_y
        clothing_width = width

    #метод детекции контуров (если через лицо и тело не получилось)
    if clothing_x is None and use_contour_method:
        center_x, top_y, width = detect_shoulders_with_contours(frame)
        if center_x is not None:
            clothing_x = center_x
            clothing_y = top_y
            clothing_width = width

    #если человек есть, накладывает одежду
    if clothing_x is not None and clothing_width is not None and clothing_width > 30:
        #загружает текущую одежду (из списка костюмов в папке под номером из массива)
        shirt = clothes[current_cloth].copy()

        #рассчитывает размеры
        target_width = int(clothing_width)
        target_height = int(shirt.shape[0] * (target_width / shirt.shape[1]))

        target_width = max(30, target_width)
        target_height = max(30, target_height)

        #изменяет размер
        resized_shirt = cv2.resize(shirt, (target_width, target_height), interpolation=cv2.INTER_AREA)

        #позиционирует одежду НИЖЕ (увеличил отступ от лица, чтобы, как уже говорил, в лицо не лезло)
        #было: y_offset = clothing_y - int(target_height * 0.2)
        #стало: y_offset = clothing_y + int(target_height * 0.1) - одежда начинается ниже шеи
        y_offset = clothing_y + int(target_height * 0.05)  # Смещаем вниз от лица
        x_offset = clothing_x - target_width // 2

        #накладывает одежду
        frame = overlay_transparent(frame, resized_shirt, x_offset, y_offset)

        #рисует контур для визуализации (не обязательно, можно удалить по желанию. я для теста оставил)
        cv2.rectangle(frame, (x_offset, y_offset),
                      (x_offset + target_width, y_offset + target_height),
                      (0, 255, 0), 2)
    else:
        #если человека нет, показывает сообщение
        img_pil = Image.fromarray(frame)
        draw = ImageDraw.Draw(img_pil)
        try:
            font = ImageFont.truetype("arial.ttf", 40)
        except:
            font = ImageFont.load_default()

        #текст посередине
        text = "Встаньте перед камерой"
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        x = (frame.shape[1] - text_width) // 2
        y = (frame.shape[0] - text_height) // 2

        draw.text((x, y), text, font=font, fill=(0, 0, 255))
        frame = np.array(img_pil)

    #интерфейсные подсказки
    img_pil = Image.fromarray(frame)
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("arial.ttf", 30)
    except:
        font = ImageFont.load_default()

    draw.text((10, 10), f"Одежда: {current_cloth + 1}/{len(clothes)}", font=font, fill=(0, 255, 0))
    draw.text((10, 45), "A/D - смена | ESC - выход", font=font, fill=(255, 255, 255))

    frame = np.array(img_pil)

    #показывает программу
    cv2.imshow("Virtual Try-On", frame)

    #обработка клавиш
    key = cv2.waitKey(1) & 0xFF
    if key == ord('d'):
        current_cloth = (current_cloth + 1) % len(clothes)
        print(f"Одежда {current_cloth + 1}/{len(clothes)}")
    elif key == ord('a'):
        current_cloth = (current_cloth - 1) % len(clothes)
        print(f"Одежда {current_cloth + 1}/{len(clothes)}")
    elif key == 27:  # ESC
        print("\nВыход из программы")
        break

#честно говоря я сам в своём же коде запутался. пришлось комментарии ставить
#p.s. вообще здесь с установлением одежды именно под лицом было немного странно, поэтому позиция Y для одежды зависит ещё и от позиции головы
#то есть насколько она наклонена

cap.release()
cv2.destroyAllWindows()
print("Программа завершена")