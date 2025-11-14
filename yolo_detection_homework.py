"""""
Запуск:
    pip install ultralytics opencv-python matplotlib
    python yolo_detection_homework.py
"""

import os
from glob import glob

import cv2
from ultralytics import YOLO


IMAGES_DIR = "images"   # папка з вхідними фото
OUTPUT_DIR = "outputs"  # папка для анотованих фото
os.makedirs(OUTPUT_DIR, exist_ok=True)

PERSON_CLASS_ID = 0
CAR_CLASS_ID = 2


def avg(lst):
    return sum(lst) / len(lst) if lst else 0.0


def main():
    
    print("Loading YOLOv8 model (yolov8n.pt)...")
    model = YOLO("yolov8n.pt")

    
    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        image_paths.extend(glob(os.path.join(IMAGES_DIR, ext)))

    if not image_paths:
        print(f"❗ Не знайдено жодного зображення в папці {IMAGES_DIR!r}.")
        print("   Додайте туди кілька фото (.jpg/.jpeg/.png) і запустіть скрипт ще раз.")
        return

    print(f"Знайдено {len(image_paths)} зображень:")
    for p in image_paths:
        print(" -", os.path.basename(p))

    total_persons = 0
    total_cars = 0
    person_confs = []
    car_confs = []

   
    for img_path in image_paths:
        img_name = os.path.basename(img_path)
        print(f"Обробка {img_name} ...")

    
        results = model(img_path)[0]  

        boxes = results.boxes

        # Рахуємо людей і авто, збираємо confidence
        for cls_id, conf in zip(boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy()):
            cls_id = int(cls_id)
            if cls_id == PERSON_CLASS_ID:
                total_persons += 1
                person_confs.append(float(conf))
            elif cls_id == CAR_CLASS_ID:
                total_cars += 1
                car_confs.append(float(conf))

        # Малюємо bounding box'и та зберігаємо картинку
        annotated = results.plot()  # numpy array BGR
        out_path = os.path.join(OUTPUT_DIR, img_name)
        cv2.imwrite(out_path, annotated)
        print(f"Анотоване зображення збережено до {out_path}")


    avg_person_conf = avg(person_confs)
    avg_car_conf = avg(car_confs)

    print("===== ПІДСУМКИ =====")
    print("Загальна кількість знайдених людей   :", total_persons)
    print("Загальна кількість знайдених авто    :", total_cars)
    print(f"Середній confidence для людей        : {avg_person_conf:.3f}")
    print(f"Середній confidence для авто         : {avg_car_conf:.3f}")
    print(f"Анотовані фото можна знайти в папці: {OUTPUT_DIR!r}")


if __name__ == "__main__":
    main()
