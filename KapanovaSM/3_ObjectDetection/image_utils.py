"""Вспомогательные типы и функции для работы с изображениями.

Модуль инкапсулирует чтение файлов и преобразование изображения
в формат входного тензора OpenCV DNN.
"""

from typing import Dict, Tuple

import cv2
import numpy as np


class Image:
    """Обертка над изображением OpenCV с подготовкой входного blob."""

    def __init__(self, data: np.ndarray) -> None:
        """Проверяет, что массив изображения не пустой."""
        if data is None:
            raise ValueError("Image data is empty")
        self.data = data

    @classmethod
    def read(cls, path: str) -> "Image":
        """Читает изображение с диска и создает объект Image."""
        data = cv2.imread(path)
        if data is None:
            raise ValueError("Cannot read image: {}".format(path))
        return cls(data)

    def to_blob(self, size: Tuple[int, int]) -> np.ndarray:
        """Изменяет размер кадра и переводит BGR-пиксели в нормализованный RGB blob."""
        resized = cv2.resize(self.data, size)
        return cv2.dnn.blobFromImage(
            resized, 1.0 / 255.0, size=size, swapRB=True, crop=False
        )


def read_image(path: str) -> np.ndarray:
    """Загружает изображение через OpenCV и проверяет успешность чтения."""
    image = cv2.imread(path)
    if image is None:
        raise ValueError("Cannot read image: {}".format(path))
    return image


def read_classnames(path: str) -> Dict[int, str]:
    """Читает именованные классы из текстового файла построчно."""
    classes: Dict[int, str] = {}
    with open(path, "r", encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            name = line.strip()
            if name:
                classes[index] = name
    return classes
