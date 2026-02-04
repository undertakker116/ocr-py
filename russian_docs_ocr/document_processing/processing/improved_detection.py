"""
Улучшенная детекция текстовых полей.
Включает улучшенный NMS, фильтрацию по размеру и aspect ratio.
"""

import numpy as np
from typing import List, Tuple, Dict


class ImprovedFieldDetection:
    """Улучшенная детекция и фильтрация текстовых полей"""
    
    def __init__(self,
                 min_area: int = 100,
                 min_aspect_ratio: float = 0.3,
                 max_aspect_ratio: float = 25.0,
                 min_confidence: float = 0.3,
                 iou_threshold: float = 0.4):
        """
        Args:
            min_area: минимальная площадь поля в пикселях
            min_aspect_ratio: минимальное соотношение сторон (w/h)
            max_aspect_ratio: максимальное соотношение сторон
            min_confidence: минимальная уверенность детекции
            iou_threshold: порог IoU для NMS
        """
        self.min_area = min_area
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.min_confidence = min_confidence
        self.iou_threshold = iou_threshold
    
    def filter_detections(self, bboxes: List, patches: List) -> Tuple[List, List]:
        """
        Фильтрация детекций по различным критериям
        
        Args:
            bboxes: список bounding boxes [x1, y1, x2, y2, conf, class_id, class_name]
            patches: список изображений полей
        
        Returns:
            отфильтрованные bboxes и patches
        """
        if not bboxes:
            return [], []
        
        filtered_bboxes = []
        filtered_patches = []
        
        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox[:4]
            conf = bbox[4] if len(bbox) > 4 else 1.0
            
            # Проверка confidence
            if conf < self.min_confidence:
                continue
            
            # Проверка площади
            w, h = x2 - x1, y2 - y1
            area = w * h
            if area < self.min_area:
                continue
            
            # Проверка aspect ratio
            aspect = w / max(h, 1)
            if aspect < self.min_aspect_ratio or aspect > self.max_aspect_ratio:
                continue

            filtered_bboxes.append(bbox)
            if i < len(patches):
                filtered_patches.append(patches[i])
        
        return filtered_bboxes, filtered_patches
    
    def improved_nms(self, bboxes: List, iou_threshold: float = None) -> List[int]:
        """
        Улучшенный Non-Maximum Suppression
        
        Args:
            bboxes: список bounding boxes
            iou_threshold: порог IoU (если None, используется self.iou_threshold)
        
        Returns:
            индексы оставшихся bboxes
        """
        if not bboxes:
            return []
        
        if iou_threshold is None:
            iou_threshold = self.iou_threshold
        
        boxes = np.array([[b[0], b[1], b[2], b[3]] for b in bboxes])
        scores = np.array([b[4] if len(b) > 4 else 1.0 for b in bboxes])
        
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            if order.size == 1:
                break
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
        
        return keep
    
    def remove_duplicates_by_class(self, bboxes: List, patches: List, 
                                    class_names: List[str] = None) -> Tuple[List, List]:
        """
        Удаление дубликатов по классам (оставляет с максимальным confidence)
        
        Args:
            bboxes: список bounding boxes
            patches: список изображений
            class_names: список классов для проверки дубликатов
        
        Returns:
            bboxes и patches без дубликатов
        """
        if class_names is None:
            class_names = ['Licence_number', 'Issue_organisation_code']
        
        for class_name in class_names:
            indices = []
            for i, bbox in enumerate(bboxes):
                if bbox[-1] == class_name:
                    conf = bbox[4] if len(bbox) > 4 else 0
                    indices.append((i, conf))
            
            if len(indices) > 1:
                # Сортируем по confidence (убывание)
                indices.sort(key=lambda x: -x[1])
                # Удаляем все кроме лучшего
                to_remove = set(idx for idx, _ in indices[1:])
                bboxes = [b for i, b in enumerate(bboxes) if i not in to_remove]
                patches = [p for i, p in enumerate(patches) if i not in to_remove]
        
        return bboxes, patches

    def merge_overlapping_fields(self, bboxes: List, patches: List, 
                                  overlap_threshold: float = 0.5) -> Tuple[List, List]:
        """
        Объединение перекрывающихся полей одного класса
        
        Args:
            bboxes: список bounding boxes
            patches: список изображений
            overlap_threshold: порог перекрытия для объединения
        
        Returns:
            объединённые bboxes и patches
        """
        if len(bboxes) <= 1:
            return bboxes, patches
        
        # Группируем по классам
        class_groups = {}
        for i, bbox in enumerate(bboxes):
            class_name = bbox[-1]
            if class_name not in class_groups:
                class_groups[class_name] = []
            class_groups[class_name].append((i, bbox))
        
        merged_indices = set()
        result_bboxes = []
        result_patches = []
        
        for class_name, group in class_groups.items():
            if len(group) == 1:
                idx, bbox = group[0]
                if idx not in merged_indices:
                    result_bboxes.append(bbox)
                    if idx < len(patches):
                        result_patches.append(patches[idx])
                continue
            
            # Проверяем перекрытия внутри группы
            used = set()
            for i, (idx1, bbox1) in enumerate(group):
                if idx1 in used:
                    continue
                
                merged_box = list(bbox1[:4])
                best_conf = bbox1[4] if len(bbox1) > 4 else 0
                best_idx = idx1
                
                for j, (idx2, bbox2) in enumerate(group):
                    if i == j or idx2 in used:
                        continue
                    
                    # Вычисляем IoU
                    iou = self._compute_iou(bbox1[:4], bbox2[:4])
                    
                    if iou > overlap_threshold:
                        # Объединяем boxes
                        merged_box[0] = min(merged_box[0], bbox2[0])
                        merged_box[1] = min(merged_box[1], bbox2[1])
                        merged_box[2] = max(merged_box[2], bbox2[2])
                        merged_box[3] = max(merged_box[3], bbox2[3])
                        
                        conf2 = bbox2[4] if len(bbox2) > 4 else 0
                        if conf2 > best_conf:
                            best_conf = conf2
                            best_idx = idx2
                        
                        used.add(idx2)
                
                used.add(idx1)
                
                # Создаём объединённый bbox
                new_bbox = merged_box + [best_conf] + list(bbox1[5:])
                result_bboxes.append(new_bbox)
                if best_idx < len(patches):
                    result_patches.append(patches[best_idx])
        
        return result_bboxes, result_patches
    
    @staticmethod
    def _compute_iou(box1: List, box2: List) -> float:
        """Вычисление IoU между двумя boxes"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        union_area = box1_area + box2_area - inter_area
        
        if union_area == 0:
            return 0
        
        return inter_area / union_area


class FieldSorter:
    """Сортировка полей по позиции на документе"""
    
    @staticmethod
    def sort_by_position(bboxes: List, patches: List, 
                         mode: str = 'top_to_bottom') -> Tuple[List, List]:
        """
        Сортировка полей по позиции
        
        Args:
            bboxes: список bounding boxes
            patches: список изображений
            mode: режим сортировки ('top_to_bottom', 'left_to_right', 'reading_order')
        
        Returns:
            отсортированные bboxes и patches
        """
        if not bboxes:
            return [], []
        
        indices = list(range(len(bboxes)))
        
        if mode == 'top_to_bottom':
            indices.sort(key=lambda i: bboxes[i][1])
        elif mode == 'left_to_right':
            indices.sort(key=lambda i: bboxes[i][0])
        elif mode == 'reading_order':
            # Сначала по строкам (y), потом по столбцам (x)
            indices.sort(key=lambda i: (bboxes[i][1] // 50, bboxes[i][0]))
        
        sorted_bboxes = [bboxes[i] for i in indices]
        sorted_patches = [patches[i] for i in indices if i < len(patches)]
        
        return sorted_bboxes, sorted_patches
