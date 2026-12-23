from rapid_ocr.region_detection import find_image_region
import cv2
from pathlib import Path
import numpy as np
def main():
    path = Path("D:/python/ocr/images/d.png")
    read_image =  cv2.imread(str(path))
    image = clip_half(read_image)
    height, width = image.shape[:2]
    print(f"Image dimensions: {width}x{height}")
    # shape = find_image_region(read_image)
    gray = cv2.cvtColor(read_image, cv2.COLOR_BGR2GRAY)
    # blurred = cv2.GaussianBlur(gray, (3, 3), 0.5)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(20, width // 4),
        minLineLength=max(20, int(width * 0.6)),
        maxLineGap=3,
    )
    result = image.copy()
    cv2.imwrite("D:/python/ocr/images/edges.png", edges)
    horizontal_lines: list[int] = []
    for line in lines:
        x0, y0, x1, y1 = map(int, line.ravel())
        if abs(y1 - y0) <= 3 and abs(x1 - x0) >= width * 0.6:
            horizontal_lines.append((y0 + y1) // 2)
    if len(horizontal_lines) < 2:
        return None

    grouped_lines: list[int] = []
    for y in sorted(horizontal_lines):
        if grouped_lines and y - grouped_lines[-1] <= 3:
            grouped_lines[-1] = (grouped_lines[-1] + y) // 2
        else:
            grouped_lines.append(y)
    print(f"Grouped horizontal lines: {grouped_lines}")


    min_gap = height // 4
    max_gap = height // 3
    candidates: list[tuple[int, int, int, int]] = []
    for index, top in enumerate(grouped_lines):
        for bottom in grouped_lines[index + 1 :]:
            gap = bottom - top
            if gap < min_gap or gap > max_gap:
                continue

            interior = gray[top + 4 : bottom - 3, 2 : width - 2]
            component_count = 0
            for lower, upper in ((170, 255), (0, 60)):
                mask = cv2.inRange(interior, lower, upper)
                count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
                component_count = max(
                    component_count,
                    sum(
                        1
                        for component in stats[1:count]
                        if component[cv2.CC_STAT_AREA] >= 2
                        and component[cv2.CC_STAT_WIDTH] <= max(100, width // 4)
                        and component[cv2.CC_STAT_HEIGHT] <= max(40, height // 3)
                    ),
                )
            if component_count >= 5:
                candidates.append((gap, component_count, top, bottom))

    if not candidates:
        return None
    _, _, top, bottom = max(
        candidates, key=lambda candidate: (candidate[1], candidate[0])
    )
    top = 0 if top <= 5 else top - 2
    bottom = min(height, bottom + 2)


    cv2.line(result, (0, top), (width, top), (0, 0, 255), 2)
    cv2.line(result, (0, bottom), (width, bottom), (0, 0, 255), 2)

    # clipped_image = read_image[shape[1]:shape[3], shape[0]:shape[2]]
    write_path = Path("D:/python/ocr/images/lines.png")
    cv2.imwrite(str(write_path), result)

def clip_half(image: np.ndarray):
    height, width = image.shape[:2]
    if height > width:
        x0, y0 = 0, 0
        crop = image[0 : height // 2, :]
    else:
        x0, y0 = int(width * 0.5), 0
        crop = image[:, x0:]
    return crop
def inRange_test():
    path = Path("D:/python/ocr/images/e.png")
    write_path = Path("D:/python/ocr/images/e_inrange_0_60.png")
    read_image =  cv2.imread(str(path))
    mask = cv2.inRange(read_image, 0, 60)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    print(f"Connected components: {count}")
    for i in range(1, count):  # 跳过背景 0
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        # 绘制外接矩形
        cv2.rectangle(read_image, (x, y), (x + w - 1, y + h - 1), (0, 0, 255), 1)



    cv2.imwrite("components.png", read_image)
    cv2.imwrite(str(write_path), mask)
def repaire_test():
    path = Path("D:/python/ocr/preprocessed.png")
    write_path = Path("D:/python/ocr/images/preprocessed_repaired.png")
    read_image =  cv2.imread(str(path))
    kernel = np.ones((2, 2), np.uint8)
    smooth = cv2.resize(
        read_image,
        None,
        fx=4,
        fy=4,
        interpolation=cv2.INTER_CUBIC
        )
    cv2.imwrite(str(write_path), smooth)
def threshold_test():
    path = Path("D:/python/ocr/images/a.png")
    write_path = Path("D:/python/ocr/images/a_threshold.png")
    read_image =  cv2.imread(str(path))
    image = cv2.cvtColor(read_image, cv2.COLOR_BGR2GRAY)
    i,mask = cv2.threshold(image, 230, 255, cv2.THRESH_BINARY)
    print(f"Threshold value used: {i}")
    cv2.imwrite(str(write_path), mask)

def clip_test():
    path = Path("D:/python/ocr/images/b.png")
    write_path = Path("D:/python/ocr/images/b_clipped_half.png")
    read_image =  cv2.imread(str(path))
    clipped = clip_half(read_image)
    cv2.imwrite(str(write_path), clipped)
if __name__ == "__main__":
    repaire_test()