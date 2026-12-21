"""Image region detection helpers for finding dialogue and text panels."""

import cv2
import numpy as np


def find_dialogue_panel(image: np.ndarray) -> tuple[int, int, int, int] | None:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # blurred = cv2.GaussianBlur(gray, (3, 3), 1.4)
    kernel = np.ones((2, 2), np.uint8)
    repaired_image = cv2.dilate(gray, kernel, iterations=2)
    edges = cv2.Canny(repaired_image, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(20, width // 4),
        minLineLength=max(20, int(width * 0.6)),
        maxLineGap=3,
    )
    if lines is None:
        return None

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
            for lower, upper in ((0, 60),):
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
    top = 0 if top <= 5 else top - 10
    print(f"Dialogue panel detected at y={top} to y={bottom} (height={bottom-top})")
    return 0, top, width, min(height, bottom + 2)


def find_text_bounds(image: np.ndarray) -> tuple[int, int, int, int] | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    candidates: list[tuple[int, int, int, int]] = []

    for threshold, invert in ((170, False), (200, False), (230, False), (60, True)):
        if invert:
            mask = cv2.inRange(gray, 0, threshold)
        else:
            mask = cv2.inRange(gray, threshold, 255)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        components = [
            stats[index]
            for index in range(1, count)
            if stats[index, cv2.CC_STAT_AREA] >= 2
            and stats[index, cv2.CC_STAT_WIDTH] <= max(100, width // 4)
            and stats[index, cv2.CC_STAT_HEIGHT] <= max(40, height // 3)
        ]
        if len(components) < 5:
            continue

        x0 = min(component[cv2.CC_STAT_LEFT] for component in components)
        y0 = min(component[cv2.CC_STAT_TOP] for component in components)
        x1 = max(
            component[cv2.CC_STAT_LEFT] + component[cv2.CC_STAT_WIDTH]
            for component in components
        )
        y1 = max(
            component[cv2.CC_STAT_TOP] + component[cv2.CC_STAT_HEIGHT]
            for component in components
        )
        candidates.append((x0, y0, x1, y1))

    if not candidates:
        return None

    bounds = min(
        candidates,
        key=lambda box: (box[2] - box[0]) * (box[3] - box[1]),
    )
    x0, y0, x1, y1 = bounds
    if (x1 - x0) * (y1 - y0) > width * height * 0.9:
        return None

    padding = 16
    return (
        max(0, x0 - padding),
        max(0, y0 - padding),
        min(width, x1 + padding),
        min(height, y1 + padding),
    )


def find_image_region(image: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return dialogue bounds, or text bounds as a fallback."""
    height, width = image.shape[:2]
    if height > width:
        x0, y0 = 0, 0
        crop = image[0 : height // 2, :]
    else:
        x0, y0 = width // 2, 0
        crop = image[:, x0:]

    bounds = find_dialogue_panel(crop) or find_text_bounds(crop)
    if bounds is None:
        return x0, y0, x0 + crop.shape[1], y0 + crop.shape[0]

    left, top, right, bottom = bounds
    return x0 + left, y0 + top, x0 + right, y0 + bottom
