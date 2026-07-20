"""
Shared drawing primitives for all visualization modules.

All functions operate directly on numpy BGR frames (OpenCV convention)
and return the modified frame.  They are designed to be composable —
each function can be called in sequence to build up a layered annotation.

Design Principles
-----------------
- All colours are in BGR (not RGB) to match OpenCV's format.
- Alpha-blended overlays use the formula:
      output = alpha × overlay + (1 - alpha) × background
- Text rendering uses cv2.putText with anti-aliasing (LINE_AA).
- No function imports from visualization sub-modules (no circular deps).
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

# Type alias for BGR colour
Colour = Tuple[int, int, int]


# ---------------------------------------------------------------------------
# Player / Ball primitives
# ---------------------------------------------------------------------------

def draw_player_ellipse(
    frame: np.ndarray,
    bbox: list,
    colour: Colour,
    track_id: Optional[int] = None,
) -> np.ndarray:
    """
    Draw a filled ellipse at the base of a bounding box (player indicator).

    The ellipse is drawn at the *bottom* of the bounding box to represent
    the player's foot contact point on the court surface.  An optional
    track ID label is rendered inside a small filled rectangle above the
    ellipse.

    Parameters
    ----------
    frame : np.ndarray
        BGR image to annotate (modified in place).
    bbox : list
        Bounding box [x1, y1, x2, y2].
    colour : Colour
        Ellipse fill colour in BGR.
    track_id : int or None
        If provided, renders the ID number above the ellipse.

    Returns
    -------
    np.ndarray
        Annotated frame.
    """
    x1, y1, x2, y2 = map(int, bbox)
    cx = (x1 + x2) // 2
    w = x2 - x1

    # Ellipse at the bottom of bbox
    cv2.ellipse(
        frame,
        center=(cx, y2),
        axes=(w // 2, int(0.35 * w)),
        angle=0,
        startAngle=-45,
        endAngle=235,
        color=colour,
        thickness=2,
        lineType=cv2.LINE_AA,
    )

    # Track ID label
    if track_id is not None:
        label = str(track_id)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        thickness = 1
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
        rect_x1, rect_y1 = cx - tw // 2 - 4, y1 - th - 10
        rect_x2, rect_y2 = cx + tw // 2 + 4, y1 - 2

        cv2.rectangle(frame, (rect_x1, rect_y1), (rect_x2, rect_y2), colour, -1)
        cv2.putText(
            frame, label,
            (cx - tw // 2, y1 - 5),
            font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA,
        )

    return frame


def draw_ball_triangle(
    frame: np.ndarray,
    bbox: list,
    colour: Colour = (0, 200, 0),
) -> np.ndarray:
    """
    Draw a filled downward-pointing triangle above a bounding box.

    Used to highlight the ball's position (bright, easy to spot even when
    the ball is small in the frame).

    Parameters
    ----------
    frame : np.ndarray
        BGR image to annotate.
    bbox : list
        Bounding box [x1, y1, x2, y2].
    colour : Colour
        Fill colour in BGR (default: vivid green).

    Returns
    -------
    np.ndarray
        Annotated frame.
    """
    x1, y1, x2, y2 = map(int, bbox)
    cx = (x1 + x2) // 2
    half_w = max((x2 - x1) // 2, 8)

    apex_y = y1 - 18
    triangle = np.array([
        [cx,           apex_y - 18],
        [cx - half_w,  apex_y],
        [cx + half_w,  apex_y],
    ])
    cv2.drawContours(frame, [triangle], 0, colour, -1)
    cv2.drawContours(frame, [triangle], 0, (255, 255, 255), 1)
    return frame


def draw_possession_triangle(
    frame: np.ndarray,
    bbox: list,
    colour: Colour = (0, 0, 220),
) -> np.ndarray:
    """
    Draw a small filled triangle at the *top* of a player bbox to indicate
    they currently have ball possession.
    """
    x1, y1, x2, y2 = map(int, bbox)
    cx = (x1 + x2) // 2
    half_w = max((x2 - x1) // 4, 5)

    triangle = np.array([
        [cx,           y1 - 4],
        [cx - half_w,  y1 - 14],
        [cx + half_w,  y1 - 14],
    ])
    cv2.drawContours(frame, [triangle], 0, colour, -1)
    return frame


# ---------------------------------------------------------------------------
# Overlay / panel primitives
# ---------------------------------------------------------------------------

def draw_transparent_rect(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    colour: Colour = (20, 20, 20),
    alpha: float = 0.65,
    radius: int = 8,
) -> np.ndarray:
    """
    Draw a semi-transparent rounded rectangle on *frame*.

    Used for HUD panels (possession bar, event counts).

    Parameters
    ----------
    frame : np.ndarray
        BGR frame to annotate.
    x1, y1, x2, y2 : int
        Panel boundaries.
    colour : Colour
        Panel background colour in BGR.
    alpha : float
        Opacity (0 = fully transparent, 1 = opaque).
    radius : int
        Corner radius in pixels.

    Returns
    -------
    np.ndarray
        Annotated frame.
    """
    overlay = frame.copy()

    # Rounded rectangle (simulated with a filled rect + circles at corners)
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), colour, -1)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), colour, -1)
    for cx, cy in [
        (x1 + radius, y1 + radius),
        (x2 - radius, y1 + radius),
        (x1 + radius, y2 - radius),
        (x2 - radius, y2 - radius),
    ]:
        cv2.circle(overlay, (cx, cy), radius, colour, -1)

    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    return frame


def draw_text(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    colour: Colour = (255, 255, 255),
    font_scale: float = 0.55,
    thickness: int = 1,
) -> np.ndarray:
    """
    Render anti-aliased text on *frame* at position (x, y).

    Parameters
    ----------
    frame : np.ndarray
        BGR image to annotate.
    text : str
        String to render.
    x, y : int
        Bottom-left origin of the text.
    colour : Colour
        Text colour in BGR.
    font_scale : float
        OpenCV font scale factor.
    thickness : int
        Stroke thickness in pixels.

    Returns
    -------
    np.ndarray
        Annotated frame.
    """
    cv2.putText(
        frame, text, (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale, colour, thickness, cv2.LINE_AA,
    )
    return frame


def draw_horizontal_bar(
    frame: np.ndarray,
    x1: int,
    y1: int,
    total_width: int,
    height: int,
    fill_fraction: float,
    fill_colour: Colour,
    bg_colour: Colour = (80, 80, 80),
) -> np.ndarray:
    """
    Draw a horizontal progress bar (used for possession display).

    Parameters
    ----------
    frame : np.ndarray
        BGR frame to annotate.
    x1, y1 : int
        Top-left origin of the bar.
    total_width, height : int
        Bar dimensions in pixels.
    fill_fraction : float
        Fraction filled [0, 1].
    fill_colour : Colour
        Colour of the filled portion in BGR.
    bg_colour : Colour
        Colour of the unfilled portion in BGR.

    Returns
    -------
    np.ndarray
        Annotated frame.
    """
    x2 = x1 + total_width
    y2 = y1 + height
    fill_x2 = x1 + int(total_width * np.clip(fill_fraction, 0, 1))

    cv2.rectangle(frame, (x1, y1), (x2, y2), bg_colour, -1)
    if fill_x2 > x1:
        cv2.rectangle(frame, (x1, y1), (fill_x2, y2), fill_colour, -1)
    return frame
