"""
Fuzzy AI Traffic Signal Simulation
===================================
A PyQt5-based simulation of a 4-way intersection controlled by a
Fuzzy Logic AI that dynamically adjusts green-light durations based
on queue lengths and waiting times.

Requirements:
    pip install PyQt5 numpy

Run:
    python fuzzy_traffic_simulation.py
"""

import sys
import random
import math
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QSlider, QPushButton, QGroupBox, QGridLayout, QFrame,
    QProgressBar, QSplitter, QTextEdit
)
from PyQt5.QtCore import Qt, QTimer, QRectF, QPointF, pyqtSignal
from PyQt5.QtGui import (
    QPainter, QColor, QPen, QBrush, QFont, QLinearGradient,
    QRadialGradient, QPainterPath, QFontMetrics
)

# ─────────────────────────────────────────────
#  FUZZY LOGIC ENGINE
# ─────────────────────────────────────────────

def trimf(x, a, b, c):
    """Triangular membership function."""
    if x <= a or x >= c:
        return 0.0
    elif a < x <= b:
        return (x - a) / (b - a) if b != a else 1.0
    else:
        return (c - x) / (c - b) if c != b else 1.0


def trapmf(x, a, b, c, d):
    """Trapezoidal membership function."""
    if x <= a or x >= d:
        return 0.0
    elif a < x <= b:
        return (x - a) / (b - a) if b != a else 1.0
    elif b < x <= c:
        return 1.0
    else:
        return (d - x) / (d - c) if d != c else 1.0


class FuzzyController:
    """
    Mamdani fuzzy controller for traffic signal timing.

    Inputs:
        queue_length  : 0–30 vehicles
        wait_time     : 0–120 seconds

    Output:
        green_duration : 10–60 seconds
    """

    # ── Membership functions ──────────────────────────────────────────

    def _queue_mf(self, q):
        """Returns (low, medium, high) for queue length q."""
        low    = trapmf(q, 0, 0, 5, 12)
        medium = trimf(q,  5, 12, 22)
        high   = trapmf(q, 15, 22, 30, 30)
        return low, medium, high

    def _wait_mf(self, w):
        """Returns (short, moderate, long) for wait time w."""
        short    = trapmf(w, 0, 0, 20, 45)
        moderate = trimf(w, 25, 55, 85)
        long_    = trapmf(w, 65, 90, 120, 120)
        return short, moderate, long_

    # ── Rule base ─────────────────────────────────────────────────────
    # Rules produce (very_short, short, medium, long, very_long) green
    # duration firing strengths via min(antecedent) for each rule.

    def _fire_rules(self, q_mf, w_mf):
        low_q, med_q, high_q     = q_mf
        short_w, mod_w, long_w   = w_mf

        # Output fuzzy sets: very_short=10s, short=20s, medium=32s, long=45s, very_long=58s
        strengths = {
            'very_short': 0.0,
            'short':      0.0,
            'medium':     0.0,
            'long':       0.0,
            'very_long':  0.0,
        }

        # Rule 1: IF queue LOW AND wait SHORT → very_short
        strengths['very_short'] = max(strengths['very_short'], min(low_q, short_w))
        # Rule 2: IF queue LOW AND wait MODERATE → short
        strengths['short'] = max(strengths['short'], min(low_q, mod_w))
        # Rule 3: IF queue LOW AND wait LONG → medium
        strengths['medium'] = max(strengths['medium'], min(low_q, long_w))
        # Rule 4: IF queue MEDIUM AND wait SHORT → short
        strengths['short'] = max(strengths['short'], min(med_q, short_w))
        # Rule 5: IF queue MEDIUM AND wait MODERATE → medium
        strengths['medium'] = max(strengths['medium'], min(med_q, mod_w))
        # Rule 6: IF queue MEDIUM AND wait LONG → long
        strengths['long'] = max(strengths['long'], min(med_q, long_w))
        # Rule 7: IF queue HIGH AND wait SHORT → medium
        strengths['medium'] = max(strengths['medium'], min(high_q, short_w))
        # Rule 8: IF queue HIGH AND wait MODERATE → long
        strengths['long'] = max(strengths['long'], min(high_q, mod_w))
        # Rule 9: IF queue HIGH AND wait LONG → very_long
        strengths['very_long'] = max(strengths['very_long'], min(high_q, long_w))

        return strengths

    # ── Defuzzification (centroid of max aggregation) ─────────────────

    def _defuzzify(self, strengths):
        # Output MF centers
        centers = {
            'very_short': 10.0,
            'short':      20.0,
            'medium':     32.0,
            'long':       45.0,
            'very_long':  58.0,
        }
        numerator   = sum(centers[k] * v for k, v in strengths.items())
        denominator = sum(strengths.values())
        if denominator == 0:
            return 25.0  # fallback
        return numerator / denominator

    # ── Public interface ──────────────────────────────────────────────

    def compute(self, queue_length, wait_time):
        q_mf = self._queue_mf(min(max(queue_length, 0), 30))
        w_mf = self._wait_mf(min(max(wait_time, 0), 120))
        strengths = self._fire_rules(q_mf, w_mf)
        green = self._defuzzify(strengths)
        return max(10.0, min(60.0, green)), strengths

    def membership_details(self, queue_length, wait_time):
        q_mf = self._queue_mf(min(max(queue_length, 0), 30))
        w_mf = self._wait_mf(min(max(wait_time, 0), 120))
        return q_mf, w_mf


# ─────────────────────────────────────────────
#  SIMULATION MODEL
# ─────────────────────────────────────────────

NORTH, EAST, SOUTH, WEST = 0, 1, 2, 3
DIRECTION_NAMES = ['North', 'East', 'South', 'West']

class TrafficLane:
    def __init__(self, direction):
        self.direction   = direction
        self.queue       = 0          # current vehicles waiting
        self.wait_time   = 0.0        # seconds waiting
        self.arrival_rate = 0.4       # vehicles/second (user-adjustable)
        self.green_duration = 30.0    # computed by fuzzy
        self.phase_timer  = 0.0       # current phase elapsed
        self.is_green     = False
        self.vehicles_passed = 0
        self.fuzzy_strengths = {}

class TrafficSimulation:
    """
    4-direction intersection.
    Phases: N/S green simultaneously, then E/W green simultaneously.
    Fuzzy controller decides each phase duration.
    """

    YELLOW_TIME   = 3.0   # seconds
    DISCHARGE_RATE = 1.8  # vehicles/second when green

    def __init__(self):
        self.fc = FuzzyController()
        self.lanes = [TrafficLane(d) for d in range(4)]
        self.phase  = 'NS_GREEN'   # NS_GREEN, NS_YELLOW, EW_GREEN, EW_YELLOW
        self.phase_elapsed = 0.0
        self.current_green_duration = 30.0
        self.total_time  = 0.0
        self.tick_dt     = 0.5     # simulation seconds per tick
        self.log_entries = []
        self._compute_phase_duration()

        # Set initial green flags
        self._apply_phase_lights()

    def _apply_phase_lights(self):
        for d in range(4):
            if self.phase in ('NS_GREEN', 'NS_YELLOW'):
                self.lanes[d].is_green = (d in (NORTH, SOUTH)) and self.phase == 'NS_GREEN'
            else:
                self.lanes[d].is_green = (d in (EAST, WEST)) and self.phase == 'EW_GREEN'

    def _compute_phase_duration(self):
        if self.phase in ('NS_GREEN', 'NS_YELLOW'):
            active = [NORTH, SOUTH]
        else:
            active = [EAST, WEST]

        avg_q = sum(self.lanes[d].queue for d in active) / 2
        avg_w = sum(self.lanes[d].wait_time for d in active) / 2
        dur, strengths = self.fc.compute(avg_q, avg_w)
        self.current_green_duration = dur
        for d in active:
            self.lanes[d].green_duration = dur
            self.lanes[d].fuzzy_strengths = strengths
        self._log(f"Phase {self.phase}: Q={avg_q:.1f} W={avg_w:.1f}s → Green={dur:.1f}s")

    def _log(self, msg):
        self.log_entries.append(f"[{self.total_time:6.1f}s] {msg}")
        if len(self.log_entries) > 200:
            self.log_entries = self.log_entries[-200:]

    def tick(self):
        dt = self.tick_dt
        self.total_time     += dt
        self.phase_elapsed  += dt

        # ── Arrivals ──────────────────────────────────────────────────
        for lane in self.lanes:
            arrivals = random.expovariate(1.0 / (lane.arrival_rate * dt))
            # Poisson approximation
            n = 0
            prob = math.exp(-lane.arrival_rate * dt)
            cum  = prob
            u    = random.random()
            while cum < u and n < 20:
                n   += 1
                prob *= (lane.arrival_rate * dt) / n
                cum  += prob
            lane.queue = min(lane.queue + n, 30)

        # ── Discharge & wait time update ──────────────────────────────
        for lane in self.lanes:
            if lane.is_green and lane.queue > 0:
                discharged = min(lane.queue, self.DISCHARGE_RATE * dt)
                lane.queue -= discharged
                lane.queue  = max(0, lane.queue)
                lane.vehicles_passed += discharged
                lane.wait_time = max(0.0, lane.wait_time - dt * 1.5)
            elif not lane.is_green and lane.queue > 0:
                lane.wait_time += dt
            if lane.queue == 0:
                lane.wait_time = 0.0

        # ── Phase transitions ─────────────────────────────────────────
        if self.phase == 'NS_GREEN' and self.phase_elapsed >= self.current_green_duration:
            self.phase = 'NS_YELLOW'; self.phase_elapsed = 0.0
            self._apply_phase_lights()
        elif self.phase == 'NS_YELLOW' and self.phase_elapsed >= self.YELLOW_TIME:
            self.phase = 'EW_GREEN'; self.phase_elapsed = 0.0
            self._compute_phase_duration()
            self._apply_phase_lights()
        elif self.phase == 'EW_GREEN' and self.phase_elapsed >= self.current_green_duration:
            self.phase = 'EW_YELLOW'; self.phase_elapsed = 0.0
            self._apply_phase_lights()
        elif self.phase == 'EW_YELLOW' and self.phase_elapsed >= self.YELLOW_TIME:
            self.phase = 'NS_GREEN'; self.phase_elapsed = 0.0
            self._compute_phase_duration()
            self._apply_phase_lights()

    @property
    def phase_remaining(self):
        if 'GREEN' in self.phase:
            return max(0.0, self.current_green_duration - self.phase_elapsed)
        else:
            return max(0.0, self.YELLOW_TIME - self.phase_elapsed)

    @property
    def phase_total(self):
        return self.current_green_duration if 'GREEN' in self.phase else self.YELLOW_TIME


# ─────────────────────────────────────────────
#  INTERSECTION CANVAS
# ─────────────────────────────────────────────

ROAD_COLOR   = QColor(40, 40, 45)
LANE_COLOR   = QColor(60, 60, 65)
GRASS_COLOR  = QColor(34, 90, 40)
MARKING_COLOR = QColor(220, 220, 200)
CURB_COLOR   = QColor(180, 175, 165)

SIG_RED    = QColor(230, 50, 50)
SIG_YELLOW = QColor(240, 200, 30)
SIG_GREEN  = QColor(50, 220, 90)
SIG_OFF    = QColor(60, 60, 60)

CAR_COLORS = [
    QColor(220, 60, 60),
    QColor(60, 120, 220),
    QColor(220, 180, 40),
    QColor(60, 200, 160),
    QColor(200, 100, 220),
    QColor(240, 140, 40),
]


class IntersectionCanvas(QWidget):
    def __init__(self, sim: TrafficSimulation, parent=None):
        super().__init__(parent)
        self.sim = sim
        self.setMinimumSize(480, 480)
        self._car_seeds = [random.Random(i * 997) for i in range(4)]

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        W, H = self.width(), self.height()
        cx, cy = W / 2, H / 2
        road_w = min(W, H) * 0.22

        # ── Background (grass) ───────────────────────────────────────
        p.fillRect(0, 0, W, H, GRASS_COLOR)

        # ── Road surfaces ─────────────────────────────────────────────
        p.setBrush(QBrush(ROAD_COLOR))
        p.setPen(Qt.NoPen)
        # vertical road
        p.drawRect(int(cx - road_w / 2), 0, int(road_w), H)
        # horizontal road
        p.drawRect(0, int(cy - road_w / 2), W, int(road_w))

        # ── Intersection box ──────────────────────────────────────────
        p.drawRect(int(cx - road_w / 2), int(cy - road_w / 2),
                   int(road_w), int(road_w))

        # ── Lane markings (dashed center lines) ───────────────────────
        pen = QPen(MARKING_COLOR, 2, Qt.DashLine)
        pen.setDashPattern([12, 8])
        p.setPen(pen)
        # vertical center
        p.drawLine(int(cx), 0, int(cx), int(cy - road_w / 2))
        p.drawLine(int(cx), int(cy + road_w / 2), int(cx), H)
        # horizontal center
        p.drawLine(0, int(cy), int(cx - road_w / 2), int(cy))
        p.drawLine(int(cx + road_w / 2), int(cy), W, int(cy))

        # ── Stop lines ────────────────────────────────────────────────
        sp = QPen(MARKING_COLOR, 3)
        p.setPen(sp)
        # North approach stop line
        p.drawLine(int(cx - road_w / 2), int(cy - road_w / 2 - 4),
                   int(cx + road_w / 2), int(cy - road_w / 2 - 4))
        # South approach stop line
        p.drawLine(int(cx - road_w / 2), int(cy + road_w / 2 + 4),
                   int(cx + road_w / 2), int(cy + road_w / 2 + 4))
        # West approach stop line
        p.drawLine(int(cx - road_w / 2 - 4), int(cy - road_w / 2),
                   int(cx - road_w / 2 - 4), int(cy + road_w / 2))
        # East approach stop line
        p.drawLine(int(cx + road_w / 2 + 4), int(cy - road_w / 2),
                   int(cx + road_w / 2 + 4), int(cy + road_w / 2))

        # ── Zebra crossings ───────────────────────────────────────────
        self._draw_crossings(p, cx, cy, road_w)

        # ── Traffic lights ────────────────────────────────────────────
        self._draw_signal(p, cx, cy, road_w, NORTH)
        self._draw_signal(p, cx, cy, road_w, SOUTH)
        self._draw_signal(p, cx, cy, road_w, EAST)
        self._draw_signal(p, cx, cy, road_w, WEST)

        # ── Queued vehicles ───────────────────────────────────────────
        for d in range(4):
            self._draw_queue(p, cx, cy, road_w, d)

        # ── Direction labels ──────────────────────────────────────────
        self._draw_labels(p, W, H)

        p.end()

    def _draw_crossings(self, p, cx, cy, rw):
        stripe_w = int(rw * 0.12)
        stripe_h = int(rw * 0.06)
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor(240, 240, 230, 160)))
        # North crossing
        x0 = int(cx - rw / 2)
        y0 = int(cy - rw / 2 - stripe_h * 3)
        for i in range(4):
            if i % 2 == 0:
                p.drawRect(x0, y0 - i * stripe_h, int(rw), stripe_h)
        # South crossing
        y0 = int(cy + rw / 2 + stripe_h)
        for i in range(4):
            if i % 2 == 0:
                p.drawRect(x0, y0 + i * stripe_h, int(rw), stripe_h)

    def _draw_signal(self, p, cx, cy, rw, direction):
        lane = self.sim.lanes[direction]
        phase = self.sim.phase

        # Determine light state
        if direction in (NORTH, SOUTH):
            if phase == 'NS_GREEN':
                state = 'green'
            elif phase == 'NS_YELLOW':
                state = 'yellow'
            else:
                state = 'red'
        else:
            if phase == 'EW_GREEN':
                state = 'green'
            elif phase == 'EW_YELLOW':
                state = 'yellow'
            else:
                state = 'red'

        bw, bh = 18, 46
        margin = 8
        if direction == NORTH:
            bx = int(cx + rw / 2 + margin)
            by = int(cy - rw / 2 - bh - margin)
        elif direction == SOUTH:
            bx = int(cx - rw / 2 - bw - margin)
            by = int(cy + rw / 2 + margin)
        elif direction == EAST:
            bx = int(cx + rw / 2 + margin)
            by = int(cy + rw / 2 + margin)
        else:  # WEST
            bx = int(cx - rw / 2 - bw - margin)
            by = int(cy - rw / 2 - bh - margin)

        # Housing
        p.setBrush(QBrush(QColor(30, 30, 35)))
        p.setPen(QPen(QColor(20, 20, 25), 1))
        p.drawRoundedRect(bx, by, bw, bh, 3, 3)

        # Lights
        radius = 6
        positions = [
            (bx + bw // 2, by + 10),   # red
            (bx + bw // 2, by + 23),   # yellow
            (bx + bw // 2, by + 36),   # green
        ]
        colors_on = [SIG_RED, SIG_YELLOW, SIG_GREEN]
        active_idx = {'red': 0, 'yellow': 1, 'green': 2}[state]

        for i, ((lx, ly), col) in enumerate(zip(positions, colors_on)):
            if i == active_idx:
                # Glow effect
                glow = QRadialGradient(lx, ly, radius * 2)
                glow.setColorAt(0, col.lighter(130))
                glow.setColorAt(1, QColor(col.red(), col.green(), col.blue(), 0))
                p.setBrush(QBrush(glow))
                p.setPen(Qt.NoPen)
                p.drawEllipse(lx - radius * 2, ly - radius * 2, radius * 4, radius * 4)
                p.setBrush(QBrush(col))
                p.setPen(QPen(col.lighter(150), 1))
            else:
                p.setBrush(QBrush(SIG_OFF))
                p.setPen(QPen(QColor(20, 20, 20), 1))
            p.drawEllipse(lx - radius, ly - radius, radius * 2, radius * 2)

    def _draw_queue(self, p, cx, cy, rw, direction):
        lane = self.sim.lanes[direction]
        queue = int(round(lane.queue))
        if queue == 0:
            return

        car_w, car_h = 14, 22
        spacing = car_h + 4
        rng = self._car_seeds[direction]

        max_visible = min(queue, 6)

        for i in range(max_visible):
            color = CAR_COLORS[rng.randint(0, len(CAR_COLORS) - 1)]
            offset = (i + 1) * spacing

            if direction == NORTH:
                x = int(cx - car_w / 2 - 4)
                y = int(cy - rw / 2 - offset - car_h)
                self._draw_car(p, x, y, car_w, car_h, color, 'vertical')
            elif direction == SOUTH:
                x = int(cx + 4)
                y = int(cy + rw / 2 + offset)
                self._draw_car(p, x, y, car_w, car_h, color, 'vertical')
            elif direction == WEST:
                x = int(cx - rw / 2 - offset - car_h)
                y = int(cy - car_w / 2 - 4)
                self._draw_car(p, x, y, car_h, car_w, color, 'horizontal')
            else:  # EAST
                x = int(cx + rw / 2 + offset)
                y = int(cy + 4)
                self._draw_car(p, x, y, car_h, car_w, color, 'horizontal')

        if queue > max_visible:
            # Show "+N more" indicator
            p.setPen(QPen(QColor(255, 255, 255, 200)))
            f = QFont("Courier New", 8, QFont.Bold)
            p.setFont(f)
            offset = (max_visible + 1) * spacing
            if direction == NORTH:
                p.drawText(int(cx - 20), int(cy - rw / 2 - offset), f"+{queue - max_visible}")
            elif direction == SOUTH:
                p.drawText(int(cx - 8), int(cy + rw / 2 + offset + 12), f"+{queue - max_visible}")
            elif direction == WEST:
                p.drawText(int(cx - rw / 2 - offset - 10), int(cy + 20), f"+{queue - max_visible}")
            else:
                p.drawText(int(cx + rw / 2 + offset), int(cy + 30), f"+{queue - max_visible}")

    def _draw_car(self, p, x, y, w, h, color, orient):
        p.setBrush(QBrush(color))
        p.setPen(QPen(color.darker(130), 1))
        p.drawRoundedRect(x, y, w, h, 3, 3)
        # windshield
        p.setBrush(QBrush(QColor(180, 220, 240, 180)))
        p.setPen(Qt.NoPen)
        if orient == 'vertical':
            p.drawRoundedRect(x + 2, y + 3, w - 4, h // 3 - 2, 2, 2)
        else:
            p.drawRoundedRect(x + 3, y + 2, w // 3 - 2, h - 4, 2, 2)

    def _draw_labels(self, p, W, H):
        f = QFont("Courier New", 9, QFont.Bold)
        p.setFont(f)
        p.setPen(QPen(QColor(220, 220, 200)))
        labels = [('N', W // 2 - 8, 14),
                  ('S', W // 2 - 8, H - 4),
                  ('E', W - 16,     H // 2 + 5),
                  ('W', 6,          H // 2 + 5)]
        for text, x, y in labels:
            p.drawText(x, y, text)


# ─────────────────────────────────────────────
#  PHASE TIMER BAR
# ─────────────────────────────────────────────

class PhaseBar(QWidget):
    def __init__(self, sim, parent=None):
        super().__init__(parent)
        self.sim = sim
        self.setFixedHeight(28)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        W, H = self.width(), self.height()
        total = max(self.sim.phase_total, 0.001)
        elapsed = self.sim.phase_elapsed
        frac = min(elapsed / total, 1.0)

        # Background
        p.fillRect(0, 0, W, H, QColor(30, 30, 35))

        # Bar color
        ph = self.sim.phase
        if 'GREEN' in ph:
            bar_col = QColor(50, 200, 80)
        else:
            bar_col = QColor(230, 190, 30)

        # Filled portion
        p.setBrush(QBrush(bar_col))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(2, 2, int((W - 4) * frac), H - 4, 4, 4)

        # Border
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(80, 80, 90), 1))
        p.drawRoundedRect(2, 2, W - 4, H - 4, 4, 4)

        # Label
        phase_name = ph.replace('_', ' ')
        remaining  = self.sim.phase_remaining
        label = f"{phase_name}  {remaining:.1f}s / {total:.1f}s"
        p.setPen(QPen(QColor(240, 240, 240)))
        f = QFont("Courier New", 8, QFont.Bold)
        p.setFont(f)
        p.drawText(8, H - 8, label)

        p.end()


# ─────────────────────────────────────────────
#  LANE INFO PANEL (per direction)
# ─────────────────────────────────────────────

class LanePanel(QFrame):
    def __init__(self, direction, parent=None):
        super().__init__(parent)
        self.direction = direction
        self.setFrameStyle(QFrame.Box)
        self.setStyleSheet("""
            LanePanel {
                border: 1px solid #444;
                border-radius: 6px;
                background: #1e1e24;
            }
        """)

        vbox = QVBoxLayout(self)
        vbox.setContentsMargins(8, 6, 8, 6)
        vbox.setSpacing(3)

        name = DIRECTION_NAMES[direction]
        self.title_lbl = QLabel(f"◈ {name}")
        self.title_lbl.setStyleSheet("color: #aad4ff; font: bold 11px 'Courier New';")

        self.queue_lbl  = QLabel("Queue:  0 veh")
        self.wait_lbl   = QLabel("Wait:   0.0 s")
        self.green_lbl  = QLabel("Green:  --  s")
        self.state_lbl  = QLabel("● RED")

        for lbl in (self.queue_lbl, self.wait_lbl, self.green_lbl, self.state_lbl):
            lbl.setStyleSheet("color: #c8c8c8; font: 10px 'Courier New';")

        self.state_lbl.setStyleSheet("color: #e83232; font: bold 10px 'Courier New';")

        self.queue_bar = QProgressBar()
        self.queue_bar.setMaximum(30)
        self.queue_bar.setTextVisible(False)
        self.queue_bar.setFixedHeight(6)
        self.queue_bar.setStyleSheet("""
            QProgressBar { background: #333; border-radius: 3px; }
            QProgressBar::chunk { background: #5ab0ff; border-radius: 3px; }
        """)

        vbox.addWidget(self.title_lbl)
        vbox.addWidget(self.state_lbl)
        vbox.addWidget(self.queue_lbl)
        vbox.addWidget(self.queue_bar)
        vbox.addWidget(self.wait_lbl)
        vbox.addWidget(self.green_lbl)

    def update_from_sim(self, lane, phase):
        q  = lane.queue
        w  = lane.wait_time
        g  = lane.green_duration
        d  = self.direction

        self.queue_lbl.setText(f"Queue:  {q:.1f} veh")
        self.wait_lbl.setText( f"Wait:   {w:.1f} s")
        self.green_lbl.setText(f"Green:  {g:.1f} s")
        self.queue_bar.setValue(int(q))

        if d in (NORTH, SOUTH):
            is_ns = True
        else:
            is_ns = False

        if (is_ns and phase == 'NS_GREEN') or (not is_ns and phase == 'EW_GREEN'):
            self.state_lbl.setText("● GREEN")
            self.state_lbl.setStyleSheet("color: #32e864; font: bold 10px 'Courier New';")
        elif (is_ns and phase == 'NS_YELLOW') or (not is_ns and phase == 'EW_YELLOW'):
            self.state_lbl.setText("● YELLOW")
            self.state_lbl.setStyleSheet("color: #f0c820; font: bold 10px 'Courier New';")
        else:
            self.state_lbl.setText("● RED")
            self.state_lbl.setStyleSheet("color: #e83232; font: bold 10px 'Courier New';")


# ─────────────────────────────────────────────
#  FUZZY MEMBERSHIP DISPLAY
# ─────────────────────────────────────────────

class FuzzyDisplayWidget(QWidget):
    """Shows the last-fired rule strengths as a small bar chart."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(90)
        self.strengths = {}

    def set_strengths(self, strengths):
        self.strengths = strengths
        self.update()

    def paintEvent(self, event):
        if not self.strengths:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        W, H = self.width(), self.height()
        p.fillRect(0, 0, W, H, QColor(20, 20, 26))

        keys = ['very_short', 'short', 'medium', 'long', 'very_long']
        labels = ['VS', 'S', 'M', 'L', 'VL']
        colors = [
            QColor(80, 160, 255),
            QColor(80, 220, 180),
            QColor(220, 200, 60),
            QColor(240, 130, 50),
            QColor(220, 70, 70),
        ]
        n = len(keys)
        bw = (W - 16) // n
        pad = 4

        for i, (k, lbl, col) in enumerate(zip(keys, labels, colors)):
            v = self.strengths.get(k, 0.0)
            bx = 8 + i * bw
            bar_h = int(v * (H - 28))
            by = H - 18 - bar_h

            # Bar
            p.setBrush(QBrush(col))
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(bx + pad, by, bw - pad * 2, bar_h, 2, 2)

            # Label
            p.setPen(QPen(QColor(180, 180, 180)))
            f = QFont("Courier New", 7, QFont.Bold)
            p.setFont(f)
            p.drawText(bx + pad, H - 4, lbl)

            # Value
            if v > 0.05:
                p.setPen(QPen(QColor(240, 240, 240)))
                p.drawText(bx + pad, by - 2, f"{v:.2f}")

        # Title
        p.setPen(QPen(QColor(140, 160, 200)))
        f = QFont("Courier New", 8)
        p.setFont(f)
        p.drawText(8, 11, "Fuzzy output strengths (VS=10s … VL=58s)")
        p.end()


# ─────────────────────────────────────────────
#  MAIN WINDOW
# ─────────────────────────────────────────────

DARK_STYLE = """
QMainWindow, QWidget {
    background-color: #14141a;
    color: #d0d0d8;
}
QGroupBox {
    border: 1px solid #3a3a48;
    border-radius: 6px;
    margin-top: 10px;
    font: bold 10px 'Courier New';
    color: #8899cc;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QLabel { color: #c8c8d0; }
QSlider::groove:horizontal {
    height: 4px;
    background: #3a3a48;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #5580ff;
    width: 14px; height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::sub-page:horizontal {
    background: #4466dd;
    border-radius: 2px;
}
QPushButton {
    background: #2a2a38;
    border: 1px solid #4a4a60;
    border-radius: 5px;
    padding: 6px 14px;
    font: bold 10px 'Courier New';
    color: #aabbff;
}
QPushButton:hover  { background: #363650; }
QPushButton:pressed{ background: #222230; }
QPushButton#startBtn { background: #1e4020; border-color: #336633; color: #66dd88; }
QPushButton#stopBtn  { background: #401e1e; border-color: #663333; color: #dd6666; }
QTextEdit {
    background: #0e0e14;
    border: 1px solid #2a2a38;
    border-radius: 4px;
    font: 9px 'Courier New';
    color: #88aa88;
}
QScrollBar:vertical { background: #1a1a22; width: 8px; }
QScrollBar::handle:vertical { background: #3a3a50; border-radius: 4px; }
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.sim = TrafficSimulation()
        self.setWindowTitle("Fuzzy AI Traffic Signal Simulation")
        self.setMinimumSize(1000, 680)
        self.setStyleSheet(DARK_STYLE)

        self._build_ui()

        # Timer: 100ms real-time → ~0.5s sim-time each tick
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self.running = False
        self._tick_count = 0

    # ── UI construction ───────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_h = QHBoxLayout(central)
        main_h.setContentsMargins(12, 12, 12, 12)
        main_h.setSpacing(12)

        # ── Left: intersection + phase bar ───────────────────────────
        left_v = QVBoxLayout()
        left_v.setSpacing(8)

        self.canvas = IntersectionCanvas(self.sim)
        left_v.addWidget(self.canvas, 1)

        self.phase_bar = PhaseBar(self.sim)
        left_v.addWidget(self.phase_bar)

        self.fuzzy_display = FuzzyDisplayWidget()
        left_v.addWidget(self.fuzzy_display)

        main_h.addLayout(left_v, 3)

        # ── Right: controls + info ────────────────────────────────────
        right_v = QVBoxLayout()
        right_v.setSpacing(8)

        # Controls
        ctrl_box = QGroupBox("SIMULATION CONTROLS")
        ctrl_grid = QGridLayout(ctrl_box)
        ctrl_grid.setSpacing(6)

        self.btn_start = QPushButton("▶  START")
        self.btn_start.setObjectName("startBtn")
        self.btn_start.clicked.connect(self._start)

        self.btn_stop = QPushButton("■  STOP")
        self.btn_stop.setObjectName("stopBtn")
        self.btn_stop.clicked.connect(self._stop)

        self.btn_step = QPushButton("⏭  STEP")
        self.btn_step.clicked.connect(self._step)

        self.btn_reset = QPushButton("↺  RESET")
        self.btn_reset.clicked.connect(self._reset)

        ctrl_grid.addWidget(self.btn_start, 0, 0)
        ctrl_grid.addWidget(self.btn_stop,  0, 1)
        ctrl_grid.addWidget(self.btn_step,  1, 0)
        ctrl_grid.addWidget(self.btn_reset, 1, 1)

        # Speed slider
        speed_lbl = QLabel("Speed:")
        self.speed_slider = QSlider(Qt.Horizontal)
        self.speed_slider.setRange(1, 10)
        self.speed_slider.setValue(5)
        self.speed_slider.valueChanged.connect(self._update_speed)
        self.speed_val_lbl = QLabel("5×")
        self.speed_val_lbl.setFixedWidth(30)

        ctrl_grid.addWidget(speed_lbl,          2, 0)
        ctrl_grid.addWidget(self.speed_slider,  2, 1)
        ctrl_grid.addWidget(self.speed_val_lbl, 2, 2)

        right_v.addWidget(ctrl_box)

        # Arrival rate sliders
        arr_box = QGroupBox("ARRIVAL RATES  (veh/s)")
        arr_grid = QGridLayout(arr_box)
        arr_grid.setSpacing(4)

        self._arr_sliders = []
        for d in range(4):
            lbl = QLabel(f"{DIRECTION_NAMES[d][0]}:")
            sl  = QSlider(Qt.Horizontal)
            sl.setRange(1, 20)    # 0.1 … 2.0 veh/s
            sl.setValue(int(self.sim.lanes[d].arrival_rate * 10))
            val = QLabel(f"{self.sim.lanes[d].arrival_rate:.1f}")
            val.setFixedWidth(30)
            sl.valueChanged.connect(lambda v, dd=d, vl=val: self._arr_changed(v, dd, vl))
            arr_grid.addWidget(lbl, d, 0)
            arr_grid.addWidget(sl,  d, 1)
            arr_grid.addWidget(val, d, 2)
            self._arr_sliders.append((sl, val))

        right_v.addWidget(arr_box)

        # Lane info panels
        lane_box = QGroupBox("LANE STATUS")
        lane_grid = QGridLayout(lane_box)
        lane_grid.setSpacing(6)
        self._lane_panels = []
        for d in range(4):
            panel = LanePanel(d)
            lane_grid.addWidget(panel, d // 2, d % 2)
            self._lane_panels.append(panel)

        right_v.addWidget(lane_box)

        # Stats
        stats_box = QGroupBox("STATISTICS")
        stats_v = QVBoxLayout(stats_box)
        self.stats_lbl = QLabel("Time: 0.0s   Passed: 0")
        self.stats_lbl.setStyleSheet("font: 10px 'Courier New'; color: #99bbaa;")
        stats_v.addWidget(self.stats_lbl)
        right_v.addWidget(stats_box)

        # Log
        log_box = QGroupBox("EVENT LOG")
        log_v = QVBoxLayout(log_box)
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setFixedHeight(110)
        log_v.addWidget(self.log_box)
        right_v.addWidget(log_box)

        right_v.addStretch()
        main_h.addLayout(right_v, 2)

    # ── Slot handlers ─────────────────────────────────────────────────

    def _start(self):
        if not self.running:
            self.running = True
            interval = max(20, 200 - self.speed_slider.value() * 18)
            self.timer.start(interval)

    def _stop(self):
        self.running = False
        self.timer.stop()

    def _step(self):
        self._do_tick()

    def _reset(self):
        self._stop()
        self.sim = TrafficSimulation()
        self.canvas.sim = self.sim
        self.phase_bar.sim = self.sim
        self._refresh_ui()

    def _update_speed(self, v):
        self.speed_val_lbl.setText(f"{v}×")
        if self.running:
            interval = max(20, 200 - v * 18)
            self.timer.setInterval(interval)

    def _arr_changed(self, value, direction, val_label):
        rate = value / 10.0
        self.sim.lanes[direction].arrival_rate = rate
        val_label.setText(f"{rate:.1f}")

    def _on_tick(self):
        self._do_tick()

    def _do_tick(self):
        # Multiple sim ticks per UI tick for speed
        ticks = self.speed_slider.value()
        for _ in range(ticks):
            self.sim.tick()
        self._refresh_ui()

    def _refresh_ui(self):
        self.canvas.update()
        self.phase_bar.update()

        # Update lane panels
        for d in range(4):
            self._lane_panels[d].update_from_sim(self.sim.lanes[d], self.sim.phase)

        # Fuzzy strengths: use the active phase lanes
        active_dir = NORTH  # fallback
        for d in [NORTH, SOUTH, EAST, WEST]:
            if self.sim.lanes[d].fuzzy_strengths:
                active_dir = d
                break
        self.fuzzy_display.set_strengths(self.sim.lanes[active_dir].fuzzy_strengths)

        # Stats
        total_passed = sum(int(l.vehicles_passed) for l in self.sim.lanes)
        self.stats_lbl.setText(
            f"Sim time: {self.sim.total_time:.1f}s   "
            f"Total passed: {total_passed}   "
            f"Phase: {self.sim.phase}"
        )

        # Log
        if self.sim.log_entries:
            current_text = self.log_box.toPlainText()
            new_entries  = "\n".join(self.sim.log_entries[-5:])
            if new_entries not in current_text[-300:]:
                self.log_box.append(new_entries)
                sb = self.log_box.verticalScrollBar()
                sb.setValue(sb.maximum())


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("Fuzzy Traffic Simulation")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())