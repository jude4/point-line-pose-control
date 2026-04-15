# Homework 4 — Introduction to Robotics
## Mobile Robot Controllers (Differential Drive)

**Due:** Wednesday, April 15, 2026

---

## Setup

```bash
pip install numpy matplotlib
```

No robotics toolbox needed — these are pure Python implementations.

---

## Files

| File | Controller | What it does |
|------|-----------|-------------|
| `p1_move_to_point.py` | Move-to-Point | Drives to (x*, y*) — position only |
| `p2_move_to_line.py`  | Move-to-Line  | Converges onto an infinite line ax+by+c=0 |
| `p3_move_to_pose.py`  | Move-to-Pose  | Drives to (x*, y*, θ*) — full pose |

Each script saves `.png` plots and a `.gif` animation when run.

---

## P1 — Move-to-Point Controller

**Goal:** reach a target position (x*, y*). Heading at goal is uncontrolled.

**Control law (polar error coordinates):**
```
ρ   = sqrt((x*-x)² + (y*-y)²)     ← distance to goal
α   = atan2(y*-y, x*-x) - θ       ← bearing error (wrapped to ±π)
v   = k_rho  * ρ                   ← forward speed
ω   = k_alpha * α                  ← angular speed
```

**Convergence:** guaranteed when `k_rho > 0` and `k_alpha > 0`.
Lyapunov function: `V = ρ²` → `V̇ = -2*k_rho*v*ρ ≤ 0`

**Stops when:** `ρ < 0.05 m`

---

## P2 — Move-to-Line Controller

**Goal:** converge onto the infinite line `ax + by + c = 0` and follow it.

**Control law:**
```
d       = a*x + b*y + c              ← signed cross-track distance
α_L     = -arctan(k_d * d)           ← desired approach angle to line
θ_des   = line_direction + α_L       ← desired heading
e_θ     = wrap(θ_des - θ)            ← heading error
v       = v_des                      ← constant forward speed
ω       = k_theta * e_θ              ← steering
```

**Convergence:** `d → 0` exponentially. Higher `k_d` = faster approach but may oscillate.

**Key insight:** the robot approaches at an angle proportional to its distance from the line — far away it approaches steeply, close up it aligns with the line.

---

## P3 — Move-to-Pose Controller

**Goal:** reach target pose (x*, y*, θ*) — both position AND orientation.

**Control law:**
```
ρ   = distance to goal
λ   = atan2(y*-y, x*-x)           ← bearing to goal
α   = wrap(λ - θ)                  ← bearing error
β   = wrap(θ* - λ)                 ← final orientation correction
v   = clip(k_rho * ρ, 0, v_max)
ω   = k_alpha * α + k_beta * β
```

**Two phases:**
1. Drive to position with combined bearing + orientation control
2. In-place rotation to exact final heading (when ρ < threshold)

**Stability conditions (Lyapunov):**
- `k_rho > 0`
- `k_alpha - k_rho > 0`
- `k_beta < 0`  ← MUST be negative!

**Role of k_beta:** curves the approach path so the robot arrives already facing the target orientation, avoiding a large in-place rotation at the end.

---

## Comparison Table

| Property | Move-to-Point | Move-to-Line | Move-to-Pose |
|----------|-------------|------------|------------|
| Goal type | position | infinite line | full pose |
| Controls heading? | No (incidental) | Aligns with line | Yes (explicit) |
| Stops at goal? | Yes | No (keeps moving) | Yes |
| Error variables | ρ, α | d, e_θ | ρ, α, β |
| Gains needed | k_ρ, k_α | k_d, k_θ | k_ρ, k_α, k_β |

---

## Running

```bash
python p1_move_to_point.py
python p2_move_to_line.py
python p3_move_to_pose.py
```
